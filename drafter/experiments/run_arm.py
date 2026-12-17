#!/usr/bin/env python3
"""Offline decode probe for one speculative-decoding setting (EAGLE3 or DFlash2, one gamma).

Builds one sglang.Engine with the target model and a drafter, runs the eval set once with greedy
decoding and a fixed output length, and writes the accept length to summary.json. Step time is read
afterwards from the engine's "Decode batch" log lines (decode_log_interval=4). With --profile 1, a
second pass on the same engine records a GPU-only torch profiler trace, used to split each step into
draft and verify time; the timing of that second pass is discarded.

gamma = speculative_num_draft_tokens = --block-size. For EAGLE3, speculative_num_steps = gamma - 1
and topk = 1.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def build_engine_args(algo, model, draft, tp, block_size, context_length, mem_fraction_static,
                       max_running_requests, kv_cache_dtype, draft_quantization):
    common = dict(
        model_path=model,
        speculative_draft_model_path=draft,
        tp_size=tp,
        ep_size=1,
        context_length=context_length,
        mem_fraction_static=mem_fraction_static,
        max_running_requests=max_running_requests,
        trust_remote_code=True,
        disable_radix_cache=True,
        random_seed=2026,
        log_level="info",
        decode_log_interval=int(os.environ.get("DECODE_LOG_INTERVAL", "4")),  # default 40 leaves too few steady-state rows
    )
    if algo == "eagle3":
        common.update(
            speculative_algorithm="EAGLE3",
            speculative_num_steps=block_size - 1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=block_size,
        )
    elif algo == "dflash2":
        common.update(
            speculative_algorithm="DFLASH",
            speculative_num_draft_tokens=block_size,
        )
    else:
        raise ValueError(f"unknown algo {algo}")
    if kv_cache_dtype:
        common["kv_cache_dtype"] = kv_cache_dtype
    if draft_quantization:
        common["speculative_draft_model_quantization"] = draft_quantization
    return common


def load_eval(path, limit=None):
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            user_turns = [t for t in d["conversations"] if t["role"] == "user"]
            assert len(user_turns) == 1
            rows.append((d["id"], user_turns[0]["content"]))
    if limit:
        rows = rows[:limit]
    return rows


def tokenize(tok, rows, osl):
    ids = [
        tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True,
            add_generation_prompt=True, return_dict=False,
        )
        for _, text in rows
    ]
    return ids


def run_generate(engine, rows, ids, osl, rid_suffix=""):
    sp = dict(temperature=0.0, max_new_tokens=osl, min_new_tokens=osl, ignore_eos=True,
              repetition_penalty=1.0)
    t0 = time.time()
    res = engine.generate(
        input_ids=ids,
        sampling_params=[dict(sp) for _ in ids],
        rid=[rid + rid_suffix for rid, _ in rows],
    )
    wall = time.time() - t0
    if isinstance(res, dict):
        res = [res]
    comp = ver = 0
    per = []
    for (rid, _), x in zip(rows, res):
        m = x.get("meta_info") or {}
        c, v = m.get("completion_tokens"), m.get("spec_verify_ct")
        comp += c or 0
        ver += v or 0
        if c and v:
            per.append(c / v)
    return {
        "n": len(ids),
        "wall_s": round(wall, 2),
        "completion": comp,
        "verify": ver,
        "accept_len_tokenweighted": (comp / ver) if ver else None,
        "accept_len_mean": (sum(per) / len(per)) if per else None,
    }


GAMMA_DEFINITION = "gamma = speculative_num_draft_tokens = this script's --block-size (final serving uses gamma=4)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=("eagle3", "dflash2"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--osl", type=int, default=200)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--block-size", type=int, required=True,
                     help="gamma (speculative_num_draft_tokens) directly for both algos; for "
                          "eagle3 this also sets speculative_num_steps=block_size-1, topk=1 "
                          "(single chain). See GAMMA_DEFINITION at module scope.")
    ap.add_argument("--context-length", type=int, default=4608)
    ap.add_argument("--mem-fraction-static", type=float, default=0.75)
    ap.add_argument("--max-running-requests", type=int, default=64)
    ap.add_argument("--kv-cache-dtype", default=None)
    ap.add_argument("--draft-quantization", default=None)
    ap.add_argument("--profile", type=int, choices=(0, 1), default=1,
                     help="GPU-only trace capture via a 2nd pass on the same loaded engine; "
                          "default ON")
    ap.add_argument("--profile-steps", type=int, default=30,
                     help="num_steps for profile_by_stage=True: records up to this many prefill "
                          "batches, flushes on the first decode batch, then records up to this "
                          "many decode batches and stops (profiler_manager.py:413-430)")
    ap.add_argument("--profile-subset", type=int, default=64,
                     help="how many eval rows to reuse for the profiled second pass; should be "
                          "<= max_running_requests so it saturates one steady batch")
    a = ap.parse_args()

    def forbidden(path_str):
        return (not path_str) or path_str.startswith("/tmp") or "/.cache" in path_str

    # Check --out BEFORE creating anything under it -- a bad --out is a caller bug (the sbatch
    # wrappers always pass a workspace path), but this script should not quietly comply if it
    # ever gets pointed at /tmp, rather than only catching that for the profiler dir.
    if forbidden(a.out):
        print(f"FATAL: --out looks like a forbidden path ({a.out!r}) -- must be under the "
              f"workspace, never /tmp or $HOME/.cache", file=sys.stderr)
        raise SystemExit(1)

    if a.profile:
        prof_env_dir = os.environ.get("SGLANG_TORCH_PROFILER_DIR", "")
        if forbidden(prof_env_dir):
            print(
                f"FATAL: --profile 1 but SGLANG_TORCH_PROFILER_DIR is unset or points at a "
                f"forbidden path ({prof_env_dir!r}). start_profile's output_dir is passed "
                f"explicitly below so this alone would not leak to /tmp, but the env var is a "
                f"required second line of defense.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    out = Path(a.out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=True)

    rows = load_eval(a.eval_jsonl)
    (out / "n_rows.txt").write_text(str(len(rows)))

    engine_args = build_engine_args(
        a.algo, a.model, a.draft, a.tp, a.block_size, a.context_length, a.mem_fraction_static,
        a.max_running_requests, a.kv_cache_dtype, a.draft_quantization,
    )
    (out / "requested.json").write_text(json.dumps(
        {"engine_args": engine_args, "gamma": a.block_size, "gamma_definition": GAMMA_DEFINITION},
        indent=2,
    ))

    import sglang
    t0 = time.time()
    engine = sglang.Engine(**engine_args)
    engine_ready_s = time.time() - t0
    print(f"ENGINE_READY {engine_ready_s:.1f}s", flush=True)
    sa = engine.server_args
    print(f"RESOLVED algo={getattr(sa, 'speculative_algorithm', None)} "
          f"num_draft_tokens={getattr(sa, 'speculative_num_draft_tokens', None)} "
          f"gamma={a.block_size} ({GAMMA_DEFINITION})", flush=True)

    try:
        ids = tokenize(tok, rows, a.osl)
        n_tokens_list = [len(i) for i in ids]
        (out / "inputs.json").write_text(json.dumps(
            [{"id": rid, "n_tokens": n} for (rid, _), n in zip(rows, n_tokens_list)]
        ))
        print(f"PASS1_TOKENS min={min(n_tokens_list)} max={max(n_tokens_list)} "
              f"mean={sum(n_tokens_list)/len(n_tokens_list):.0f}", flush=True)

        # ---- Pass 1: the ONLY pass used for T_step. No profiler touches this call. ----
        summary1 = run_generate(engine, rows, ids, a.osl)
        print(f"PASS1_SUMMARY {json.dumps(summary1)}", flush=True)

        summary2 = None
        if a.profile:
            # ---- Pass 2: trace only, timing discarded. Reuses the SAME engine (no new cold
            # start). Engine.start_profile(
            # **kwargs) -> ProfileReq(req_type=START_PROFILE, **kwargs). profile_by_stage=True
            # records up to profile_steps prefill batches, flushes on the first decode batch,
            # then records up to profile_steps decode batches and auto-stops -- start_step is
            # not passed (hard to compute correctly after pass 1's forwards). Still wrapped in try/except so a
            # signature mismatch only loses the trace, not pass 1's already-written T_step data.
            try:
                profile_dir = str(out / "profile")
                Path(profile_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
                engine.start_profile(
                    output_dir=profile_dir,
                    num_steps=a.profile_steps,
                    activities=["GPU"],
                    profile_by_stage=True,
                    with_stack=False,
                    record_shapes=False,
                    profile_prefix=f"{a.algo}_g{a.block_size}",
                )
                print(f"PROFILE_ARMED dir={profile_dir} steps={a.profile_steps} "
                      f"profile_by_stage=True", flush=True)
                subset = rows[: a.profile_subset]
                subset_ids = ids[: a.profile_subset]
                summary2 = run_generate(engine, subset, subset_ids, a.osl, rid_suffix="-prof")
                print(f"PASS2_SUMMARY(timing discarded) {json.dumps(summary2)}", flush=True)
                # Safety net only: profile_by_stage should auto-stop after profile_steps decode
                # batches. If pass 2 finished before that (e.g. osl too short), this flushes
                # whatever was captured instead of leaving it unflushed. Likely a no-op in the
                # normal case.
                if hasattr(engine, "stop_profile"):
                    engine.stop_profile()
            except Exception as exc:
                print(f"PROFILE_FAILED {type(exc).__name__}: {exc} -- "
                      f"T_step from pass 1 is still valid, only the trace is missing", flush=True)

        (out / "summary.json").write_text(json.dumps(
            {
                "algo": a.algo,
                "gamma": a.block_size,
                "gamma_definition": GAMMA_DEFINITION,
                "pass1": summary1,
                "pass2_timing_discarded": summary2,
            },
            indent=2,
        ))
    finally:
        engine.shutdown()
    print("ARM_DONE", flush=True)


if __name__ == "__main__":
    main()

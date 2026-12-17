#!/usr/bin/env python3
"""Output correctness probe for PD (prefill/decode) disaggregated serving.

Sends a fixed set of prompts to a running router HTTP endpoint (`sglang_router`, OpenAI-compatible
`/v1/completions`), collects the generated text under deterministic sampling, and stores it as JSONL +
summary.json so that two runs can be compared record by record.

Prompt source: eval.jsonl, one object per line: {"id": ..., "conversations": [{"role": "user",
"content": ...}, {"role": "assistant", ...}]}. The probe takes the content of the first role=="user" turn of each
line as the prompt and sends it as the completions `prompt` field (no chat template), the same way the job
script's pair-warm and settle probe send raw text to `/v1/completions`.

API format (endpoint path, payload fields, response structure), as used by the job script's pair-warm and
settle probe:
  POST {url}/v1/completions
  {"model": "qwen3-235b", "prompt": "...", "max_tokens": N, "temperature": 0}
The response is the standard OpenAI text_completion format: choices[0].text / choices[0].finish_reason.
It carries no token id field (logprobs is null), so output_token_ids is normally null.

Standard library only (urllib/json/hashlib/os/sys/argparse/time), no new dependencies.
A failed request does not stop the probe: it is recorded and the run continues; success/failure counts are
reported at the end.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True,
                   help="router base url, e.g. http://NODE0:ROUTER_PORT (no trailing slash or path)")
    p.add_argument("--out", required=True, help="output directory (created, mode 700)")
    p.add_argument("--eval-jsonl",
                   default="eval.jsonl",
                   help="prompt source (the same file as the offline eval)")
    p.add_argument("--n", type=int, default=28, help="use the first N records (default 28, matching the existing 28/28 convention)")
    p.add_argument("--max-tokens", type=int, default=200, dest="max_tokens")
    p.add_argument("--model", default="qwen3-235b",
                   help="served model name, the same as used by pair-warm / settle probe / aiperf in the job script")
    p.add_argument("--timeout", type=float, default=240.0, help="per-request timeout in seconds")
    return p.parse_args()


def sha256_hex(s):
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def load_prompts(eval_jsonl, n):
    """Read the first n records of eval.jsonl, return [(id, prompt_text), ...].

    A bad line (JSON parse error, no user turn) does not abort loading: it is skipped with a warning and
    reading continues until n records are collected or the file ends.
    """
    items = []
    skipped = []
    line_no = 0
    with open(eval_jsonl, "r", encoding="utf-8") as f:
        for raw_line in f:
            line_no += 1
            if len(items) >= n:
                break
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except Exception as e:
                skipped.append((line_no, "json_parse_error: %s" % e))
                continue
            rid = rec.get("id", "line%d" % line_no)
            conv = rec.get("conversations")
            if not isinstance(conv, list):
                skipped.append((line_no, "no conversations list"))
                continue
            user_content = None
            for turn in conv:
                if isinstance(turn, dict) and turn.get("role") == "user":
                    user_content = turn.get("content")
                    break
            if not isinstance(user_content, str) or not user_content:
                skipped.append((line_no, "no user turn content"))
                continue
            items.append((rid, user_content))
    return items, skipped


def post_completion(base_url, model, prompt, max_tokens, timeout):
    """POST {base_url}/v1/completions, return (http_status_or_None, parsed_json_or_None, error_str_or_None)."""
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "repetition_penalty": 1.0,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            raw = resp.read()
    except urllib.error.HTTPError as e:
        status = e.code
        raw = e.read()
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            parsed = None
        return status, parsed, "http_error_%s" % status
    except Exception as e:
        return None, None, "request_exception: %s" % e

    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception as e:
        return status, None, "response_json_parse_error: %s" % e
    return status, parsed, None


def main():
    args = parse_args()

    # output permissions: directory 700, files 600, locked at creation time rather than fixed afterwards
    os.umask(0o077)
    os.makedirs(args.out, mode=0o700, exist_ok=True)
    try:
        os.chmod(args.out, 0o700)
    except Exception:
        pass

    prompts, skipped = load_prompts(args.eval_jsonl, args.n)
    if skipped:
        print("[warn] eval.jsonl: %d lines skipped:" % len(skipped), file=sys.stderr)
        for ln, reason in skipped[:20]:
            print("  line %d: %s" % (ln, reason), file=sys.stderr)

    if not prompts:
        print("FATAL: no usable prompt (eval.jsonl=%s)" % args.eval_jsonl, file=sys.stderr)
        sys.exit(1)

    records_path = os.path.join(args.out, "records.jsonl")
    summary_path = os.path.join(args.out, "summary.json")

    n_ok = 0
    n_fail = 0
    per_record_sha = {}
    concat_parts = []
    fail_ids = []

    fd = os.open(records_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out_f:
        for idx, (rid, prompt) in enumerate(prompts):
            t0 = time.time()
            status, parsed, err = post_completion(
                args.url, args.model, prompt, args.max_tokens, args.timeout)
            elapsed = time.time() - t0

            output_text = None
            finish_reason = None
            output_token_ids = None

            if err is None and parsed is not None:
                try:
                    choice = parsed["choices"][0]
                    output_text = choice.get("text")
                    finish_reason = choice.get("finish_reason")
                    # The known response format has no token id field; defensively try a few possible
                    # key names and leave None if none is present (never fabricate data).
                    for k in ("token_ids", "output_token_ids", "tokens"):
                        if k in choice:
                            output_token_ids = choice[k]
                            break
                except Exception as e:
                    err = "unexpected_response_shape: %s" % e

            record = {
                "id": rid,
                "prompt_hash": sha256_hex(prompt),
                "output_text": output_text,
                "output_token_ids": output_token_ids,
                "finish_reason": finish_reason,
                "http_status": status,
                "error": err,
                "elapsed_s": round(elapsed, 3),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            if err is None and output_text is not None:
                n_ok += 1
                per_record_sha[rid] = sha256_hex(output_text)
                concat_parts.append(output_text)
                print("[ok] %d/%d id=%s finish_reason=%s elapsed=%.1fs" % (
                    idx + 1, len(prompts), rid, finish_reason, elapsed))
            else:
                n_fail += 1
                fail_ids.append(rid)
                print("[fail] %d/%d id=%s status=%s error=%s elapsed=%.1fs" % (
                    idx + 1, len(prompts), rid, status, err, elapsed), file=sys.stderr)

    total_sha256 = sha256_hex("\n---\n".join(concat_parts))

    summary = {
        "url": args.url,
        "eval_jsonl": args.eval_jsonl,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "n_requested": args.n,
        "n_prompts_loaded": len(prompts),
        "n_skipped_lines": len(skipped),
        "n_success": n_ok,
        "n_fail": n_fail,
        "fail_ids": fail_ids,
        "per_record_sha256": per_record_sha,
        "total_sha256": total_sha256,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    fd2 = os.open(summary_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd2, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)
        sf.write("\n")

    try:
        os.chmod(records_path, 0o600)
        os.chmod(summary_path, 0o600)
    except Exception:
        pass

    print("[done] success=%d fail=%d total=%d records=%s summary=%s" % (
        n_ok, n_fail, len(prompts), records_path, summary_path))
    # Individual failures do not make the probe exit non-zero (the caller decides whether to abort),
    # but if every request failed, exit non-zero so the caller can tell the probe never reached the router.
    if n_ok == 0:
        sys.exit(2)


if __name__ == "__main__":
    main()

"""Paired bootstrap of the acceptance-length ratio between two runs on the same prompts.
usage: paired_bootstrap.py <responses_a.jsonl> <responses_b.jsonl> <id_prefix> [exclude_prefix]"""
import json, random, sys
a_path, b_path, prefix = sys.argv[1:4]
excl = sys.argv[4] if len(sys.argv) > 4 else None
load = lambda p: {d["id"]: (d["completion_tokens"], d["spec_verify_ct"]) for d in map(json.loads, open(p))}
a, b = load(a_path), load(b_path)
ids = [i for i in a if i.startswith(prefix) and not (excl and i.startswith(excl))]
def ratio(sel):
    return (sum(a[i][0] for i in sel) / sum(a[i][1] for i in sel)) / (sum(b[i][0] for i in sel) / sum(b[i][1] for i in sel))
rng = random.Random(7)
bs = sorted(ratio([rng.choice(ids) for _ in ids]) for _ in range(2000))
print(f"n={len(ids)} ratio={ratio(ids):.3f} 95%CI=[{bs[50]:.3f}, {bs[1949]:.3f}]")

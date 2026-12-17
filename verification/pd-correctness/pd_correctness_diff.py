#!/usr/bin/env python3
"""Compare the per-record generated text of two pd_correctness_probe.py output directories.

Takes two probe output directories (each must contain records.jsonl, format as in
pd_correctness_probe.py), aligns records by id, compares output_text record by record, and prints:
  - identical=True/False
  - matching records / total records (e.g. 28/28)
  - if different: the first differing id and the diff position within 200 chars (not dumping whole texts)

Standard library only. A missing file or record on either side counts as "different", with the reason stated in the output; never aborts.
"""
import argparse
import json
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir_a", help="first probe output directory")
    p.add_argument("dir_b", help="second probe output directory")
    p.add_argument("--snippet-len", type=int, default=200,
                   help="number of characters shown on each side of the diff position (default 200)")
    return p.parse_args()


def load_records(d):
    """Read <d>/records.jsonl, return {id: record_dict}. Bad lines are skipped with a warning."""
    path = os.path.join(d, "records.jsonl")
    if not os.path.isfile(path):
        print("[error] not found: %s" % path, file=sys.stderr)
        return None, path
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception as e:
                print("[warn] %s line %d parse error: %s" % (path, line_no, e), file=sys.stderr)
                continue
            rid = rec.get("id")
            if rid is None:
                print("[warn] %s line %d has no id, skipped" % (path, line_no), file=sys.stderr)
                continue
            records[rid] = rec
    return records, path


def first_diff_index(a, b):
    """Return the index of the first differing character of strings a and b; if one is a prefix of the other, return the shorter length."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def snippet_around(s, center, half_len):
    start = max(0, center - half_len // 2)
    end = min(len(s), center + half_len // 2)
    return s[start:end]


def main():
    args = parse_args()

    records_a, path_a = load_records(args.dir_a)
    records_b, path_b = load_records(args.dir_b)

    if records_a is None or records_b is None:
        print("identical=False (failed to read records, see error above)")
        sys.exit(1)

    ids_a = set(records_a.keys())
    ids_b = set(records_b.keys())
    common_ids = ids_a & ids_b
    only_a = ids_a - ids_b
    only_b = ids_b - ids_a

    if only_a:
        print("[warn] ids present only in %s (%d): %s" % (
            path_a, len(only_a), sorted(only_a)[:10]))
    if only_b:
        print("[warn] ids present only in %s (%d): %s" % (
            path_b, len(only_b), sorted(only_b)[:10]))

    total = len(ids_a | ids_b)
    matched = 0
    first_mismatch = None

    # compare in string order of id: stable, reproducible order
    for rid in sorted(common_ids, key=lambda x: str(x)):
        rec_a = records_a[rid]
        rec_b = records_b[rid]
        text_a = rec_a.get("output_text")
        text_b = rec_b.get("output_text")

        if text_a is None or text_b is None:
            if first_mismatch is None:
                first_mismatch = (rid, "output_text missing: a_has=%s b_has=%s "
                                        "(error_a=%s error_b=%s)" % (
                                            text_a is not None, text_b is not None,
                                            rec_a.get("error"), rec_b.get("error")))
            continue

        if text_a == text_b:
            matched += 1
        elif first_mismatch is None:
            idx = first_diff_index(text_a, text_b)
            snip_a = snippet_around(text_a, idx, args.snippet_len)
            snip_b = snippet_around(text_b, idx, args.snippet_len)
            first_mismatch = (rid,
                               "first differing char position=%d\n  [%s] ...%r...\n  [%s] ...%r..." % (
                                   idx, path_a, snip_a, path_b, snip_b))

    # ids in only_a / only_b also count as "different": included in total but not in matched (implicit)
    identical = (matched == total) and not only_a and not only_b

    print("identical=%s" % identical)
    print("matched=%d/%d" % (matched, total))
    if first_mismatch is not None:
        rid, detail = first_mismatch
        print("first_diff_id=%s" % rid)
        print(detail)

    sys.exit(0 if identical else 3)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Summarize per-layer A/B timings written by the temporary _ab_layer wrapper.

Input CSV columns: step_index,layer,variant,seconds (step_index 0 = step 1 cold start; use 1 = step 2).
Usage: python layer_ab_summary.py --csv layer_times.csv
"""
import argparse, csv, statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    rows = []
    with open(a.csv, encoding="ascii") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) != 4:
                continue
            try:
                rows.append((int(parts[0]), int(parts[1]), parts[2], float(parts[3])))
            except ValueError:
                pass
    for st in sorted(set(r[0] for r in rows)):
        rs = [r for r in rows if r[0] == st]
        aa = [r[3] for r in rs if r[2] == "A"]
        bb = [r[3] for r in rs if r[2] == "B"]
        if not aa or not bb:
            print("step_index %d: A=%d B=%d (only one variant)" % (st, len(aa), len(bb)))
            continue
        sa, sb = sum(aa), sum(bb)
        print("step_index %d: layers=%d | A(n=%d) sum=%.2fs mean=%.3fs | B(n=%d) sum=%.2fs mean=%.3fs | B-A=%+.2fs (%+.1f%%)" % (
            st, len(rs), len(aa), sa, sa / len(aa), len(bb), sb, sb / len(bb), sb - sa, 100 * (sb - sa) / sa))
        amap = {r[1]: r[3] for r in rs if r[2] == "A"}
        bmap = {r[1]: r[3] for r in rs if r[2] == "B"}
        diffs = [bmap[i] - amap[i - 1] for i in bmap if (i - 1) in amap]
        if diffs:
            print("   paired(odd - prev even): mean=%+.3fs median=%+.3fs n=%d pos=%d/%d" % (
                statistics.mean(diffs), statistics.median(diffs), len(diffs),
                sum(1 for d in diffs if d > 0), len(diffs)))


if __name__ == "__main__":
    main()

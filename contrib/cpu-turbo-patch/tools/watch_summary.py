# -*- coding: utf-8 -*-
"""Summarize watch_cpu.py telemetry per sampling step using the live status windows.

Usage: python watch_summary.py --csv telemetry.csv [--status-file PATH]
"""
import argparse, csv, json, os, tempfile
from pathlib import Path


def default_status_file():
    override = os.environ.get("WF_MAGI2_STATUS_FILE")
    if override:
        return Path(override)
    base = os.environ.get("WF_MAGI2_TEMP_DIR") or tempfile.gettempdir()
    return Path(base) / "wf_magi2_live_status.json"


def f(x):
    try:
        return float(x)
    except Exception:
        return None


def stat(vals):
    vs = [v for v in vals if v is not None]
    if not vs:
        return "n/a"
    return "avg=%.2f max=%.2f min=%.2f" % (sum(vs) / len(vs), max(vs), min(vs))


def summarize(name, rs, dur):
    if not rs:
        print(name, "no samples")
        return
    mt = [f(r["max_thread"]) for r in rs]
    busy = sum(1 for v in mt if v is not None and v >= 0.9)
    print("%s: samples=%d window=%.1fs | busy(>=0.9core)=%d/%d (%.0f%%)" % (
        name, len(rs), dur, busy, len(rs), 100 * busy / len(rs)))
    for c in ["py_ncores", "max_thread", "sys_maxcore", "gpu_util", "power_w", "gpu_temp", "gpu_clock", "gpu_mem_used"]:
        if c in rs[0]:
            print("  %-12s: %s" % (c, stat([f(r[c]) for r in rs])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="telemetry.csv")
    ap.add_argument("--status-file", default=None)
    a = ap.parse_args()
    with open(a.csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    st_path = Path(a.status_file) if a.status_file else default_status_file()
    live = json.loads(st_path.read_text(encoding="utf-8"))
    st, times = live.get("sample_start"), live.get("step_times") or []
    if not (st and times):
        print("no live window info in", st_path)
        return
    bounds = [st + sum(times[:i]) for i in range(len(times) + 1)]
    for i, d in enumerate(times):
        sel = [r for r in rows if bounds[i] <= f(r["t"]) <= bounds[i + 1]]
        summarize("step %d (%.1fs)" % (i + 1, d), sel, d)


if __name__ == "__main__":
    main()

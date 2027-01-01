# -*- coding: utf-8 -*-
"""Per-thread CPU + GPU telemetry for a ComfyUI run (one row per interval).

Usage: python watch_cpu.py --duration 1200 --csv telemetry.csv [--interval 2] [--match ComfyUI] [--status-file PATH]
Requires: psutil, nvidia-smi on PATH.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path


def default_status_file():
    override = os.environ.get("WF_MAGI2_STATUS_FILE")
    if override:
        return Path(override)
    base = os.environ.get("WF_MAGI2_TEMP_DIR") or tempfile.gettempdir()
    return Path(base) / "wf_magi2_live_status.json"


def find_proc(match):
    import psutil
    best, best_cpu = None, -1.0
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info["name"] or "").lower()
            cmd = " ".join(p.info["cmdline"] or [])
            if "python" not in name or "main.py" not in cmd:
                continue
            if match and match not in cmd:
                continue
            c = sum(p.cpu_times()[:2])
            if c > best_cpu:
                best, best_cpu = p, c
        except Exception:
            pass
    return best


def thread_cores(p, prev, dt):
    cur = {}
    try:
        for th in p.threads():
            cur[th.id] = th.user_time + th.system_time
    except Exception:
        return None, 0.0, 0.0, 0
    total = mt = 0.0
    top = 0
    for tid, v in cur.items():
        c = (v - prev.get(tid, v)) / dt
        if c < 0:
            c = 0.0
        total += c
        if c > mt:
            mt, top = c, tid
    return cur, total, mt, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=1200.0)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--csv", default="telemetry.csv")
    ap.add_argument("--match", default="ComfyUI")
    ap.add_argument("--status-file", default=None)
    a = ap.parse_args()
    import psutil
    st_path = Path(a.status_file) if a.status_file else default_status_file()
    new = (not os.path.exists(a.csv)) or os.path.getsize(a.csv) == 0
    out = open(a.csv, "a", encoding="utf-8")
    if new:
        out.write("t,state,completed_layers,py_ncores,max_thread,top_tid,proc_threads,sys_maxcore,gpu_util,power_w,gpu_temp,gpu_clock,gpu_mem_used\n")
        out.flush()
    psutil.cpu_percent(interval=None, percpu=True)
    target, prev = None, {}
    t0 = time.time()
    prev_t = t0
    while time.time() - t0 < a.duration:
        time.sleep(a.interval)
        now = time.time()
        dt = max(0.1, now - prev_t)
        try:
            st = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception:
            st = {}
        if target is None or not target.is_running():
            target = find_proc(a.match)
            prev = {}
        py = mt = 0.0
        top = nt = 0
        if target is not None:
            cur, total, mt, top = thread_cores(target, prev, dt)
            if cur is not None:
                prev = cur
                py = total
                nt = len(cur)
        prev_t = now
        try:
            sysmax = max(psutil.cpu_percent(interval=None, percpu=True))
        except Exception:
            sysmax = 0.0
        try:
            g = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu,clocks.current.graphics,memory.used",
                 "--format=csv,noheader,nounits"], text=True, timeout=5,
                creationflags=0x08000000 if sys.platform == "win32" else 0).strip().splitlines()[0].split(",")
            gu, pw, gt, gc, gm = [x.strip() for x in g[:5]]
        except Exception:
            gu = pw = gt = gc = gm = ""
        out.write("%.1f,%s,%s,%.2f,%.2f,%d,%d,%.1f,%s,%s,%s,%s,%s\n" % (
            now, st.get("state", ""), st.get("completed_layers", ""), py, mt, top, nt, sysmax, gu, pw, gt, gc, gm))
        out.flush()
    out.close()


if __name__ == "__main__":
    main()

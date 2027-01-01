# -*- coding: utf-8 -*-
"""Measure aggregate NVMe read throughput with the same Win32 unbuffered API the plugin uses.

Usage: python nvme_bench.py --file <path-to-a-large-safetensors> [--chunk-mb 6.29] [--total-gb 1.5]
Requires Windows, torch (for an aligned pinned buffer).
"""
import argparse, ctypes as c, msvcrt, os, threading, time
from ctypes import wintypes as wt
import torch


def open_reader(path):
    dll = c.WinDLL("kernel32", use_last_error=True)
    openfile = dll.CreateFileW
    openfile.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, c.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
    openfile.restype = wt.HANDLE
    # GENERIC_READ, share read/write/delete, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
    handle = openfile(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    return os.fdopen(fd, "rb", buffering=0)


def run(path, qd, chunk, total, start):
    nchunks = total // chunk
    per = nchunks // qd
    raw = torch.empty(chunk + 4096, dtype=torch.uint8, pin_memory=True)
    pad = (-raw.data_ptr()) % 4096
    mv = memoryview(raw[pad:pad + chunk].numpy())
    errs = []

    def worker(tid):
        try:
            f = open_reader(path)
            for k in range(per):
                f.seek(start + (k * qd + tid) * chunk)
                got = f.readinto(mv)
                if got != chunk:
                    errs.append("short read %d" % got)
                    break
            f.close()
        except Exception as e:
            errs.append(repr(e))

    ths = [threading.Thread(target=worker, args=(t,)) for t in range(qd)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    dt = time.perf_counter() - t0
    gb = per * qd * chunk / 1e9
    return gb / dt, dt, gb, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--chunk-mb", type=float, default=6.29)
    ap.add_argument("--total-gb", type=float, default=1.5)
    ap.add_argument("--start-mb", type=float, default=512)
    ap.add_argument("--depths", default="1,2,4,8,12,16")
    a = ap.parse_args()
    chunk = int(a.chunk_mb * 1024 * 1024) // 4096 * 4096
    start = int(a.start_mb * 1024 * 1024) // 4096 * 4096
    size = os.path.getsize(a.file)
    total = min(int(a.total_gb * 1e9), size - start - chunk * 32)
    total = total // chunk * chunk
    print("file=%s size=%.2fGB chunk=%.2fMB total=%.2fGB" % (os.path.basename(a.file), size / 1e9, chunk / 1e6, total / 1e9))
    for qd in [int(x) for x in a.depths.split(",")]:
        gbs, dt, gb, errs = run(a.file, qd, chunk, total, start)
        print("QD=%2d: %5.2f GB/s  (%.2f GB in %.1fs) errs=%s" % (qd, gbs, gb, dt, errs[:2]))


if __name__ == "__main__":
    main()

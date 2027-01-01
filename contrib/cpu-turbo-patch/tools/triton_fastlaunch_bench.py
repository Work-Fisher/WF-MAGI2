# -*- coding: utf-8 -*-
"""Micro-benchmark: stock Triton launch vs the fastlaunch path in overlay/WF-MAGI2/backend/fastlaunch.py.

Usage: python triton_fastlaunch_bench.py [--iterations 20000]
Requires CUDA + Triton.
"""
import argparse, importlib.util, time
from pathlib import Path
import torch, triton
import triton.language as tl


@triton.jit
def _kernel(a, out, n, KIND: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    v = tl.load(a + off, mask=m)
    if KIND == "double":
        v = v * 2.0
    tl.store(out + off, v, mask=m)


def load_fastlaunch():
    p = Path(__file__).resolve().parent.parent / "overlay" / "WF-MAGI2" / "backend" / "fastlaunch.py"
    spec = importlib.util.spec_from_file_location("fastlaunch_bench", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=20000)
    args = ap.parse_args()
    # Raise GPU clocks first: an idle GPU runs the trivial kernel at low clocks, which
    # makes both launch paths look GPU-bound (~50us) instead of measuring CPU launch cost.
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    tw = time.perf_counter()
    while time.perf_counter() - tw < 1.5:
        torch.mm(x, y)
    torch.cuda.synchronize()
    del x, y
    a = torch.randn(4096, device="cuda")
    out = torch.empty_like(a)
    grid = (4,)
    _kernel[grid](a, out, 4096, "double", 1024, num_warps=4)
    torch.cuda.synchronize()
    ref = out.clone()
    t0 = time.perf_counter()
    for _ in range(args.iterations):
        _kernel[grid](a, out, 4096, "double", 1024, num_warps=4)
    torch.cuda.synchronize()
    stock = (time.perf_counter() - t0) / args.iterations * 1e6
    fl = load_fastlaunch()
    fl.install()
    out.zero_()
    _kernel[grid](a, out, 4096, "double", 1024, num_warps=4)
    torch.cuda.synchronize()
    ok = torch.equal(out, ref)
    t0 = time.perf_counter()
    for _ in range(args.iterations):
        _kernel[grid](a, out, 4096, "double", 1024, num_warps=4)
    torch.cuda.synchronize()
    fast = (time.perf_counter() - t0) / args.iterations * 1e6
    print("matches stock:", ok, "| LAST_ERROR:", getattr(fl, "LAST_ERROR", None))
    print("stock: %.2f us/launch | fast: %.2f us/launch" % (stock, fast))


if __name__ == "__main__":
    main()

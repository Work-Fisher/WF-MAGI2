"""Faster Triton launch path: reuse Triton's binder and cache key, then call CompiledKernel.run directly.

Falls back to the stock path when the compiled kernel is not yet cached, warmup is requested,
launch hooks are registered, or on any error.
"""
import torch as _torch
import triton.runtime.jit as _jit
from triton.runtime import driver as _driver
from triton import knobs as _knobs

_ORIG_RUN = _jit.JITFunction.run
_INSTALLED = False
LAST_ERROR = None


def _fast_run(self, *args, grid, warmup, **kwargs):
    if warmup:
        return _ORIG_RUN(self, *args, grid=grid, warmup=warmup, **kwargs)
    hooks = getattr(_knobs.runtime, "launch_enter_hook", None)
    if getattr(hooks, "calls", None) or _knobs.runtime.debug:
        return _ORIG_RUN(self, *args, grid=grid, warmup=warmup, **kwargs)
    try:
        try:
            device = _torch._C._cuda_getDevice()
        except Exception:
            device = _driver.active.get_current_device()
        cache = self.device_caches.get(device)
        if cache is None:
            return _ORIG_RUN(self, *args, grid=grid, warmup=warmup, **kwargs)
        kernel_cache, kernel_key_cache, _target, _backend, binder = cache
        kw = dict(kwargs)
        kw["debug"] = (kw.get("debug", self.debug) or _knobs.runtime.debug)
        kw["instrumentation_mode"] = _knobs.compilation.instrumentation_mode
        bound_args, specialization, options = binder(*args, **kw)
        key = _jit.compute_cache_key(kernel_key_cache, specialization, options)
        kernel = kernel_cache.get(key)
        if kernel is None:
            return _ORIG_RUN(self, *args, grid=grid, warmup=warmup, **kwargs)
        if hasattr(kernel, "result"):
            kernel = kernel.result()
        if callable(grid):
            grid = grid(bound_args)
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        stream = _driver.active.get_current_stream(device)
        kernel.run(g0, g1, g2, stream, kernel.function, kernel.packed_metadata, None, None, None,
                   *bound_args.values())
        return kernel
    except Exception as _e:
        global LAST_ERROR
        LAST_ERROR = repr(_e)
        return _ORIG_RUN(self, *args, grid=grid, warmup=warmup, **kwargs)


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    _jit.JITFunction.run = _fast_run

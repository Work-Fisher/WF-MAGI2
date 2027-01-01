# -*- coding: utf-8 -*-
"""Preflight check for the WF-MAGI2 CPU optimization patch. Prints a JSON report and human checks.

Usage: python preflight_check.py --comfyui-root "<ComfyUI root>"
"""
import argparse, json, os, platform, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui-root", required=True)
    a = ap.parse_args()
    rep = {"os": platform.platform(), "python": sys.version.split()[0], "comfyui_root": a.comfyui_root}

    # --- torch / triton (no CUDA init unless available) ---
    try:
        import torch
        rep["torch"] = torch.__version__
        try:
            rep["cuda_available"] = bool(torch.cuda.is_available())
            if rep["cuda_available"]:
                dev = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(dev)
                rep["gpu_name"] = props.name
                rep["compute_capability"] = "%d.%d" % (props.major, props.minor)
                rep["vram_total_gib"] = round(props.total_memory / 1024**3, 2)
                try:
                    free, _ = torch.cuda.mem_get_info(dev)
                    rep["vram_free_gib_now"] = round(free / 1024**3, 2)
                except Exception:
                    pass
        except Exception as e:
            rep["cuda_error"] = repr(e)
    except Exception as e:
        rep["torch"] = "IMPORT_ERROR: %r" % (e,)

    try:
        import triton
        import triton.runtime.jit as jit
        rep["triton"] = getattr(triton, "__version__", "unknown")
        rep["triton_fastlaunch_api"] = bool(hasattr(jit, "compute_cache_key")
                                            and hasattr(jit.JITFunction, "run"))
    except Exception as e:
        rep["triton"] = "IMPORT_ERROR: %r" % (e,)

    # --- plugin ---
    root = Path(a.comfyui_root) / "custom_nodes" / "WF-MAGI2"
    rep["plugin_path"] = str(root)
    rep["plugin_exists"] = root.is_dir()
    if root.is_dir():
        changes = ""
        try:
            changes = (root / "CHANGES.md").read_text(encoding="utf-8", errors="ignore")[:4000]
        except Exception:
            pass
        rep["changelog_has_v3"] = "v3 外测版" in changes
        rep["has_v4_ada_fp8"] = (root / "backend" / "ada_fp8.py").exists()
        blob = ""
        for rel in ("backend/nvme_io.py", "backend/stream.py", "backend/memory.py", "backend/grouped.py",
                    "backend/cuda_cache.py", "backend/fastlaunch.py", "__init__.py"):
            try:
                blob += (root / rel).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                pass
        rep["has_nvme_stream_markers"] = ("nvme_dynamic" in blob and "ExpertStream" in blob)
        rep["patch_markers"] = {
            "A0_cuda_cache": "cuda_cache" in blob,
            "A1_shared_table": "_shared_table" in blob,
            "A4_io_resources": "_io_resources" in blob,
            "A5_pipeline_gate": "rows * 8 * 1024 + 512 * 1024**2" in blob,
            "A6_fuse_rot": "fuse_rot = down.rotated and options.fast_grouped_mm" in blob,
            "A7_fastlaunch": "fastlaunch" in blob,
            "A8_chunk_rule": "2048 if spare >= 1.0 else 512" in blob,
        }
        rep["already_patched"] = all(rep["patch_markers"].values())
        rep["monitor_installed"] = (Path(a.comfyui_root) / "custom_nodes" / "WF-MAGI2-Monitor").is_dir()

    # --- verdict hints ---
    todo = []
    if platform.system() != "Windows":
        todo.append("STOP: not Windows (NVMe direct path unsupported)")
    if not rep.get("plugin_exists"):
        todo.append("STOP: WF-MAGI2 plugin not found at given root")
    if rep.get("has_v4_ada_fp8"):
        todo.append("STOP: target is v4.x (ada_fp8.py present) — do not overwrite; merge manually")
    if rep.get("plugin_exists") and not rep.get("changelog_has_v3"):
        todo.append("WARN: CHANGES.md does not mention v3 外测版 — confirm base version with the user")
    if rep.get("triton") and str(rep.get("triton")).startswith("IMPORT_ERROR"):
        todo.append("WARN: triton not importable — A7 will fall back, rest may apply")
    elif rep.get("triton") and rep.get("triton") != "3.6.0":
        todo.append("WARN: triton != 3.6.0 — fastlaunch may fall back (no crash)")
    if not rep.get("cuda_available", False):
        todo.append("STOP: CUDA not available")
    elif rep.get("compute_capability"):
        try:
            major = int(str(rep["compute_capability"]).split(".")[0])
            if major < 8:
                todo.append("STOP: compute capability < 8.0 (SM80+ required for the fast paths)")
        except Exception:
            pass
    if rep.get("already_patched"):
        todo.append("INFO: patch markers already present — skip install, go straight to verification")
    rep["action_items"] = todo or ["OK to proceed: backup, then install, then verify"]
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

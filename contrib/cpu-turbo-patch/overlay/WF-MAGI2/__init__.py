"""WF-MAGI2 ComfyUI acceleration nodes."""
from .backend import cuda_cache as _cuda_cache
_cuda_cache.install()
try:
    from .backend import fastlaunch as _fastlaunch
    _fastlaunch.install()
except Exception:
    pass
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .backend.auto_accel import startup

WEB_DIRECTORY = "./web"
startup()
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

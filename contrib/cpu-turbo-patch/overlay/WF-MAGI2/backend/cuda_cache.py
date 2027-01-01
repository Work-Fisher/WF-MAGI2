"""Cache static CUDA device queries (capability/properties) used on every kernel launch / unpack check."""
import torch

_ORIG_CAP = torch.cuda.get_device_capability
_ORIG_PROPS = torch.cuda.get_device_properties
_CAP = {}
_PROPS = {}
_INSTALLED = False


def _key(device):
    if device is None:
        try:
            return torch.cuda.current_device()
        except Exception:
            return "cuda"
    if isinstance(device, int):
        return device
    try:
        d = torch.device(device)
        return d.index if d.index is not None else torch.cuda.current_device()
    except Exception:
        return str(device)


def _cap(device=None):
    k = _key(device)
    v = _CAP.get(k)
    if v is None:
        v = _ORIG_CAP(device)
        _CAP[k] = v
    return v


def _props(device=None):
    k = _key(device)
    v = _PROPS.get(k)
    if v is None:
        v = _ORIG_PROPS(device)
        _PROPS[k] = v
    return v


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    torch.cuda.get_device_capability = _cap
    torch.cuda.get_device_properties = _props
    try:
        from triton.runtime import driver as _driver
        d = _driver.active
        if getattr(d, "get_device_capability", None) is _ORIG_CAP:
            d.get_device_capability = _cap
    except Exception:
        pass

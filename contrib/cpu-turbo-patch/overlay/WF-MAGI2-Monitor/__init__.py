"""WF-MAGI2 floating progress monitor: frontend panel + tiny read-only status route."""
import json
import os
import tempfile
from pathlib import Path

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"


def _status_file():
    override = os.environ.get("WF_MAGI2_STATUS_FILE")
    if override:
        return Path(override)
    base = os.environ.get("WF_MAGI2_TEMP_DIR") or tempfile.gettempdir()
    return Path(base) / "wf_magi2_live_status.json"


STATUS_FILE = _status_file()


def _read_status():
    try:
        return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "idle"}


try:
    from aiohttp import web
    from server import PromptServer

    routes = PromptServer.instance.routes

    @routes.get("/wf_magi2_monitor/status")
    async def wf_magi2_monitor_status(request):
        return web.json_response(_read_status(), headers={"Cache-Control": "no-store"})
except Exception:
    pass

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

"""Tiny atomic JSON status file for the optional WF-MAGI2-Monitor panel (works for UI and API runs).

Location: $WF_MAGI2_STATUS_FILE if set, else <$WF_MAGI2_TEMP_DIR or system temp>/wf_magi2_live_status.json.
"""
import json, os, tempfile, time
from pathlib import Path


def status_file():
    override = os.environ.get("WF_MAGI2_STATUS_FILE")
    if override:
        return Path(override)
    base = os.environ.get("WF_MAGI2_TEMP_DIR") or tempfile.gettempdir()
    return Path(base) / "wf_magi2_live_status.json"


STATUS_FILE = status_file()
_TMP = STATUS_FILE.with_suffix(".tmp")


def write_status(data):
    try:
        data["updated"] = time.time()
        _TMP.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(_TMP, STATUS_FILE)
    except Exception:
        pass

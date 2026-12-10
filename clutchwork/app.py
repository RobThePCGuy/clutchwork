"""Clutchwork as an app on this computer: start it (or reach the copy already running) and open the browser.

    Clutchwork.exe                 open Clutchwork
    Clutchwork.exe model.ldr       open Clutchwork on that file (how a double-click in Windows arrives)

Everything stays on this computer: the server listens on 127.0.0.1 only, models are read from disk, nothing
about the person or their models is sent anywhere. The only download is the LDraw parts library, on the first
start, and only after the page has said what it is and the person has said yes.
"""
from __future__ import annotations

import json
import secrets
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from .first_run import data_dir
from .server import find_library, serve

PORTS = range(8765, 8775)


def bundled_models() -> list[Path]:
    """The sets that come with the app (LDraw's Official Model Repository files, each keeping its author's
    credit), beside the program when installed, or the project's own folder when run from source."""
    here = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return [d for d in (here / "models", Path(sys.executable).parent / "models") if d.is_dir()][:1]


def my_models() -> Path:
    d = Path.home() / "Documents" / "Clutchwork models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def running() -> tuple[int, str] | None:
    """The port and secret of a Clutchwork already running for this person, if it still answers."""
    f = data_dir() / "running.json"
    try:
        info = json.loads(f.read_text("utf-8"))
        with urllib.request.urlopen(f"http://127.0.0.1:{info['port']}/api/setup", timeout=2) as r:
            if r.status == 200:
                return info["port"], info["token"]
    except (OSError, ValueError, KeyError):
        pass
    return None


def hand_over(port: int, token: str, file: Path) -> str | None:
    """Give a file opened from Windows to the running app; it keeps its own copy. Returns that copy's path."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/open-file", method="POST",
                                 data=json.dumps({"path": str(file)}).encode(),
                                 headers={"X-Clutchwork": token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read()).get("path")
    except OSError:
        return None


def show(port: int):
    """The page. A file handed over is already opening in the app, and every page shows what the app has open:
    Windows can drop the part of an address after '#' on its way to the browser, so nothing rides on it."""
    webbrowser.open(f"http://127.0.0.1:{port}/")


def main():
    file = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    if found := running():                      # already open: hand the file over and show it
        port, token = found
        if file:
            hand_over(port, token, file)
        show(port)
        return
    token = secrets.token_urlsafe(24)
    for port in PORTS:                          # 8765 unless another program has it
        try:
            srv, st = serve([*bundled_models(), my_models()], port, find_library(required=False), token)
            break
        except OSError:
            continue
    else:
        raise SystemExit("Clutchwork could not find a free port on this computer (8765 to 8774).")
    home = data_dir()
    home.mkdir(parents=True, exist_ok=True)
    (home / "running.json").write_text(json.dumps({"port": port, "token": token, "started": time.time()}), "utf-8")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if file:
        hand_over(port, token, file)
    show(port)
    try:   # with no page open for ten minutes, close: the next double-click starts it again
        while st.viewers or st.loading or time.time() - st.alone_since < 600:
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    (home / "running.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()

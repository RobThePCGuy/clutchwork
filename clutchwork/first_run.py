"""First start on a new computer: fetch the LDraw parts library, only when the person asks for it.

The library is made by the LDraw community and shared under the Creative Commons Attribution 4.0 licence
(library.ldraw.org). Clutchwork downloads the official complete library once, into the person's own folder,
and never sends anything about them or their models anywhere.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

LIBRARY_URL = "https://library.ldraw.org/library/updates/complete.zip"
CREDIT = ("LEGO parts shapes: the LDraw parts library, by the LDraw community, shared under the Creative Commons "
          "Attribution 4.0 licence (library.ldraw.org). LDraw is a trademark of the Estate of James Jessiman. "
          "LEGO is a trademark of the LEGO Group, which does not sponsor or endorse this app.")


def moved_from(old: Path, new: Path) -> Path:
    """`new`, after moving the folder an older version kept under its earlier name (Technic Lab) into place."""
    if old.is_dir() and not new.exists():
        try:
            old.rename(new)
        except OSError:
            return old          # in use or not ours to move: keep using it where it is
    return new


def data_dir() -> Path:
    """Where Clutchwork keeps what it downloads, per person: %LOCALAPPDATA%\\Clutchwork on Windows."""
    base = Path(os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share"))
    return moved_from(base / "TechnicLab", base / "Clutchwork")


def own_library() -> Path:
    return data_dir() / "ldraw"


class Fetch:
    """One download of the parts library, with progress the page can show."""

    def __init__(self):
        self.state = "idle"         # idle, downloading, unpacking, done, failed
        self.got = 0
        self.total = 0
        self.why = ""
        self._lock = threading.Lock()

    def report(self) -> dict:
        return {"state": self.state, "got": self.got, "total": self.total, "why": self.why,
                "url": LIBRARY_URL, "credit": CREDIT}

    def start(self, done=None) -> bool:
        with self._lock:
            if self.state in ("downloading", "unpacking"):
                return False
            self.state, self.got, self.total, self.why = "downloading", 0, 0, ""
        threading.Thread(target=self._run, args=(done,), daemon=True).start()
        return True

    def _run(self, done):
        home = data_dir()
        home.mkdir(parents=True, exist_ok=True)
        part = home / "complete.zip.part"
        try:
            req = urllib.request.Request(LIBRARY_URL, headers={"User-Agent": "Clutchwork"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
                self.total = int(r.headers.get("Content-Length") or 0)
                while chunk := r.read(1 << 16):
                    out.write(chunk)
                    self.got += len(chunk)
            self.state = "unpacking"
            fresh = home / "ldraw.new"
            shutil.rmtree(fresh, ignore_errors=True)
            with zipfile.ZipFile(part) as z:
                for m in z.infolist():          # the archive holds one folder, ldraw/; refuse anything outside it
                    target = (home / m.filename).resolve()
                    if not str(m.filename).replace("\\", "/").startswith("ldraw/") or home.resolve() not in target.parents:
                        raise ValueError(f"unexpected file in the download: {m.filename}")
                z.extractall(fresh)
            if not (fresh / "ldraw" / "parts").is_dir():
                raise ValueError("the download did not hold a parts library")
            old = own_library()
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
            (fresh / "ldraw").rename(old)
            shutil.rmtree(fresh, ignore_errors=True)
            part.unlink(missing_ok=True)
            self.state = "done"
            if done:
                done(old)
        except Exception as e:      # the page says what went wrong and offers to try again
            self.state, self.why = "failed", f"{type(e).__name__}: {e}"
            time.sleep(0)

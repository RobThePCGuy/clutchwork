"""Fetch LEGO's own building-instruction PDFs for the sets in a model folder, for writing the answer key.

    python tools/fetch_instructions.py models/omr [--only 42082,8880]

The PDFs are research material: they land in instructions/<set>/ (gitignored), are never committed and
never shipped. Only page and step references go into data/functions/. A sources.json beside them records
the URL each file came from and when, so every reference in the answer key can be traced to its book.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "instructions"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
PAGE = "https://www.lego.com/en-us/service/building-instructions/{}"
PDF = re.compile(r'https://www\.lego\.com/cdn/product-assets/product\.bi\.[a-z.]+\.pdf/[^"\\]+?\.pdf')


def get(url: str, timeout: float = 60, tries: int = 4) -> bytes:
    req = urllib.request.Request(urllib.parse.quote(url, safe=":/?=&%"), headers=UA)
    for n in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (ConnectionError, TimeoutError, urllib.error.URLError):
            if n == tries - 1:
                raise
            time.sleep(5 * (n + 1))     # the site drops connections now and then: wait and ask again


def fetch(set_no: str) -> dict:
    folder = OUT / set_no
    folder.mkdir(parents=True, exist_ok=True)
    html = get(PAGE.format(set_no)).decode("utf-8", "replace")
    urls = sorted(set(PDF.findall(html)))
    got = []
    for u in urls:
        name = urllib.parse.unquote(u.rsplit("/", 1)[1])
        dest = folder / name
        if not dest.exists() or dest.stat().st_size == 0:
            dest.write_bytes(get(u, 300))
        got.append({"file": name, "url": u, "bytes": dest.stat().st_size})
    meta = {"set": set_no, "page": PAGE.format(set_no), "fetched": time.strftime("%Y-%m-%d"), "files": got}
    (folder / "sources.json").write_text(json.dumps(meta, indent=1), "utf-8")
    return meta


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")), "")
    sets = sorted({re.match(r"(\d+)", f.name).group(1) for d in args or ["models/omr"]
                   for f in Path(d).glob("*.*") if re.match(r"\d+", f.name)})
    if only:
        sets = [s for s in sets if s in only.split(",")]
    for s in sets:
        try:
            m = fetch(s)
            print(f"{s}: {len(m['files'])} PDF(s), {sum(f['bytes'] for f in m['files']) / 1e6:.0f} MB", flush=True)
        except Exception as e:  # a set with no page, or a network fault: say so, carry on
            print(f"{s}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()

r"""Build the Windows app and its installer: dist/Clutchwork-Setup.exe.

    .venv-build\Scripts\python tools\build_app.py

Needs the build environment (.venv-build with pyinstaller, mujoco, numpy) and Inno Setup 6. The installer
carries Python, MuJoCo, the viewer, the sets in models/omr and their answer key and corrections.
The LDraw parts library is fetched by the app itself on first start, after asking.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ISCC = [Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe")]


def version() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return f"0.1.{sha}"


def main():
    shutil.rmtree(ROOT / "build", ignore_errors=True)
    shutil.rmtree(ROOT / "dist" / "Clutchwork", ignore_errors=True)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed", "--name", "Clutchwork",
                    "--collect-all", "mujoco", "--add-data", f"{ROOT / 'web'};web",
                    "--add-data", f"{ROOT / 'data' / 'functions'};data/functions",
                    "--add-data", f"{ROOT / 'data' / 'corrections'};data/corrections",
                    "--add-data", f"{ROOT / 'packaging' / 'model-sha256.json'};packaging",
                    "--paths", str(ROOT), "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build"),
                    "--specpath", str(ROOT / "build"), str(ROOT / "packaging" / "launch.py")], check=True, cwd=ROOT)
    iscc = next((p for p in ISCC if p.exists()), None)
    if not iscc:
        raise SystemExit("Inno Setup 6 is not installed (winget install JRSoftware.InnoSetup --scope user)")
    subprocess.run([str(iscc), str(ROOT / "packaging" / "Clutchwork.iss")], check=True, cwd=ROOT / "packaging",
                   env={**os.environ, "CLUTCHWORK_VERSION": version()})
    out = ROOT / "dist" / "Clutchwork-Setup.exe"
    print(f"{out}  {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

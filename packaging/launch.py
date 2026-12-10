"""What Clutchwork.exe runs. With no console window, anything the app prints goes to a log in its own folder."""
import sys

from clutchwork.first_run import data_dir

if getattr(sys, "frozen", False):
    home = data_dir()
    home.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(home / "app.log", "a", encoding="utf-8", buffering=1)

from clutchwork.app import main  # noqa: E402

main()

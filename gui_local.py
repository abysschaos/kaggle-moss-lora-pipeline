"""Thin launcher entrypoint preserving full compatibility with existing startup scripts and .exe wrapper."""

import io
import os
import sys


class _NullStream(io.TextIOBase):
    """Fallback text stream for windowless pythonw.exe launches where stdout/stderr are None."""

    encoding = "utf-8"
    errors = "ignore"

    def writable(self):
        return True

    def readable(self):
        return False

    def isatty(self):
        return False

    def write(self, s):
        return len(str(s)) if s is not None else 0

    def writelines(self, lines):
        return None

    def flush(self):
        return None


def _ensure_windowless_std_streams():
    """Guard against sys.stdout/sys.stderr being None under pythonw.exe to prevent third-party isatty() crashes."""
    was_windowless = sys.stdout is None and sys.stderr is None
    if sys.stdout is None:
        sys.stdout = _NullStream()
    if sys.stderr is None:
        sys.stderr = _NullStream()
    if was_windowless:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


_ensure_windowless_std_streams()

from core import load_app_version, resolve_cli_python
from ui import ModernLocalTrainerGUI, run_gui

APP_VERSION = load_app_version()
_resolve_cli_python = resolve_cli_python

__all__ = [
    "APP_VERSION",
    "ModernLocalTrainerGUI",
    "_resolve_cli_python",
    "run_gui",
]

if __name__ == "__main__":
    try:
        run_gui()
    except Exception:
        import traceback

        err_log = os.environ.get("MOSS_STARTUP_ERROR_LOG", "").strip()
        if err_log:
            try:
                from pathlib import Path

                p = Path(err_log)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(traceback.format_exc(), encoding="utf-8")
            except Exception:
                pass
        raise

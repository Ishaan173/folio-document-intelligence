"""Resolve OCR without changing the machine's PATH."""
import os
from pathlib import Path
import shutil
import sys


def windows_candidates(env):
    local = env.get("LOCALAPPDATA")
    if not local and env.get("USERPROFILE"):
        local = Path(env["USERPROFILE"]) / "AppData" / "Local"
    if local:
        for base in (Path(local) / "Programs", Path(local)):
            for folder in ("Tesseract-OCR", "Tesseract"):
                yield base / folder / "tesseract.exe"
        yield Path(local) / "Microsoft" / "WinGet" / "Links" / "tesseract.exe"
    for var in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        if env.get(var):
            yield Path(env[var]) / "Tesseract-OCR" / "tesseract.exe"


def tesseract():
    explicit = os.getenv("TESSERACT_CMD", "").strip().strip('"')
    if explicit:
        return shutil.which(os.path.expandvars(os.path.expanduser(explicit)))
    found = shutil.which("tesseract")
    if found or sys.platform != "win32":
        return found
    return next((str(p) for p in windows_candidates(os.environ) if p.is_file()), None)

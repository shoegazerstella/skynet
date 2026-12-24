"""Speech to text for assist.py, through listen.swift (Apple's on-device models)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, BUILT_IN = HERE / "listen.swift", HERE / "listen"           # the release app contains it already built
BINARY = BUILT_IN if BUILT_IN.exists() else HERE.parent / ".build" / "listen"


class VoiceError(RuntimeError):
    pass


def build():
    """Compile listen.swift when needed. Needs Xcode or its command line tools."""
    if BINARY == BUILT_IN or BINARY.exists() and BINARY.stat().st_mtime >= SOURCE.stat().st_mtime:
        return
    BINARY.parent.mkdir(exist_ok=True)
    tmp = BINARY.with_suffix(".tmp")
    try:
        r = subprocess.run(["swiftc", "-O", "-parse-as-library", str(SOURCE), "-o", str(tmp)],
                           capture_output=True, text=True)
    except FileNotFoundError:
        raise VoiceError("swiftc not found. Install the Xcode command line tools: xcode-select --install") from None
    if r.returncode:
        raise VoiceError("Could not build listen.swift:\n" + r.stderr[-1500:])
    os.replace(tmp, BINARY)


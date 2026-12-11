"""Konsol çıktısını kod sayfası sorunlarından arındırır."""

import sys


def configure_console() -> None:
    """Farklı terminallerde Unicode karakterler yazılabilir olsun."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

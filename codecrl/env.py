"""Load KEY=VALUE pairs from the project's .env into os.environ (never printed)."""
import os
from pathlib import Path


def load_env(path: str | Path | None = None) -> None:
    p = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        k, _, v = line.partition("=")
        if k.strip() and v.strip() and not line.lstrip().startswith("#"):
            os.environ.setdefault(k.strip(), v.strip())

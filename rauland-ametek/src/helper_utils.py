from pathlib import Path
from typing import Optional, List
import pandas as pd

# ---------- helpers ----------
def sniff_compression(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            head = f.read(4)
    except Exception:
        return "plain"
    if len(head) == 0:
        return "empty"
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head[:2] in (b"HT",) or head.startswith(b"<!"):
        return "html"
    return "plain"


def try_read_csv(path: Path) -> Optional[pd.DataFrame]:
    kind = sniff_compression(path)
    if kind in ("empty", "html"):
        return None
    try:
        return pd.read_csv(path, compression="gzip" if kind == "gzip" else None, low_memory=False)
    except Exception:
        return None


def infer_keys_from_path(p: Path):
    try:
        csn = int(p.parent.name)
        mrn = int(p.parent.parent.name)
        return mrn, csn
    except Exception:
        return None, None


def pick_timestamp_column(columns: List[str]) -> Optional[str]:
    lowers = {c.lower(): c for c in columns}
    for key in ("polltime", "alarmtime", "time", "timestamp", "eventtime"):
        if key in lowers:
            return lowers[key]
    for c in columns:
        if any(k in c.lower() for k in ("time", "ts", "date")):
            return c
    return None
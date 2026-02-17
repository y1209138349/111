from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd

# --------- helpers ---------

def sniff_compression(path: Path) -> str:
    """Return 'gzip'|'empty'|'html'|'plain' based on magic bytes."""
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
    """Robust CSV reader for .csv or .csv.gz; returns None on failure/empty."""
    kind = sniff_compression(path)
    if kind in ("empty", "html"):
        return None
    try:
        if kind == "gzip":
            df = pd.read_csv(path, compression="gzip", low_memory=False)
        else:
            df = pd.read_csv(path, low_memory=False)
        if df is None or df.empty:
            return None
        return df
    except Exception:
        # final fallback
        try:
            return pd.read_csv(path, low_memory=False)
        except Exception:
            return None

def infer_keys_from_path(p: Path) -> Tuple[Optional[int], Optional[int]]:
    """Infer aMRN/aCSN from .../<mrn>/<csn>/ALARMp<mrn>e<csn>*.csv.gz"""
    try:
        csn = int(p.parent.name)
        mrn = int(p.parent.parent.name)
        return mrn, csn
    except Exception:
        return None, None

def pick_timestamp_column(columns: List[str]) -> Optional[str]:
    """Choose the most likely alarm timestamp column."""
    lowers = {c.lower(): c for c in columns}
    for key in ("polltime", "alarmtime", "time", "timestamp", "eventtime"):
        if key in lowers:
            return lowers[key]
    # try contains
    for c in columns:
        cl = c.lower()
        if "time" in cl or "ts" in cl or "date" in cl:
            return c
    return None

# --------- main ---------

def collect_alarms(root: Path,
                   mrn: Optional[int],
                   csn: Optional[int],
                   max_files: Optional[int]) -> pd.DataFrame:
    """Scan telemetry root, load alarm files, normalize, and return DataFrame."""
    if mrn and csn:
        files = sorted((root / str(mrn) / str(csn)).glob(f"ALARMp{mrn}e{csn}*.csv*"))
    elif mrn and not csn:
        files = []
        for csn_dir in (root / str(mrn)).iterdir():
            if not csn_dir.is_dir():
                continue
            files.extend(sorted(csn_dir.glob(f"ALARMp{mrn}e**.csv*")))
    else:
        files = sorted(root.rglob("ALARMp*e*.csv*"))

    if max_files:
        files = files[:max_files]

    kept, skipped_empty, skipped_html, skipped_fail = 0, 0, 0, 0
    parts: List[pd.DataFrame] = []

    print(f"[scan] candidate files: {len(files)}")
    for i, f in enumerate(files, 1):
        kind = sniff_compression(f)
        if kind == "empty":
            skipped_empty += 1
            continue
        if kind == "html":
            skipped_html += 1
            continue
        df = try_read_csv(f)
        if df is None or df.empty:
            skipped_fail += 1
            continue
        m, c = infer_keys_from_path(f)
        df["aMRN"] = m
        df["aCSN"] = c

        # try to find a timestamp column and normalize to naïve datetime
        ts_col = pick_timestamp_column(list(df.columns))
        if ts_col is None:
            # no usable timestamp -> skip
            skipped_fail += 1
            continue
        try:
            df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True).dt.tz_localize(None)
        except Exception:
            df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        # drop rows without timestamp
        df = df.dropna(subset=[ts_col])
        if df.empty:
            skipped_fail += 1
            continue

        # keep a minimal + raw cols
        base_cols = ["aMRN", "aCSN", ts_col]
        # prefer common semantic columns if present
        candidates = [c for c in df.columns if c not in base_cols]
        # keep up to 25 additional columns to avoid exploding memory
        keep_cols = base_cols + candidates[:25]
        parts.append(df[keep_cols].copy())
        kept += 1

        if i % 500 == 0:
            print(f"[progress] processed {i}/{len(files)} files; kept={kept}  skip_empty={skipped_empty}  skip_html={skipped_html}  skip_fail={skipped_fail}")

    if not parts:
        print(f"[result] no usable alarm rows. kept={kept}, skip_empty={skipped_empty}, skip_html={skipped_html}, skip_fail={skipped_fail}")
        return pd.DataFrame()

    out = pd.concat(parts, ignore_index=True)
    # normalize a common name for timestamp for downstream use
    ts_col = pick_timestamp_column(list(out.columns))
    if ts_col and ts_col != "alarm_time":
        out = out.rename(columns={ts_col: "alarm_time"})
    print(f"[result] rows={len(out):,}  files_kept={kept}  skip_empty={skipped_empty}  skip_html={skipped_html}  skip_fail={skipped_fail}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Collect Rauland telemetry alarms into one CSV.")
    ap.add_argument("--root", required=True, help="telemetry-data root directory")
    ap.add_argument("--out", required=True, help="output CSV path (in your project directory)")
    ap.add_argument("--mrn", type=int, default=None, help="optional filter: aMRN")
    ap.add_argument("--csn", type=int, default=None, help="optional filter: aCSN (requires --mrn)")
    ap.add_argument("--max-files", type=int, default=None, help="limit number of files to scan (debug)")
    args = ap.parse_args()

    root = Path(args.root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    alarms = collect_alarms(root, args.mrn, args.csn, args.max_files)

    if alarms.empty:
        print("No alarms collected. Nothing saved.")
        return

    alarms.to_csv(out_path, index=False)
    print(f"Saved: {out_path}  (size ~ {out_path.stat().st_size/1024/1024:.2f} MB)")

if __name__ == "__main__":
    main()

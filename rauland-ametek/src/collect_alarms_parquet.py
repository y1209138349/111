"""Collect Rauland telemetry alarms and write summaries to Parquet."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from src.config_utils import load_config
from src.helper_utils import (
    try_read_csv,
    pick_timestamp_column,
)


# ---------------------------------------------------------------------
# Alarm summarization
# ---------------------------------------------------------------------
def summarize_alarms_all_mrns(root_path: Path,
                              mrns: List[int],
                              out_path: Path) -> None:
    """
    Summarize alarms for all MRNs, adding earliest/latest/median timestamps.

    Parameters
    ----------
    root_path : Path
        Directory containing MRN subdirectories.
    mrns : list[int]
        MRNs to process.
    out_path : Path
        Output Parquet file.
    """
    writer = None
    total_rows = 0

    schema = pa.schema(
        [
            ("alarmName", pa.string()),
            ("abnormalFlags", pa.string()),
            ("count", pa.int64()),
            ("earliest_time", pa.timestamp("ns")),
            ("latest_time", pa.timestamp("ns")),
            ("median_time", pa.timestamp("ns")),
            ("aMRN", pa.int64()),
            ("aCSN", pa.int64()),
        ]
    )

    for mrn in tqdm(mrns, desc="Processing MRNs", unit="MRN"):
        mrn_path = root_path / str(mrn)

        # If MRN folder missing → placeholder row
        if not mrn_path.exists():
            df_placeholder = pd.DataFrame(
                [
                    {
                        "alarmName": "",
                        "abnormalFlags": "",
                        "count": 0,
                        "earliest_time": pd.NaT,
                        "latest_time": pd.NaT,
                        "median_time": pd.NaT,
                        "aMRN": mrn,
                        "aCSN": 0,
                    }
                ]
            )
            table = pa.Table.from_pandas(
                df_placeholder,
                schema=schema,
                preserve_index=False,
            )
            if writer is None:
                writer = pq.ParquetWriter(
                    out_path,
                    schema,
                    compression="snappy",
                )
            writer.write_table(table)
            total_rows += 1
            continue

        # Iterate CSN folders
        for csn_dir in [
            d for d in mrn_path.iterdir()
            if d.is_dir() and d.name.isdigit()
        ]:
            csn = int(csn_dir.name)

            files = sorted(
                csn_dir.glob(f"ALARMp{mrn}e{csn}*.csv*")
            )

            # If CSN folder missing CSVs → placeholder row
            if not files:
                df_placeholder = pd.DataFrame(
                    [
                        {
                            "alarmName": "",
                            "abnormalFlags": "",
                            "count": 0,
                            "earliest_time": pd.NaT,
                            "latest_time": pd.NaT,
                            "median_time": pd.NaT,
                            "aMRN": mrn,
                            "aCSN": csn,
                        }
                    ]
                )
                table = pa.Table.from_pandas(
                    df_placeholder, schema=schema, preserve_index=False
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        out_path,
                        schema,
                        compression="snappy",
                    )
                writer.write_table(table)
                total_rows += 1
                continue

            # Process each CSV
            for csv_path in tqdm(
                files,
                desc=f"MRN {mrn} files",
                leave=False,
                unit="file",
            ):
                df = try_read_csv(csv_path)
                if df is None or df.empty:
                    continue

                ts_col = pick_timestamp_column(df.columns)
                if ts_col is None or df[ts_col].isna().all():
                    continue

                df[ts_col] = pd.to_datetime(
                    df[ts_col],
                    errors="coerce",
                    utc=True,
                ).dt.tz_localize(None)

                df = df.dropna(subset=[ts_col])
                if df.empty:
                    continue

                df["alarmName"] = df["alarmName"].astype(str)
                df["abnormalFlags"] = df["abnormalFlags"].astype(str)

                grouped_df = (
                    df.groupby(
                        ["alarmName", "abnormalFlags"],
                        dropna=False,
                    )
                    .agg(
                        count=("alarmName", "size"),
                        earliest_time=(ts_col, "min"),
                        latest_time=(ts_col, "max"),
                        median_time=(
                            ts_col,
                            lambda x: (
                                x.sort_values().iloc[len(x) // 2]
                                if len(x) > 0
                                else pd.NaT
                            ),
                        ),
                    )
                    .reset_index()
                )

                grouped_df["aMRN"] = mrn
                grouped_df["aCSN"] = csn

                table = pa.Table.from_pandas(
                    grouped_df,
                    schema=schema,
                    preserve_index=False,
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        out_path,
                        schema,
                        compression="snappy",
                    )
                writer.write_table(table)
                total_rows += len(grouped_df)

    if writer:
        writer.close()
        print(
            f"\nFinished writing {total_rows:,} rows "
            f"with time stats to {out_path}"
        )
    else:
        print("\nNo data found to write.")


# ---------------------------------------------------------------------
# MRN batching
# ---------------------------------------------------------------------
def split_mrns(root_path: Path,
               batch_size: int,
               seed: int = 42) -> List[List[int]]:
    """
    Return deterministic pseudo-randomized MRN batches.

    Parameters
    ----------
    root_path : Path
        Directory containing MRN folders.
    batch_size : int
        Size of each batch.
    seed : int
        RNG seed for reproducibility.
    """
    random.seed(seed)
    mrns = [
        int(p.name)
        for p in root_path.iterdir()
        if p.is_dir() and p.name.isdigit()
    ]
    random.shuffle(mrns)

    return [
        mrns[i:i + batch_size]
        for i in range(0, len(mrns), batch_size)
    ]


# ---------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------
def collect_alarms_parquet(config_path="config/config.yaml") -> None:
    """Entry point for collecting alarms into Parquet."""
    cfg = load_config(config_path)
    cfg_collect = cfg.get("collect_alarms", {})
    cfg_paths = cfg.get("paths", {})

    raw_root = cfg_paths.get("raw_root")
    out_path = cfg_collect.get("out")

    if raw_root is None or out_path is None:
        raise ValueError(
            "config.yaml must define paths.raw_root and collect_alarms.out"
        )

    root = Path(raw_root)
    out_base = Path(out_path)
    out_base.parent.mkdir(parents=True, exist_ok=True)

    batch_size = cfg_collect.get("n")
    resume = cfg_collect.get("resume", False)
    seed = cfg_collect.get("seed", 42)

    # Batch mode
    if batch_size:
        batches = split_mrns(root, batch_size, seed)
        total_mrns = sum(len(b) for b in batches)
        print(
            f"[info] Split {total_mrns} MRNs into "
            f"{len(batches)} batches of up to {batch_size}"
        )

        # Check if all output files exist 
        all_exist = True 
        for i in range(1, len(batches) + 1): 
            batch_out = out_base.with_name(f"{out_base.stem}_batch_{i:03d}.parquet") 
            if not batch_out.exists(): 
                print(f"{batch_out} does not exist")
                all_exist = False 
                break 
        if all_exist: 
            print("[skip] All batch output files already exist. Nothing to do.") 
            return

        for i, batch in enumerate(batches, start=1):
            batch_out = out_base.with_name(
                f"{out_base.stem}_batch_{i:03d}.parquet"
            )

            if resume and batch_out.exists():
                print(f"[skip] {batch_out.name} already exists, skipping...")
                continue

            print(
                f"\n[batch {i}/{len(batches)}] Processing "
                f"{len(batch)} MRNs → {batch_out.name}"
            )
            summarize_alarms_all_mrns(root, batch, batch_out)

    else:
        # Single-run mode — you didn’t provide this function,
        # so define or import it appropriately.
        raise NotImplementedError(
            "Single-run mode requires collect_alarms_to_parquet(), "
            "which is not defined."
        )


if __name__ == "__main__":
    collect_alarms_parquet()

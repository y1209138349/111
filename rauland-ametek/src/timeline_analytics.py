# timeline_analytics.py
# -----------------------------------------------------------
# Patient timelines, episode summaries, readmission flags,
# and population metrics based on a long "events" table.
# -----------------------------------------------------------

from __future__ import annotations
import os
from typing import Iterable, Dict

import numpy as np
import pandas as pd

def _to_dt(s: pd.Series) -> pd.Series:
    """Coerce to pandas datetime; invalid parses become NaT."""
    return pd.to_datetime(s, errors="coerce")

def normalize_events(events: pd.DataFrame) -> pd.DataFrame:
    """Ensure required columns, parse datetimes, sort, recompute duration."""
    required = ["aMRN","aCSN","event_type","start_ts","end_ts","value","code","source"]
    out = events.copy()
    for c in required:
        if c not in out.columns:
            out[c] = pd.NA
    out["aMRN"] = pd.to_numeric(out["aMRN"], errors="coerce")
    out["aCSN"] = pd.to_numeric(out["aCSN"], errors="coerce")
    out["start_ts"] = _to_dt(out["start_ts"])
    out["end_ts"]   = _to_dt(out["end_ts"])
    out = out.dropna(subset=["aMRN","aCSN","start_ts"]).sort_values(
        ["aMRN","start_ts"], kind="mergesort").reset_index(drop=True)
    out["duration_hr"] = (out["end_ts"] - out["start_ts"]).dt.total_seconds()/3600.0
    return out

def build_episode_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate events to per-episode: admit/disch/LOS + event counts."""
    ev = normalize_events(events)
    ev["_end"] = ev["end_ts"].fillna(ev["start_ts"])
    ep = (ev.groupby(["aMRN","aCSN"], as_index=False)
            .agg(admit_ts=("start_ts","min"),
                 disch_ts=("_end","max"),
                 event_count=("event_type","size")))
    ep["LOS_hr"] = (ep["disch_ts"] - ep["admit_ts"]).dt.total_seconds()/3600.0
    type_counts = (ev.groupby(["aMRN","aCSN","event_type"]).size().rename("n").reset_index()
                     .pivot_table(index=["aMRN","aCSN"], columns="event_type", values="n", fill_value=0)
                     .reset_index())
    ep = ep.merge(type_counts, on=["aMRN","aCSN"], how="left").fillna(0)
    return ep

def add_readmission_flags(episodes: pd.DataFrame, windows_days: Iterable[int]=(7,30)) -> pd.DataFrame:
    """Per patient, compute gap to next admission and set readmission flags."""
    eps = episodes.copy()
    eps["admit_ts"] = _to_dt(eps["admit_ts"])
    eps["disch_ts"] = _to_dt(eps["disch_ts"])
    def _per_patient(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("admit_ts").copy()
        g["next_admit"] = g["admit_ts"].shift(-1)
        g["gap_to_next_hr"] = (g["next_admit"] - g["disch_ts"]).dt.total_seconds()/3600.0
        for d in windows_days:
            g[f"readmit_{d}d"] = (g["gap_to_next_hr"] <= d*24).fillna(False).astype(int)
        return g
    return eps.groupby("aMRN", group_keys=False).apply(_per_patient).reset_index(drop=True)

def population_metrics(episodes_with_flags: pd.DataFrame) -> Dict[str,float]:
    """Compute KPIs: LOS stats, readmission rates, events/24h."""
    df = episodes_with_flags.copy()
    kpis = {
        "n_patients": int(df["aMRN"].nunique()) if len(df) else 0,
        "n_episodes": int(len(df)),
        "los_hr_mean": float(df["LOS_hr"].mean(skipna=True)) if len(df) else np.nan,
        "los_hr_median": float(df["LOS_hr"].median(skipna=True)) if len(df) else np.nan,
        "los_hr_p90": float(df["LOS_hr"].quantile(0.90)) if len(df) else np.nan,
    }
    for c in [c for c in df.columns if c.startswith("readmit_") and c.endswith("d")]:
        kpis[f"{c}_rate"] = float(df[c].mean()) if len(df) else np.nan
    if "event_count" in df.columns:
        dens = (df["event_count"] / (df["LOS_hr"]/24.0)).replace([np.inf,-np.inf], np.nan)
        kpis["event_per_24h_mean"] = float(dens.mean(skipna=True))
    return kpis

def patient_timeline(
    events: pd.DataFrame,
    amrn: int,
    out_path: str = "timeline_flowsheet_alarm.html",
    alarms: pd.DataFrame | None = None,
    alarm_time_col: str = "earliest_time",
    alarm_label_col: str = "alarmName",
    alarm_flags_col: str = "abnormalFlags",
    flow_metric: str | None = None,
) -> str:
    """
    Visualize flowsheet time series for a single patient with the first alarm time overlaid.

    - X-axis: time.
    - Y-axis: flowsheet value.
    - Multiple flowsheet metrics are available via a dropdown selector.
    - Only the FIRST alarm for this patient is shown, as a vertical reference line
      with an annotation (alarm name + flags).
    """
    # -------- Path handling --------
    # Make sure out_path is a string and the output directory exists.
    out_path = str(out_path)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    # -------- Filter events for this patient and flowsheet rows --------
    ev = normalize_events(events)
    d = ev[ev["aMRN"] == amrn].copy()
    if d.empty:
        raise ValueError(f"No events for aMRN={amrn}")

    # Keep only flowsheet events with valid timestamps, values, and codes.
    fl = d[d["event_type"] == "flowsheet"].copy()
    fl = fl.dropna(subset=["start_ts", "value", "code"])
    if fl.empty:
        raise ValueError(f"No flowsheet events for aMRN={amrn}")

    fl["code"] = fl["code"].astype(str)
    fl["value_num"] = pd.to_numeric(fl["value"], errors="coerce")
    fl = fl.dropna(subset=["value_num"])

    # Basic time window of the flowsheet data for this patient.
    t_min = fl["start_ts"].min()
    t_max = fl["start_ts"].max()

    # -------- Identify the first alarm for this patient --------
    alm_first_time = None
    alm_first_label = ""
    alm_first_flags = ""

    if alarms is not None and alarm_time_col in alarms.columns:
        alm = alarms.copy()
        alm["aMRN"] = pd.to_numeric(alm["aMRN"], errors="coerce")
        alm = alm[alm["aMRN"] == amrn]

        # If aCSN is available, restrict alarms to this patient's admissions.
        if "aCSN" in alm.columns and "aCSN" in d.columns:
            encs = d["aCSN"].dropna().unique()
            if len(encs):
                alm = alm[alm["aCSN"].isin(encs)]

        if not alm.empty:
            # Parse alarm timestamp column and take the earliest alarm.
            alm_ts = _to_dt(alm[alarm_time_col])
            alm = alm.assign(_ts=alm_ts).dropna(subset=["_ts"])
            if not alm.empty:
                alm = alm.sort_values("_ts")
                row0 = alm.iloc[0]
                alm_first_time = row0["_ts"]
                alm_first_label = str(row0.get(alarm_label_col, ""))
                alm_first_flags = str(row0.get(alarm_flags_col, ""))

    # -------- Plot: flowsheet time series + first alarm vertical line --------
    try:
        import plotly.graph_objects as go

        # Group flowsheet rows by metric code; each metric becomes a separate series.
        series_by_metric = {
            m: g.sort_values("start_ts")[["start_ts", "value_num"]]
            for m, g in fl.groupby("code", dropna=True)
        }
        metrics = sorted(series_by_metric.keys())
        if not metrics:
            raise ValueError(f"No numeric flowsheet metrics for aMRN={amrn}")

        # Choose which metric is visible by default.
        init_metric = flow_metric if (flow_metric in series_by_metric) else metrics[0]

        fig = go.Figure()

        # Add one trace per metric; only the initial metric is visible.
        for m in metrics:
            xy = series_by_metric[m]
            fig.add_trace(
                go.Scatter(
                    x=xy["start_ts"],
                    y=xy["value_num"],
                    mode="lines+markers",
                    name=m,
                    visible=(m == init_metric),
                    hovertemplate=(
                        "Metric: " + m +
                        "<br>Time: %{x|%Y-%m-%d %H:%M}"
                        "<br>Value: %{y}<extra></extra>"
                    ),
                )
            )

        # Dropdown buttons to toggle which metric is visible.
        buttons = []
        for i, m in enumerate(metrics):
            visible = [False] * len(metrics)
            visible[i] = True
            buttons.append(
                dict(
                    label=m,
                    method="update",
                    args=[
                        {"visible": visible},
                        {"legend_title_text": f"Flowsheet metric: {m}"},
                    ],
                )
            )

        if len(buttons) > 1:
            fig.update_layout(
                updatemenus=[
                    dict(
                        type="dropdown",
                        x=0.5, xanchor="center",
                        y=1.12, yanchor="top",
                        buttons=buttons,
                        showactive=True,
                    )
                ]
            )

        # Draw the first alarm as a vertical reference line with an annotation.
        if alm_first_time is not None:
            # Vertical line spanning the full y-range (using paper coordinates).
            fig.add_shape(
                type="line",
                x0=alm_first_time,
                x1=alm_first_time,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="red", width=2, dash="dot"),
            )
            # Annotation at the top of the line giving alarm details.
            label_txt = "First alarm"
            if alm_first_label:
                label_txt += f"<br>{alm_first_label}"
            if alm_first_flags:
                label_txt += f"<br>{alm_first_flags}"

            fig.add_annotation(
                x=alm_first_time,
                y=1,
                xref="x",
                yref="paper",
                text=label_txt,
                showarrow=True,
                arrowhead=2,
                ax=0,
                ay=-40,
                bordercolor="red",
                borderwidth=1,
                bgcolor="rgba(255,255,255,0.8)",
            )
        else:
            # If no alarm exists for this patient, add a small note above the plot.
            fig.add_annotation(
                text="No alarm events for this patient",
                x=0.5,
                y=1.05,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=12, color="gray"),
            )

        # Compute x-axis limits to include both flowsheet data and alarm (if any).
        x_min = t_min
        x_max = t_max
        if alm_first_time is not None:
            x_min = min(x_min, alm_first_time - pd.Timedelta("6h"))
            x_max = max(x_max, alm_first_time + pd.Timedelta("6h"))

        fig.update_xaxes(range=[x_min, x_max])

        # Overall layout tuning for readability and slide-friendliness.
        fig.update_layout(
            title=f"Patient Flowsheet & First Alarm (aMRN={amrn})",
            xaxis_title="Time",
            yaxis_title="Flowsheet value",
            template="plotly_white",
            height=600,
            margin=dict(l=70, r=40, t=90, b=60),
        )

        # Save as interactive HTML.
        if not out_path.lower().endswith(".html"):
            out_path = os.path.splitext(out_path)[0] + ".html"
        fig.write_html(out_path, include_plotlyjs="cdn")
        return out_path

    except ModuleNotFoundError:
        # Matplotlib fallback: simple static PNG with a single metric.
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        xy = series_by_metric[init_metric]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(xy["start_ts"], xy["value_num"], "-o", label=init_metric)

        if alm_first_time is not None:
            ax.axvline(alm_first_time, color="red", linestyle="--", label="First alarm")

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
        fig.autofmt_xdate()
        ax.set_title(f"Flowsheet ({init_metric}) with first alarm (aMRN={amrn})")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.legend()
        plt.tight_layout()

        if not out_path.lower().endswith(".png"):
            out_path = os.path.splitext(out_path)[0] + ".png"
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

def patient_timeline_first_alarm(
    events: pd.DataFrame,
    alarms: pd.DataFrame,
    amrn: int,
    out_path: str = "timeline_first_alarm.html",
    alarm_time_col: str = "alarm_time",
    alarm_label_col: str = "alarmName",
    alarm_flags_col: str = "abnormalFlags",
    flow_metric: str | None = None,
    zoom_hours: int = 12,
) -> str:
    """
    Plot flowsheet time series for a single patient with the FIRST alarm time as a
    vertical reference line.

    - X-axis: time.
    - Y-axis: flowsheet value.
    - A dropdown lets you switch between different flowsheet metrics (codes).
    - Only the first alarm for this patient is shown as a vertical line, with a
      compact label above the plot.

    Parameters
    ----------
    events : DataFrame
        Long events table containing flowsheet rows (event_type == 'flowsheet').
    alarms : DataFrame
        Alarm-level table (one row per alarm event).
    amrn : int
        Patient identifier (aMRN) to plot.
    out_path : str
        Output HTML (or PNG fallback) path.
    alarm_time_col : str
        Column in `alarms` containing the alarm timestamp.
    alarm_label_col : str
        Column with human-readable alarm name.
    alarm_flags_col : str
        Column with abnormal flag string (e.g., "A,PN,ST").
    flow_metric : str or None
        Optional default flowsheet metric code to show initially.
    zoom_hours : int
        Horizontal padding (in hours) around the alarm when computing x-axis limits.
    """
    # -------- Ensure output directory exists --------
    out_path = str(out_path)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    # -------- Filter to this patient's flowsheet events --------
    ev = normalize_events(events)
    d = ev[ev["aMRN"] == amrn].copy()
    if d.empty:
        raise ValueError(f"No events for aMRN={amrn}")

    fl = d[d["event_type"] == "flowsheet"].copy()
    fl = fl.dropna(subset=["start_ts", "value", "code"])
    if fl.empty:
        raise ValueError(f"No flowsheet events for aMRN={amrn}")

    fl["code"] = fl["code"].astype(str)
    fl["value_num"] = pd.to_numeric(fl["value"], errors="coerce")
    fl = fl.dropna(subset=["value_num"])

    # Base time window from flowsheet points
    t_min = fl["start_ts"].min()
    t_max = fl["start_ts"].max()

    # -------- Find FIRST alarm for this patient --------
    if alarm_time_col not in alarms.columns:
        raise ValueError(f"Column '{alarm_time_col}' not found in alarms DataFrame")

    first_alarm_time = None
    first_alarm_label = ""
    first_alarm_flags = ""

    alm = alarms.copy()
    alm["aMRN"] = pd.to_numeric(alm["aMRN"], errors="coerce")
    alm = alm[alm["aMRN"] == amrn]

    # Optionally align on aCSN if both tables have it
    if "aCSN" in alm.columns and "aCSN" in d.columns:
        encs = d["aCSN"].dropna().unique()
        if len(encs):
            alm = alm[alm["aCSN"].isin(encs)]

    if not alm.empty:
        alm_ts = _to_dt(alm[alarm_time_col])
        alm = alm.assign(_ts=alm_ts).dropna(subset=["_ts"])
        if not alm.empty:
            alm = alm.sort_values("_ts")
            row0 = alm.iloc[0]
            first_alarm_time = row0["_ts"]
            first_alarm_label = str(row0.get(alarm_label_col, ""))
            first_alarm_flags = str(row0.get(alarm_flags_col, ""))

    # -------- Plot with Plotly (fallback to Matplotlib if unavailable) --------
    try:
        import plotly.graph_objects as go

        # Group flowsheet values by metric code
        series_by_metric = {
            m: g.sort_values("start_ts")[["start_ts", "value_num"]]
            for m, g in fl.groupby("code", dropna=True)
        }
        metrics = sorted(series_by_metric.keys())
        if not metrics:
            raise ValueError(f"No numeric flowsheet metrics for aMRN={amrn}")

        # Choose default metric to display
        init_metric = flow_metric if (flow_metric in series_by_metric) else metrics[0]

        fig = go.Figure()

        # Add one trace per metric; only the initial metric is visible
        for m in metrics:
            xy = series_by_metric[m]
            fig.add_trace(
                go.Scatter(
                    x=xy["start_ts"],
                    y=xy["value_num"],
                    mode="lines+markers",
                    name=m,
                    visible=(m == init_metric),
                    hovertemplate=(
                        "Metric: " + m +
                        "<br>Time: %{x|%Y-%m-%d %H:%M}"
                        "<br>Value: %{y}<extra></extra>"
                    ),
                )
            )

        # Dropdown buttons to toggle which metric is visible
        buttons = []
        for i, m in enumerate(metrics):
            visible = [False] * len(metrics)
            visible[i] = True
            buttons.append(
                dict(
                    label=m,
                    method="update",
                    args=[
                        {"visible": visible},
                        {"legend_title_text": f"Flowsheet metric: {m}"},
                    ],
                )
            )

        if len(buttons) > 1:
            fig.update_layout(
                updatemenus=[
                    dict(
                        type="dropdown",
                        # Place the dropdown in the top-right corner above the plot
                        x=1.0,
                        xanchor="right",
                        y=1.18,
                        yanchor="top",
                        buttons=buttons,
                        showactive=True,
                        pad=dict(t=2, r=2, b=2, l=2),
                    )
                ]
            )

        # Add vertical line for the first alarm (if present)
        if first_alarm_time is not None:
            fig.add_shape(
                type="line",
                x0=first_alarm_time,
                x1=first_alarm_time,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="red", width=2, dash="dot"),
            )

        # Compact label centered above the plot
        if first_alarm_time is not None:
            label_txt = "First alarm"
            if first_alarm_label:
                label_txt += f"<br>{first_alarm_label}"
            if first_alarm_flags:
                label_txt += f"<br>{first_alarm_flags}"

            fig.add_annotation(
                x=0.5,
                y=1.12,
                xref="paper",
                yref="paper",
                text=label_txt,
                showarrow=False,
                align="center",
                bordercolor="red",
                borderwidth=1,
                bgcolor="rgba(255,255,255,0.9)",
                font=dict(size=11),
            )
        else:
            fig.add_annotation(
                text="No alarm events for this patient",
                x=0.5,
                y=1.12,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=11, color="gray"),
            )

        # Compute x-axis limits: cover both flowsheet and alarm with padding
        x_min = t_min
        x_max = t_max
        pad = pd.Timedelta(hours=zoom_hours)
        if first_alarm_time is not None:
            x_min = min(x_min, first_alarm_time - pad)
            x_max = max(x_max, first_alarm_time + pad)

        fig.update_xaxes(range=[x_min, x_max])

        fig.update_layout(
            title=f"Patient Flowsheet & First Alarm (aMRN={amrn})",
            xaxis_title="Time",
            yaxis_title="Flowsheet value",
            template="plotly_white",
            height=600,
            # Extra top margin to fit title + dropdown + annotation
            margin=dict(l=70, r=40, t=110, b=60),
        )

        # Save as HTML
        if not out_path.lower().endswith(".html"):
            out_path = os.path.splitext(out_path)[0] + ".html"
        fig.write_html(out_path, include_plotlyjs="cdn")
        return out_path

    except ModuleNotFoundError:
        # Minimal Matplotlib fallback (single metric only)
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        series_by_metric = {
            m: g.sort_values("start_ts")[["start_ts", "value_num"]]
            for m, g in fl.groupby("code", dropna=True)
        }
        metrics = sorted(series_by_metric.keys())
        init_metric = flow_metric if (flow_metric in series_by_metric) else metrics[0]

        xy = series_by_metric[init_metric]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(xy["start_ts"], xy["value_num"], "-o", label=init_metric)

        if first_alarm_time is not None:
            ax.axvline(first_alarm_time, color="red", linestyle="--", label="First alarm")

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
        fig.autofmt_xdate()
        ax.set_title(f"Flowsheet ({init_metric}) with first alarm (aMRN={amrn})")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.legend()
        plt.tight_layout()

        if not out_path.lower().endswith(".png"):
            out_path = os.path.splitext(out_path)[0] + ".png"
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path



def load_events_csv(path: str) -> pd.DataFrame:
    """Read events CSV and parse date columns if needed."""
    df = pd.read_csv(path, low_memory=False)
    for c in ("start_ts","end_ts"):
        if c in df.columns and not np.issubdtype(df[c].dtype, np.datetime64):
            df[c] = _to_dt(df[c])
    return df

def save_population_metrics(kpis: Dict[str,float], out_csv: str) -> None:
    pd.DataFrame([kpis]).to_csv(out_csv, index=False)

def save_episodes(episodes: pd.DataFrame, out_csv: str) -> None:
    episodes.to_csv(out_csv, index=False)

def _cli():
    """CLI:
    python -m timeline_analytics --events_csv data/processed/events_long.csv --outdir reports --patient 18313
    """
    import argparse
    ap = argparse.ArgumentParser(description="Timeline analytics from events long table.")
    ap.add_argument("--events_csv", required=True)
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--patient", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    events = load_events_csv(args.events_csv)
    episodes = add_readmission_flags(build_episode_summary(events), (7,30))
    ep_csv = os.path.join(args.outdir, "episodes_summary.csv"); save_episodes(episodes, ep_csv)
    kpis = population_metrics(episodes)
    pop_csv = os.path.join(args.outdir, "population_metrics.csv"); save_population_metrics(kpis, pop_csv)
    print(f"Saved: {ep_csv}\nSaved: {pop_csv}")
    if args.patient is not None:
        out = os.path.join(args.outdir, f"timeline_patient_{args.patient}.html")
        print("Saved:", patient_timeline(events, args.patient, out))

if __name__ == "__main__":
    _cli()
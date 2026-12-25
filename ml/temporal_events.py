"""
Temporal Interaction Stream
===========================
Turns the raw logger detections into a *continuous-time* stream of social
interactions — the input a dynamic graph model (TGN) needs, and the thing the
Static SRI snapshots throw away.

Why this exists
---------------
The main pipeline collapses 5 years of movement into static graphs
(year × plot × period). That is the right representation for *structural*
questions, but it destroys the temporal process: the order in which a bird
visits nests, how quickly it re-associates, whether ties are bursty or steady.
A dynamic-graph model consumes the raw event *sequence* instead.

Representation
--------------
    - One stream per **plot** (EAST / DEMO / WEST), spanning all years.
      A plot is a physical site with its own trees/colonies; co-presence
      across plots is meaningless, so plots are independent temporal worlds.
    - Each GMM-detected event (a gathering at one nest at one time) becomes a
      clique of timestamped **interactions**: every unordered pair of birds
      co-present in that event is an edge event (u, v, t).
    - `t` is a *global* wall-clock timestamp (seconds since 2020-01-01), so the
      whole 5-year timeline is one monotonic axis — not reset per year.
    - period (day/night) is carried as an edge feature, not a split.

Reuses the validated `detect_events` from the main pipeline, so the events are
exactly the biologically-motivated gatherings the SRI graphs are built from —
we simply keep their timestamps instead of aggregating them away.

Outputs (per plot) under `workspace/temporal/{plot}/`:
    interactions_{plot}.parquet   src, dst, t, t_hours, period, colony,
                                  nest_id, n_detections   (sorted by t)
    nodes_{plot}.csv              node_idx ↔ bird_id map
    meta_{plot}.json              counts, time span, config used

Usage
-----
    cd <repository>
    python ml/temporal_events.py               # all plots
    python ml/temporal_events.py --plot DEMO
"""

import sys
import json
import argparse
from pathlib import Path
from itertools import combinations

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from config import (
    LOGGER_FILE, PLOTS, TEMPORAL_ROOT,
    TGN_MIN_EVENTS, TGN_MAX_EVENT_MEMBERS,
    DAYTIME_START, DAYTIME_END,
)
from pipeline.gmm_events import load_logger, filter_by_plot, detect_events

# Global clock origin — all timestamps are seconds since this date.
EPOCH = pd.Timestamp("2020-01-01")


# ── Logger cache ──────────────────────────────────────────────────────────────

_LOGGER_CACHE: pd.DataFrame | None = None


def get_logger() -> pd.DataFrame:
    global _LOGGER_CACHE
    if _LOGGER_CACHE is None:
        print(f"Loading logger: {LOGGER_FILE}")
        _LOGGER_CACHE = load_logger(LOGGER_FILE)
        print(f"  {len(_LOGGER_CACHE):,} detections loaded")
    return _LOGGER_CACHE


# ── Core ──────────────────────────────────────────────────────────────────────

def _event_global_time(events: pd.DataFrame) -> np.ndarray:
    """
    Map each event's (start_date, start_time) to seconds since EPOCH.
    This is the true wall clock — unlike detect_events' internal `_abs`, which
    factorises days within a slice and would reset the timeline per plot.
    """
    ts = pd.to_datetime(
        events["start_date"].astype(str) + " " + events["start_time"].astype(str),
        errors="coerce",
    )
    secs = (ts - EPOCH).dt.total_seconds()
    return secs.to_numpy()


def build_plot_stream(plot: str, verbose: bool = True) -> dict:
    """
    Build the continuous temporal interaction stream for one plot and persist it.

    Returns a small summary dict (also written to meta_{plot}.json).
    """
    logger = get_logger()
    df = filter_by_plot(logger, plot)
    if verbose:
        print(f"\n[{plot}] {len(df):,} detections across all years")
    if len(df) < 10:
        print(f"[{plot}] too few detections — skipping")
        return {}

    # Detect events over the WHOLE plot history at once (all years, both
    # periods). detect_events groups by (plot, colony, date, nest_id), so
    # mixing years/periods is safe — each nest-day is clustered independently.
    events, membership = detect_events(df)
    if events.empty:
        print(f"[{plot}] no events detected — skipping")
        return {}

    # Global timestamp per event, then attach to membership via the full key.
    events = events.copy()
    events["t"] = _event_global_time(events)
    events = events.dropna(subset=["t"])
    key = ["plot", "colony", "date", "nest_id", "event_id"]
    mem = membership.merge(
        events[key + ["t", "n_detections", "start_time"]], on=key, how="inner"
    )

    # Drop transient birds (appear in fewer than TGN_MIN_EVENTS events).
    ev_per_bird = mem.groupby("bird_id")["t"].size()
    keep = set(ev_per_bird[ev_per_bird >= TGN_MIN_EVENTS].index)
    mem = mem[mem["bird_id"].isin(keep)]
    if verbose:
        print(f"[{plot}] {len(events):,} events | "
              f"{mem['bird_id'].nunique():,} resident birds "
              f"(≥{TGN_MIN_EVENTS} events)")

    # Explode each event's member set into co-presence pairs.
    rows = []
    skipped_big = 0
    grp = mem.groupby(key, sort=False)
    for _, g in grp:
        birds = g["bird_id"].unique().tolist()
        if len(birds) < 2:
            continue
        if len(birds) > TGN_MAX_EVENT_MEMBERS:
            skipped_big += 1
            continue
        t = float(g["t"].iloc[0])
        sod = g["start_time"].iloc[0]
        period = "daytime" if _is_daytime(sod) else "nighttime"
        colony = g["colony"].iloc[0]
        nest_id = g["nest_id"].iloc[0]
        ndet = int(g["n_detections"].iloc[0])
        for u, v in combinations(sorted(birds), 2):
            rows.append((u, v, t, period, colony, nest_id, ndet))

    if not rows:
        print(f"[{plot}] no co-presence pairs — skipping")
        return {}

    inter = pd.DataFrame(
        rows, columns=["u", "v", "t", "period", "colony", "nest_id", "n_detections"]
    ).sort_values("t", kind="mergesort").reset_index(drop=True)

    # Integer node ids (dense, per plot), aligned to sorted bird_id.
    node_ids = sorted(set(inter["u"]) | set(inter["v"]))
    idx = {b: i for i, b in enumerate(node_ids)}
    inter["src"] = inter["u"].map(idx).astype(int)
    inter["dst"] = inter["v"].map(idx).astype(int)
    inter["t_hours"] = (inter["t"] - inter["t"].min()) / 3600.0

    out_dir = TEMPORAL_ROOT / plot
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = ["src", "dst", "t", "t_hours", "period", "colony", "nest_id", "n_detections"]
    _save_table(inter[cols], out_dir / f"interactions_{plot}")

    nodes = pd.DataFrame({"node_idx": range(len(node_ids)), "bird_id": node_ids})
    nodes.to_csv(out_dir / f"nodes_{plot}.csv", index=False)

    span_days = (inter["t"].max() - inter["t"].min()) / 86400.0
    meta = {
        "plot": plot,
        "n_interactions": int(len(inter)),
        "n_nodes": int(len(node_ids)),
        "n_events_used": int(len(grp)),
        "skipped_big_events": int(skipped_big),
        "span_days": round(float(span_days), 1),
        "frac_daytime": round(float((inter["period"] == "daytime").mean()), 3),
        "t_min_iso": str(EPOCH + pd.to_timedelta(inter["t"].min(), unit="s")),
        "t_max_iso": str(EPOCH + pd.to_timedelta(inter["t"].max(), unit="s")),
        "config": {
            "TGN_MIN_EVENTS": TGN_MIN_EVENTS,
            "TGN_MAX_EVENT_MEMBERS": TGN_MAX_EVENT_MEMBERS,
        },
    }
    with open(out_dir / f"meta_{plot}.json", "w") as f:
        json.dump(meta, f, indent=2)

    if verbose:
        print(f"[{plot}] {len(inter):,} interactions | {len(node_ids)} nodes | "
              f"{span_days:.0f} days | {meta['frac_daytime']*100:.0f}% daytime "
              f"| skipped {skipped_big} mega-events")
        print(f"       → {out_dir}")
    return meta


def _is_daytime(start_time: str) -> bool:
    """start_time is 'HH:MM:SS'. Daytime = [06:30, 18:00)."""
    try:
        h, m, s = (int(x) for x in str(start_time).split(":"))
        sod = h * 3600 + m * 60 + s
    except Exception:
        return True
    return DAYTIME_START <= sod < DAYTIME_END


def _save_table(df: pd.DataFrame, path_noext: Path) -> None:
    """Prefer parquet; fall back to csv if no engine is installed."""
    try:
        df.to_parquet(path_noext.with_suffix(".parquet"), index=False)
    except Exception:
        df.to_csv(path_noext.with_suffix(".csv"), index=False)


def load_stream(plot: str) -> pd.DataFrame:
    """Read back a persisted interaction stream (parquet or csv)."""
    base = TEMPORAL_ROOT / plot / f"interactions_{plot}"
    pq, csv = base.with_suffix(".parquet"), base.with_suffix(".csv")
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"No interaction stream for plot {plot}; run temporal_events.py first")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Build continuous temporal interaction streams")
    ap.add_argument("--plot", type=str, default=None, help="single plot (default: all)")
    args = ap.parse_args()

    plots = [args.plot] if args.plot else PLOTS
    summaries = []
    for p in plots:
        m = build_plot_stream(p)
        if m:
            summaries.append(m)

    if summaries:
        print("\n" + "=" * 60)
        print(f"{'plot':6s} {'interactions':>14s} {'nodes':>7s} {'days':>6s} {'day%':>6s}")
        for m in summaries:
            print(f"{m['plot']:6s} {m['n_interactions']:>14,d} {m['n_nodes']:>7d} "
                  f"{m['span_days']:>6.0f} {m['frac_daytime']*100:>5.0f}%")


if __name__ == "__main__":
    main()

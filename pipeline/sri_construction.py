"""
Simple Ratio Index (SRI) Construction
======================================
Computes pairwise social association strengths from GMM event data.

Sampling interval = 1 day within (plot, colony):
    X_AB  += 1  birds A & B share ≥1 event that day
    YAB   += 1  both present but never co-occurring
    YA    += 1  only A present
    YB    += 1  only B present

    SRI(A,B) = X / (X + YA + YB + YAB)

Reference: Whitehead (2008) Analyzing Animal Societies, Ch. 3
"""

from collections import Counter, defaultdict
from itertools import combinations
from typing import Optional

import pandas as pd

from config import (
    SRI_MIN_EVENTS_PER_BIRD, SRI_MIN_DAYS_PER_BIRD,
    SRI_MIN_SHARED_DAYS, SRI_MIN_VALUE,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _daily_presence(logger_df: pd.DataFrame,
                    plot: Optional[str] = None,
                    colony: Optional[str] = None) -> dict:
    """
    Build a dict: (plot, colony, date) → set of bird_ids present that day.
    Uses the raw logger (all detections) as the sampling frame.
    """
    lg = logger_df.copy()
    if plot is not None:
        lg = lg[lg["plot"] == plot]
    if colony is not None:
        lg = lg[lg["colony"] == colony]

    presence = (
        lg.groupby(["plot", "colony", "date"])["bird_id"]
        .apply(lambda s: set(s.astype(str)))
        .to_dict()
    )
    return presence


def _drop_transients(membership: pd.DataFrame) -> pd.DataFrame:
    """Remove birds that appear in too few events or days to be residents."""
    event_counts = membership.groupby("bird_id")["event_id"].nunique()
    day_counts   = membership.groupby("bird_id")["date"].nunique()
    keep = (
        set(event_counts[event_counts >= SRI_MIN_EVENTS_PER_BIRD].index)
        & set(day_counts[day_counts   >= SRI_MIN_DAYS_PER_BIRD].index)
    )
    return membership[membership["bird_id"].isin(keep)].copy()


# ── Core SRI logic ────────────────────────────────────────────────────────────

def compute_sri(
    events: pd.DataFrame,
    membership: pd.DataFrame,
    logger_df: pd.DataFrame,
    plot: Optional[str] = None,
    colony: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute SRI edge list for one (plot [, colony]) context.

    Args:
        events:     GMM event table
        membership: bird_id × event_id table (from detect_events)
        logger_df:  raw logger DataFrame (defines daily presence frame)
        plot:       if given, restrict to this plot
        colony:     if given, restrict to this colony

    Returns:
        DataFrame with columns:
            bird_a, bird_b, X, YA, YB, YAB, SRI
    """
    # Optionally focus
    ev  = events.copy()
    mem = membership.copy()
    if plot is not None:
        ev  = ev[ev["plot"]  == plot]
        mem = mem[mem["plot"] == plot]
    if colony is not None:
        ev  = ev[ev["colony"]  == colony]
        mem = mem[mem["colony"] == colony]

    # Align membership to valid events
    key = ["plot", "colony", "date", "nest_id", "event_id"]
    mem = mem.merge(ev[key].drop_duplicates(), on=key, how="inner")
    # The GMM starts its event counter over at each nest on each day.
    mem["bird_id"] = mem["bird_id"].astype(str)
    mem["event_id"] = mem.groupby(key, sort=False).ngroup()

    # Drop transient birds
    mem = _drop_transients(mem)

    # Daily presence from raw logger
    presence_by_day = _daily_presence(logger_df, plot=plot, colony=colony)

    days = defaultdict(set)
    eligible = set(mem["bird_id"])
    together = Counter()
    for day, present in presence_by_day.items():
        present = present & eligible
        for bird in present:
            days[bird].add(day)
        together.update(combinations(sorted(present), 2))

    shared = defaultdict(set)
    for (plot_id, site, date, _), group in mem.groupby(["plot", "colony", "date", "event_id"]):
        for pair in combinations(sorted(set(group.bird_id)), 2):
            shared[pair].add((plot_id, site, date))

    rows = []
    for pair, both in sorted(together.items()):
        A, B = pair
        x = len(shared[pair])
        ya = len(days[A]) - both
        yb = len(days[B]) - both
        yab = both - x
        denom = x + ya + yb + yab
        rows.append({
            "bird_a": A, "bird_b": B,
            "X": x, "YA": ya, "YB": yb, "YAB": yab,
            "SRI": x / denom if denom > 0 else 0.0,
        })

    if not rows:
        return pd.DataFrame(columns=["bird_a", "bird_b", "X", "YA", "YB", "YAB", "SRI"])

    df = pd.DataFrame(rows).sort_values(["SRI", "X"], ascending=[False, False])
    df = df[(df["SRI"] >= SRI_MIN_VALUE) &
            ((df["X"] + df["YAB"]) >= SRI_MIN_SHARED_DAYS)]
    return df.reset_index(drop=True)


def sri_to_edge_list(sri_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert SRI table to the standard edge-list format expected by
    graph_construction (columns: id1, id2, association).
    """
    return (
        sri_df.loc[sri_df["SRI"] > 0, ["bird_a", "bird_b", "SRI"]]
        .rename(columns={"bird_a": "id1", "bird_b": "id2", "SRI": "association"})
        .reset_index(drop=True)
    )

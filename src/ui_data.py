"""
Shared UI data helpers for the Streamlit monitor dashboard.

Keeps sheet fetch/metrics logic out of page renderers so Home and Samples
share one source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd

from . import config, ingest
from .ingest import ELEMENT_COLUMNS


ID_DISPLAY_COLS = [
    "Sample ID",
    "ATI Tank ID number",
    "ATI Analysis ID Number",
    "Run Quality",
    "Water Types Submitted",
    "Salinity",
]


@dataclass
class DashboardMetrics:
    total_rows: int = 0
    with_run_quality: int = 0
    cultured: int = 0
    incoming: int = 0
    unmatched_labels: int = 0  # rows missing Run Quality
    local_master_rows: int = 0
    credentials_ok: bool = False
    sheet_error: Optional[str] = None
    refreshed_at: Optional[str] = None


def local_master_row_count() -> int:
    try:
        return len(ingest.read_master())
    except Exception:
        return 0


def compute_metrics(df: Optional[pd.DataFrame], sheet_error: Optional[str] = None) -> DashboardMetrics:
    m = DashboardMetrics(
        credentials_ok=config.credentials_exist(),
        local_master_rows=local_master_row_count(),
        sheet_error=sheet_error,
        refreshed_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    if df is None or df.empty:
        return m

    m.total_rows = len(df)
    if "Run Quality" in df.columns:
        rq = pd.to_numeric(df["Run Quality"], errors="coerce")
        m.with_run_quality = int(rq.notna().sum())
        m.unmatched_labels = int(rq.isna().sum())
    else:
        m.unmatched_labels = m.total_rows

    if "Water Types Submitted" in df.columns:
        wt = df["Water Types Submitted"].astype(str).str.strip().value_counts()
        m.cultured = int(wt.get("Cultured", 0))
        m.incoming = int(wt.get("Incoming", 0))
    return m


def build_alerts(metrics: DashboardMetrics) -> list[str]:
    alerts: list[str] = []
    if not metrics.credentials_ok:
        alerts.append(
            "Google credentials are missing. Add them in Settings before syncing or analyzing."
        )
    if metrics.sheet_error:
        alerts.append(f"Could not load the shared sheet: {metrics.sheet_error}")
    if metrics.credentials_ok and metrics.total_rows == 0 and not metrics.sheet_error:
        alerts.append(
            "No rows in Hatchery_Robbot_analyzed yet. Use Upload ATI to add files, then sync."
        )
    if metrics.unmatched_labels > 0 and metrics.total_rows > 0:
        alerts.append(
            f"{metrics.unmatched_labels} row(s) have no Run Quality — excluded from "
            "model training (chemistry still visible on Samples)."
        )
    if 0 < metrics.with_run_quality < 10:
        alerts.append(
            f"Only {metrics.with_run_quality} labeled rows — Insights needs at least 10 "
            "with at least 2 different Run Quality scores."
        )
    return alerts


def unmatched_label_rows(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Rows in Hatchery_Robbot_analyzed that still need Run Quality labeling.

    Returns a compact ID-focused frame for the Home attention list.
    """
    if df is None or df.empty or "Run Quality" not in df.columns:
        return pd.DataFrame()

    work = df.copy()
    rq = pd.to_numeric(work["Run Quality"], errors="coerce")
    missing = work.loc[rq.isna()].copy()
    if missing.empty:
        return pd.DataFrame()

    cols = [
        c for c in (
            "Sample ID",
            "ATI Analysis ID Number",
            "ATI Tank ID number",
            "Water Types Submitted",
            "Run Quality",
            "Salinity",
        ) if c in missing.columns
    ]
    return missing[cols].reset_index(drop=True)


def display_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    """Stringify for Streamlit Arrow compatibility."""
    if df is None or df.empty:
        return pd.DataFrame()
    return df.astype(str).replace({"nan": "", "None": "", "<NA>": ""})


def filter_analyzed_df(
    df: pd.DataFrame,
    search: str = "",
    water_type: str = "All",
    run_quality: str = "All",
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if water_type and water_type != "All" and "Water Types Submitted" in out.columns:
        out = out[
            out["Water Types Submitted"].astype(str).str.strip() == water_type
        ]
    if run_quality and run_quality != "All" and "Run Quality" in out.columns:
        rq = pd.to_numeric(out["Run Quality"], errors="coerce")
        if run_quality == "Missing":
            out = out.loc[rq.isna()]
        else:
            try:
                target = int(float(run_quality))
                out = out.loc[rq == target]
            except (TypeError, ValueError):
                pass

    q = (search or "").strip().lower()
    if q:
        cols = [
            c for c in (
                "Sample ID",
                "ATI Tank ID number",
                "ATI Analysis ID Number",
            ) if c in out.columns
        ]
        if cols:
            mask = False
            for c in cols:
                mask = mask | out[c].astype(str).str.lower().str.contains(q, na=False)
            out = out.loc[mask]
    return out.reset_index(drop=True)


def preview_columns(df: pd.DataFrame) -> list[str]:
    preferred = [c for c in ID_DISPLAY_COLS if c in df.columns]
    extras = [c for c in df.columns if c not in preferred][:8]
    return preferred + extras

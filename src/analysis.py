"""
Analysis API for the Streamlit app.

Wraps src.crash_engine to provide a non-interactive, parameter-driven entry
point. The Streamlit UI calls run_crash_analysis(...) and gets back paths
to the generated HTML report(s).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd

from . import config
from . import crash_engine


WaterChoice = Literal["cultured", "incoming", "both", "combined"]


@dataclass
class AnalysisResult:
    """What the UI gets back from a single analysis run."""
    report_paths: list[str] = field(default_factory=list)
    summaries: list[dict] = field(default_factory=list)
    n_rows_used: int = 0
    n_with_run_quality: int = 0
    label: str = ""

    def primary_report(self) -> Optional[str]:
        return self.report_paths[0] if self.report_paths else None

    def primary_summary(self) -> Optional[dict]:
        return self.summaries[0] if self.summaries else None


def fetch_analyzed_dataframe() -> Optional[pd.DataFrame]:
    """Pull the joined Hatchery_Robbot_analyzed tab as a DataFrame."""
    return crash_engine.fetch_analyzed_data()


def run_crash_analysis(
    choice: WaterChoice = "combined",
    df: Optional[pd.DataFrame] = None,
    output_dir: Optional[str] = None,
    focus_sample: Optional[str] = None,
) -> AnalysisResult:
    """
    Run the ML pipeline end-to-end.

    Args:
        choice: which water-type slice to analyze.
            - "cultured":  cultured water only
            - "incoming":  incoming water only
            - "both":      run two independent models, one per water type
            - "combined":  one model on all data, findings split by water type
        df: optional pre-fetched DataFrame. If None, fetches from Google Sheets.
        output_dir: where HTML reports + PNGs are written. Defaults to ./reports/.
        focus_sample: optional Sample / Analysis / Tank ID to compare against
            the report population in the HTML output.

    Returns:
        AnalysisResult with paths + on-page summary dicts for the UI.
    """
    output_dir = output_dir or config.REPORTS_DIR
    os.makedirs(output_dir, exist_ok=True)

    # Engine reads from a module-level global PLOT_DIR. We override it for the
    # duration of this call so reports go to the chosen output_dir, then restore.
    original_plot_dir = crash_engine.PLOT_DIR
    crash_engine.PLOT_DIR = output_dir

    try:
        if df is None:
            df = crash_engine.fetch_analyzed_data()
            if df is None:
                raise RuntimeError(
                    "No data returned from Google Sheets. Check your credentials "
                    "and that the Hatchery_Robbot_analyzed tab has rows."
                )

        result = AnalysisResult(n_rows_used=len(df))
        if "Run Quality" in df.columns:
            rq = pd.to_numeric(df["Run Quality"], errors="coerce")
            result.n_with_run_quality = int(rq.notna().sum())
        focus = (focus_sample or "").strip() or None

        def _consume(outcome):
            if not outcome:
                return
            path = outcome.get("report_path") if isinstance(outcome, dict) else outcome
            summary = outcome.get("summary") if isinstance(outcome, dict) else None
            if path:
                result.report_paths.append(path)
            if summary:
                result.summaries.append(summary)

        if choice == "cultured":
            _consume(crash_engine.run_pipeline(
                df, water_type_filter="Cultured",
                suffix="_cultured", label="Cultured Water",
                focus_sample=focus,
            ))
            result.label = "Cultured Water"

        elif choice == "incoming":
            _consume(crash_engine.run_pipeline(
                df, water_type_filter="Incoming",
                suffix="_incoming", label="Incoming Water",
                focus_sample=focus,
            ))
            result.label = "Incoming Water"

        elif choice == "both":
            for filt, suffix, label in [
                ("Cultured", "_cultured", "Cultured Water"),
                ("Incoming", "_incoming", "Incoming Water"),
            ]:
                _consume(crash_engine.run_pipeline(
                    df, water_type_filter=filt, suffix=suffix, label=label,
                    focus_sample=focus,
                ))
            result.label = "Both (separate models)"

        else:  # "combined"
            _consume(crash_engine.run_pipeline(
                df, water_type_filter=None, suffix="_combined",
                label="Combined Analysis", combined_mode=True,
                focus_sample=focus,
            ))
            result.label = "Combined Analysis"

        return result

    finally:
        crash_engine.PLOT_DIR = original_plot_dir


def water_type_counts(df: pd.DataFrame) -> dict[str, int]:
    """Quick summary for the UI: how many rows per water type."""
    if df is None or "Water Types Submitted" not in df.columns:
        return {"Cultured": 0, "Incoming": 0, "Total": 0 if df is None else len(df)}
    counts = (
        df["Water Types Submitted"].astype(str).str.strip().value_counts().to_dict()
    )
    return {
        "Cultured": int(counts.get("Cultured", 0)),
        "Incoming": int(counts.get("Incoming", 0)),
        "Total": int(len(df)),
    }


def focus_sample_options(
    df: pd.DataFrame,
    choice: WaterChoice = "combined",
) -> list[dict]:
    """
    Build selectable focus-sample options from labelled rows.

    Returns list of dicts: {value, label} where value is Analysis ID (preferred)
    or Sample ID. Filtered to the water-type slice implied by `choice` when
    relevant (cultured/incoming). For "both"/"combined", all labelled rows.
    """
    if df is None or df.empty:
        return []

    work = df.copy()
    if "Run Quality" in work.columns:
        rq = pd.to_numeric(work["Run Quality"].astype(str).str.strip(), errors="coerce")
        work = work.loc[rq.notna()].copy()
        work["_rq"] = rq.loc[work.index].astype(int)
    else:
        return []

    if choice == "cultured" and "Water Types Submitted" in work.columns:
        work = work[
            work["Water Types Submitted"].astype(str).str.strip() == "Cultured"
        ]
    elif choice == "incoming" and "Water Types Submitted" in work.columns:
        work = work[
            work["Water Types Submitted"].astype(str).str.strip() == "Incoming"
        ]

    options: list[dict] = []
    seen = set()
    for _, row in work.iterrows():
        aid = str(row.get("ATI Analysis ID Number", "") or "").strip()
        sid = str(row.get("Sample ID", "") or "").strip()
        tank = str(row.get("ATI Tank ID number", "") or "").strip()
        wtype = str(row.get("Water Types Submitted", "") or "").strip()
        value = aid or sid or tank
        if not value or value in seen:
            continue
        seen.add(value)
        bits = [f"Analysis {aid}" if aid else None,
                f"Sample {sid}" if sid else None,
                f"RQ {int(row['_rq'])}",
                wtype or None]
        label = " · ".join(b for b in bits if b)
        options.append({"value": value, "label": label})

    options.sort(key=lambda o: o["label"])
    return options


def compare_sample_to_population(
    df: pd.DataFrame,
    focus_sample: str,
    water_type_filter: Optional[str] = None,
) -> Optional[dict]:
    """
    Describe where one sample sits versus a population slice.

    Public wrapper for the Samples inspector (no ML run required). Returns the
    same comparison shape used in crash HTML reports, or None if not found.
    """
    if df is None or df.empty or not focus_sample:
        return None

    work = df.copy()
    if water_type_filter and "Water Types Submitted" in work.columns:
        work = work[
            work["Water Types Submitted"].astype(str).str.strip() == water_type_filter
        ].copy()
    if work.empty:
        return None

    key = str(focus_sample).strip()
    row_idx = None
    for col in ("ATI Analysis ID Number", "Sample ID", "ATI Tank ID number"):
        if col not in work.columns:
            continue
        mask = work[col].astype(str).str.strip() == key
        idxs = np.flatnonzero(mask.to_numpy())
        if len(idxs) == 1:
            row_idx = int(idxs[0])
            break
        if len(idxs) > 1 and col == "ATI Analysis ID Number":
            return None
    if row_idx is None:
        return None

    sample = work.iloc[row_idx]
    # Numeric chemistry columns present in this frame
    chem_cols = [
        c for c in crash_engine.ELEMENT_FEATURES
        if c in work.columns
    ]
    # Prefer variable chemicals; always keep Salinity when present
    scored = []
    for c in chem_cols:
        series = pd.to_numeric(
            work[c].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        if series.notna().sum() < 3:
            continue
        scored.append((float(series.std(skipna=True) or 0.0), c))
    scored.sort(reverse=True)
    chem_names = [c for _, c in scored[:10]]
    if "Salinity" in work.columns and "Salinity" not in chem_names:
        chem_names.insert(0, "Salinity")

    rq_series = pd.to_numeric(work.get("Run Quality"), errors="coerce")
    sample_rq = pd.to_numeric(pd.Series([sample.get("Run Quality")]), errors="coerce").iloc[0]
    n_same_rq = int((rq_series == sample_rq).sum()) if pd.notna(sample_rq) else 0

    rows = []
    for chem in chem_names:
        pop = pd.to_numeric(
            work[chem].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        val = pd.to_numeric(
            pd.Series([str(sample.get(chem, "")).replace(",", ".")]),
            errors="coerce",
        ).iloc[0]
        if pd.isna(val):
            continue
        valid = pop.dropna()
        if len(valid) == 0:
            continue
        pct = float((valid <= float(val)).mean() * 100.0)
        rows.append({
            "name": chem,
            "value": float(val),
            "median": float(valid.median()),
            "p25": float(valid.quantile(0.25)),
            "p75": float(valid.quantile(0.75)),
            "min": float(valid.min()),
            "max": float(valid.max()),
            "percentile": pct,
            "band": crash_engine._position_band(pct),
        })

    return {
        "sample_id": str(sample.get("Sample ID", "") or ""),
        "tank_id": str(sample.get("ATI Tank ID number", "") or ""),
        "analysis_id": str(sample.get("ATI Analysis ID Number", "") or ""),
        "water_type": str(sample.get("Water Types Submitted", "") or ""),
        "run_quality": int(sample_rq) if pd.notna(sample_rq) else None,
        "n_population": int(len(work)),
        "n_same_rq": n_same_rq,
        "chemicals": rows,
    }

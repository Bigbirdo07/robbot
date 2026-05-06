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

import pandas as pd

from . import config
from . import crash_engine


WaterChoice = Literal["cultured", "incoming", "both", "combined"]


@dataclass
class AnalysisResult:
    """What the UI gets back from a single analysis run."""
    report_paths: list[str] = field(default_factory=list)
    n_rows_used: int = 0
    n_with_run_quality: int = 0
    label: str = ""

    def primary_report(self) -> Optional[str]:
        return self.report_paths[0] if self.report_paths else None


def fetch_analyzed_dataframe() -> Optional[pd.DataFrame]:
    """Pull the joined Hatchery_Robbot_analyzed tab as a DataFrame."""
    return crash_engine.fetch_analyzed_data()


def run_crash_analysis(
    choice: WaterChoice = "combined",
    df: Optional[pd.DataFrame] = None,
    output_dir: Optional[str] = None,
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

    Returns:
        AnalysisResult with paths to the generated HTML report(s).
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

        if choice == "cultured":
            path = crash_engine.run_pipeline(
                df, water_type_filter="Cultured",
                suffix="_cultured", label="Cultured Water",
            )
            if path:
                result.report_paths.append(path)
            result.label = "Cultured Water"

        elif choice == "incoming":
            path = crash_engine.run_pipeline(
                df, water_type_filter="Incoming",
                suffix="_incoming", label="Incoming Water",
            )
            if path:
                result.report_paths.append(path)
            result.label = "Incoming Water"

        elif choice == "both":
            for filt, suffix, label in [
                ("Cultured", "_cultured", "Cultured Water"),
                ("Incoming", "_incoming", "Incoming Water"),
            ]:
                path = crash_engine.run_pipeline(
                    df, water_type_filter=filt, suffix=suffix, label=label,
                )
                if path:
                    result.report_paths.append(path)
            result.label = "Both (separate models)"

        else:  # "combined"
            path = crash_engine.run_pipeline(
                df, water_type_filter=None, suffix="_combined",
                label="Combined Analysis", combined_mode=True,
            )
            if path:
                result.report_paths.append(path)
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

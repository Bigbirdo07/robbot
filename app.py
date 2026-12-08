"""
Robbot — web UI.

Run with:    ./run.sh    (or `streamlit run app.py`)
"""

from __future__ import annotations

import io
import os
import tempfile
from datetime import datetime

import pandas as pd
import streamlit as st

from src import analysis, config, ingest


# -----------------------------------------------------------------------------
# Page setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Robbot — Hatchery Analytics",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

config.ensure_dirs()


# -----------------------------------------------------------------------------
# Sidebar — global status
# -----------------------------------------------------------------------------
def render_sidebar():
    st.sidebar.title("💧 Robbot")
    st.sidebar.caption("ATI water analysis · crash prediction")

    st.sidebar.divider()
    st.sidebar.subheader("Status")

    if config.credentials_exist():
        email = ingest.get_service_account_email() or "unknown"
        st.sidebar.success("Google credentials loaded")
        st.sidebar.caption(f"Service account:\n`{email}`")
    else:
        st.sidebar.error("No Google credentials")
        st.sidebar.caption(
            f"Drop your service-account JSON at:\n`{config.DEFAULT_CREDENTIALS_PATH}`"
        )

    st.sidebar.divider()
    st.sidebar.caption("Shared Google Sheet")
    st.sidebar.caption(f"ID:\n`{config.SHARED_SPREADSHEET_ID}`")
    st.sidebar.caption(f"URL:\n`{config.SHARED_SPREADSHEET_URL}`")
    st.sidebar.markdown(f"[Open in Google Sheets ↗]({config.SHARED_SPREADSHEET_URL})")


# -----------------------------------------------------------------------------
# Upload tab
# -----------------------------------------------------------------------------
def tab_upload():
    st.header("Upload ATI water analysis")
    st.caption(
        "Drag in one or more `analysis-*.csv` or `analysis-*.xlsx` files from ATI. "
        "Each file is parsed, appended to your local `master.csv`, and synced to the "
        "shared Google Sheet."
    )

    if not config.credentials_exist():
        st.warning(
            "Google credentials are missing. Go to **Settings** to add them, "
            "or drop your `credentials.json` into `./credentials/`."
        )

    uploads = st.file_uploader(
        "ATI analysis files",
        type=["csv", "xlsx"],
        accept_multiple_files=True,
        help="CSV or Excel (.xlsx) exports from ATI (usually named analysis-*).",
    )

    if not uploads:
        st.info("No files queued. Drag CSV or Excel (.xlsx) files above to begin.")
        return

    sync_to_sheet = st.checkbox(
        "Also sync to the shared Google Sheet after uploads finish",
        value=config.credentials_exist(),
        disabled=not config.credentials_exist(),
        help=(
            "Files are saved locally first, then pushed to Google Sheets in one batch. "
            "This avoids rate-limit failures when uploading many files."
        ),
    )

    if not st.button("Process uploads", type="primary"):
        return

    progress = st.progress(0.0)
    status = st.empty()
    log_lines = []
    parsed_ok = 0

    # 1) Parse + append locally for every file (fast, no Google API).
    for i, upload in enumerate(uploads, start=1):
        try:
            data = ingest.parse_ati_file_bytes(upload.getvalue(), upload.name)
        except Exception as e:
            log_lines.append(f"❌ **{upload.name}** — parse failed: `{e}`")
            progress.progress(i / len(uploads))
            status.markdown("\n\n".join(log_lines[-8:]))
            continue

        tank = data.get("ATI Tank ID number") or "—"
        analysis_id = data.get("ATI Analysis ID Number") or "—"
        salinity = data.get("Salinity") or "—"

        added, msg = ingest.append_to_master(data)
        prefix = "✅" if added else "↩️"
        log_lines.append(
            f"{prefix} **{upload.name}** — Tank `{tank}`, Analysis `{analysis_id}`, "
            f"Salinity `{salinity}`. {msg}"
        )
        parsed_ok += 1
        progress.progress(i / len(uploads))
        status.markdown("\n\n".join(log_lines[-8:]))

    # 2) One batched Google Sheets sync at the end (avoids per-file API storms).
    if sync_to_sheet and config.credentials_exist() and parsed_ok:
        status.markdown("Syncing local `master.csv` to Google Sheets in one batch…")
        try:
            result = ingest.sync_master_to_sheet()
            log_lines.append(
                f"📤 **Sheet sync:** {result.summary()} "
                f"(spreadsheet: **{result.spreadsheet_title}**)"
            )
        except ingest.CredentialsMissing as e:
            log_lines.append(f"⚠️ Sheet sync skipped: {e}")
        except Exception as e:
            log_lines.append(
                f"❌ Sheet sync failed: `{e}`. "
                "Your files are still in local `master.csv` — use "
                "**Master sheet → Sync local master.csv → Sheet** to retry."
            )

    progress.empty()
    status.empty()
    st.success(f"Processed {len(uploads)} file(s).")
    with st.expander("Full log", expanded=True):
        st.markdown("\n\n".join(log_lines))


# -----------------------------------------------------------------------------
# Master tab
# -----------------------------------------------------------------------------
def tab_master():
    st.header("Master sheet")
    st.caption(
        "Live view of `Hatchery_Robbot_analyzed` — the joined data the ML model trains on."
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Refresh from Google Sheets", type="primary",
                     disabled=not config.credentials_exist()):
            st.session_state.pop("master_df", None)
        if st.button("Sync local master.csv → Sheet",
                     disabled=not config.credentials_exist()):
            with st.spinner("Pushing master.csv to Google Sheets…"):
                try:
                    res = ingest.sync_master_to_sheet()
                    st.success(res.summary())
                    st.session_state.pop("master_df", None)
                except Exception as e:
                    st.error(f"Sync failed: {e}")

    if not config.credentials_exist():
        st.warning("Add Google credentials in **Settings** to load the live sheet.")
        return

    if "master_df" not in st.session_state:
        with st.spinner("Loading from Google Sheets…"):
            try:
                rows = ingest.fetch_analyzed_rows()
                st.session_state["master_df"] = pd.DataFrame(rows) if rows else pd.DataFrame()
            except Exception as e:
                st.error(f"Could not fetch sheet: {e}")
                return

    df: pd.DataFrame = st.session_state["master_df"]
    if df.empty:
        st.info("No rows in `Hatchery_Robbot_analyzed` yet.")
        return

    # Quick stats
    cols = st.columns(4)
    cols[0].metric("Total rows", len(df))
    if "Run Quality" in df.columns:
        labelled = pd.to_numeric(df["Run Quality"], errors="coerce").dropna()
        cols[1].metric("With Run Quality", len(labelled))
    if "Water Types Submitted" in df.columns:
        wt = df["Water Types Submitted"].astype(str).str.strip().value_counts()
        cols[2].metric("Cultured", int(wt.get("Cultured", 0)))
        cols[3].metric("Incoming", int(wt.get("Incoming", 0)))

    st.divider()
    # Force string columns so mixed blank/number cells don't break Streamlit's Arrow renderer.
    display_df = df.astype(str).replace({"nan": "", "None": ""})
    st.dataframe(display_df, use_container_width=True, height=560)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download as CSV", data=csv_bytes,
        file_name=f"hatchery_analyzed_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )


# -----------------------------------------------------------------------------
# Analysis tab
# -----------------------------------------------------------------------------
def tab_analysis():
    st.header("Crash analysis")
    st.caption(
        "Train ML models on the labelled rows (those with **Run Quality** filled in) "
        "to identify which chemicals drive each Run Quality score."
    )

    if not config.credentials_exist():
        st.warning("Add Google credentials in **Settings** to run analysis.")
        return

    if "analysis_df" not in st.session_state:
        with st.spinner("Loading data from Google Sheets…"):
            try:
                st.session_state["analysis_df"] = analysis.fetch_analyzed_dataframe()
            except Exception as e:
                st.error(f"Could not fetch sheet: {e}")
                return

    df = st.session_state["analysis_df"]
    if df is None or df.empty:
        st.info("No data available. Upload some ATI CSVs first.")
        return

    counts = analysis.water_type_counts(df)
    cols = st.columns(3)
    cols[0].metric("Cultured rows", counts["Cultured"])
    cols[1].metric("Incoming rows", counts["Incoming"])
    cols[2].metric("Total rows", counts["Total"])

    st.divider()

    choice_label = st.radio(
        "Which analysis do you want to run?",
        options=[
            "Combined model (one model trained on all data, findings split by water type)",
            "Cultured water only",
            "Incoming water only",
            "Both separately (independent model per water type)",
        ],
        index=0,
    )
    label_to_key = {
        "Combined model (one model trained on all data, findings split by water type)": "combined",
        "Cultured water only": "cultured",
        "Incoming water only": "incoming",
        "Both separately (independent model per water type)": "both",
    }
    choice_key = label_to_key[choice_label]

    focus_options = analysis.focus_sample_options(df, choice=choice_key)
    focus_sample = None
    if focus_options:
        focus_labels = ["None — population report only"] + [o["label"] for o in focus_options]
        focus_values = [None] + [o["value"] for o in focus_options]
        picked = st.selectbox(
            "Focus sample (optional)",
            options=list(range(len(focus_labels))),
            format_func=lambda i: focus_labels[i],
            help=(
                "Pick one labelled sample to show where it sits versus this report's "
                "population (percentiles on top chemicals). Leave as None for the "
                "standard cohort-only report."
            ),
        )
        focus_sample = focus_values[picked]
    else:
        st.caption("No labelled samples available yet for a focus comparison.")

    if not st.button("Run analysis", type="primary"):
        return

    with st.spinner("Training models, computing SHAP values, and generating reports…"):
        try:
            result = analysis.run_crash_analysis(
                choice=choice_key, df=df, focus_sample=focus_sample,
            )
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            return

    if not result.report_paths:
        st.warning(
            "No report was generated. Common cause: not enough labelled rows. "
            "You need at least 10 rows with Run Quality filled in, and at least "
            "2 different Run Quality scores."
        )
        return

    st.success(f"Generated {len(result.report_paths)} report(s).")

    for path in result.report_paths:
        name = os.path.basename(path)
        st.subheader(name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                html = f.read()
            st.components.v1.html(html, height=900, scrolling=True)
            st.download_button(
                f"Download {name}",
                data=html.encode("utf-8"),
                file_name=name,
                mime="text/html",
                key=f"dl_{name}",
            )
        except Exception as e:
            st.error(f"Could not load report: {e}")


# -----------------------------------------------------------------------------
# Settings tab
# -----------------------------------------------------------------------------
def tab_settings():
    st.header("Settings")

    st.subheader("Google credentials")
    st.caption(
        "Robbot uses a shared Google service account (the same one for the whole team). "
        "Drop the JSON key file here and it'll be saved into `./credentials/credentials.json`."
    )

    if config.credentials_exist():
        email = ingest.get_service_account_email() or "unknown"
        st.success(f"Currently using: `{email}`")
    else:
        st.warning("No credentials installed.")

    upload = st.file_uploader("Service-account JSON", type=["json"])
    if upload is not None:
        target = config.DEFAULT_CREDENTIALS_PATH
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as f:
            f.write(upload.getvalue())
        st.success(f"Saved credentials to `{target}`. Reload the page to refresh status.")

    st.divider()
    st.subheader("Shared Google Sheet")
    st.caption("All colleagues read and write the same sheet — defined in `src/config.py`.")
    st.markdown("**Sheet ID**")
    st.code(config.SHARED_SPREADSHEET_ID, language="text")
    st.markdown("**Sheet URL**")
    st.code(config.SHARED_SPREADSHEET_URL, language="text")
    st.markdown(f"[Open the shared sheet ↗]({config.SHARED_SPREADSHEET_URL})")

    st.divider()
    st.subheader("Local files")
    st.caption("Where Robbot stores data on this computer.")
    st.code(
        f"Repo root:        {config.REPO_ROOT}\n"
        f"Credentials:      {config.DEFAULT_CREDENTIALS_PATH}\n"
        f"Master CSV:       {config.DEFAULT_MASTER_PATH}\n"
        f"Reports:          {config.REPORTS_DIR}\n",
        language="text",
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    render_sidebar()

    st.title("💧 Robbot")
    st.caption(
        "Hatchery water-chemistry pipeline — upload ATI CSVs, sync to Google Sheets, "
        "and train ML models that pinpoint which chemicals drive tank crashes."
    )

    upload_tab, master_tab, analysis_tab, settings_tab = st.tabs(
        ["📥 Upload", "📊 Master sheet", "🔬 Crash analysis", "⚙️ Settings"]
    )
    with upload_tab:
        tab_upload()
    with master_tab:
        tab_master()
    with analysis_tab:
        tab_analysis()
    with settings_tab:
        tab_settings()


if __name__ == "__main__":
    main()

"""
Robbot — monitor-first web UI.

Run with:    ./run.sh    (or `streamlit run app.py`)
"""

from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st

from src import analysis, config, ingest, ui_data


# -----------------------------------------------------------------------------
# Page setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Robbot — Hatchery Analytics",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Robbot — hatchery water-chemistry intake and crash-quality insights.",
    },
)

config.ensure_dirs()

PAGES = ["Home", "Samples", "Upload ATI", "Insights", "Settings"]


# -----------------------------------------------------------------------------
# Visual system
# -----------------------------------------------------------------------------
def inject_styles() -> None:
    """Apply Robbot chrome: hatchery-lab palette, type, denser Streamlit shell."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=Literata:opsz,wght@7..72,500;7..72,600&display=swap');

:root {
  --rb-ink: #102A2E;
  --rb-slate: #2A4A52;
  --rb-muted: #5A737A;
  --rb-mist: #E6EEF0;
  --rb-paper: #F4F8F9;
  --rb-line: #C5D4D8;
  --rb-accent: #147A7E;
  --rb-accent-deep: #0E5A5E;
  --rb-good: #1F6B4A;
  --rb-warn: #8A5A12;
  --rb-bad: #8F2F2F;
  --rb-radius: 10px;
  --rb-font: "Figtree", "Segoe UI", sans-serif;
  --rb-display: "Literata", Georgia, serif;
}

html, body, [class*="css"] {
  font-family: var(--rb-font) !important;
  color: var(--rb-ink);
}

/* Soft tide wash behind the app — not flat white */
.stApp {
  background:
    radial-gradient(1200px 500px at 12% -10%, rgba(20, 122, 126, 0.10), transparent 55%),
    radial-gradient(900px 420px at 100% 0%, rgba(16, 42, 46, 0.06), transparent 50%),
    linear-gradient(180deg, #F7FBFC 0%, var(--rb-paper) 48%, #EEF4F5 100%) !important;
}

[data-testid="stHeader"] {
  background: transparent !important;
}
[data-testid="stToolbar"] {
  right: 1rem;
}

/* Main column breathing room */
.block-container {
  padding-top: 1.6rem !important;
  padding-bottom: 3rem !important;
  max-width: 1180px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0F2A2F 0%, #163A40 55%, #1A444B 100%) !important;
  border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] * {
  color: #E8F2F3 !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stCaption"] {
  color: rgba(232, 242, 243, 0.62) !important;
}
section[data-testid="stSidebar"] a {
  color: #9FD4D6 !important;
  text-decoration: none !important;
}
section[data-testid="stSidebar"] a:hover {
  color: #D7F1F2 !important;
}
section[data-testid="stSidebar"] hr {
  border-color: rgba(255,255,255,0.12) !important;
}
section[data-testid="stSidebar"] .stButton > button {
  border-radius: 8px !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em;
  border: 1px solid rgba(255,255,255,0.12) !important;
  background: rgba(255,255,255,0.06) !important;
  color: #E8F2F3 !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255,255,255,0.12) !important;
  border-color: rgba(255,255,255,0.22) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"] {
  background: var(--rb-accent) !important;
  border-color: transparent !important;
  color: #fff !important;
}
section[data-testid="stSidebar"] [data-testid="stAlert"] {
  background: rgba(255,255,255,0.08) !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
  color: #E8F2F3 !important;
}

.rb-brand {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  padding: 0.35rem 0.15rem 1.1rem;
  margin-bottom: 0.35rem;
  border-bottom: 1px solid rgba(255,255,255,0.10);
}
.rb-mark {
  width: 2.35rem;
  height: 2.35rem;
  border-radius: 9px;
  background: linear-gradient(145deg, #1FA0A5 0%, #0E5A5E 100%);
  color: #fff;
  font-family: var(--rb-display);
  font-weight: 600;
  font-size: 1.2rem;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 8px 18px rgba(0,0,0,0.22);
  flex-shrink: 0;
}
.rb-name {
  font-family: var(--rb-display);
  font-size: 1.35rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  line-height: 1.1;
  color: #F4FBFC !important;
}
.rb-tag {
  font-size: 0.78rem;
  color: rgba(232, 242, 243, 0.62) !important;
  margin-top: 0.15rem;
  letter-spacing: 0.01em;
}
.rb-nav-label {
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: rgba(232, 242, 243, 0.45) !important;
  margin: 0.85rem 0 0.45rem;
}

/* Page headers */
.rb-page-head {
  margin: 0 0 1.35rem;
  padding-bottom: 1rem;
  border-bottom: 1px solid var(--rb-line);
}
.rb-page-kicker {
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--rb-accent-deep);
  margin: 0 0 0.35rem;
}
.rb-page-title {
  font-family: var(--rb-display);
  font-size: 2.05rem;
  font-weight: 600;
  letter-spacing: -0.03em;
  color: var(--rb-ink);
  margin: 0;
  line-height: 1.15;
}
.rb-page-sub {
  margin: 0.45rem 0 0;
  max-width: 42rem;
  color: var(--rb-muted);
  font-size: 1.02rem;
  line-height: 1.45;
}

/* Metrics as quiet instrument panels */
div[data-testid="stMetric"] {
  background: rgba(255,255,255,0.72);
  border: 1px solid var(--rb-line);
  border-radius: var(--rb-radius);
  padding: 0.85rem 1rem 0.75rem;
  box-shadow: 0 1px 0 rgba(16, 42, 46, 0.04);
}
div[data-testid="stMetric"] label {
  color: var(--rb-muted) !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  font-family: var(--rb-display);
  font-weight: 600;
  color: var(--rb-ink) !important;
}

/* Buttons */
.stButton > button {
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-family: var(--rb-font) !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {
  background: var(--rb-accent) !important;
  border-color: var(--rb-accent) !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover {
  background: var(--rb-accent-deep) !important;
  border-color: var(--rb-accent-deep) !important;
}

/* Inputs / panels */
div[data-testid="stExpander"],
div[data-baseweb="select"] > div,
.stTextInput > div > div,
.stFileUploader,
.stRadio {
  border-radius: 8px !important;
}
div[data-testid="stExpander"] {
  border: 1px solid var(--rb-line) !important;
  background: rgba(255,255,255,0.55) !important;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
  border: 1px solid var(--rb-line);
  border-radius: var(--rb-radius);
  overflow: hidden;
  background: #fff;
}

/* Alerts */
div[data-testid="stAlert"] {
  border-radius: var(--rb-radius) !important;
  border: 1px solid var(--rb-line) !important;
}

h2, h3 {
  font-family: var(--rb-display) !important;
  letter-spacing: -0.02em;
  color: var(--rb-ink) !important;
}
.stMarkdown p, .stCaption, [data-testid="stCaptionContainer"] {
  color: var(--rb-slate);
}

hr {
  border-color: var(--rb-line) !important;
  margin: 1.4rem 0 !important;
}

/* Hide Streamlit chrome that feels less “product” */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
</style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, kicker: str = "Robbot") -> None:
    st.markdown(
        f"""
<div class="rb-page-head">
  <div class="rb-page-kicker">{kicker}</div>
  <h1 class="rb-page-title">{title}</h1>
  <p class="rb-page-sub">{subtitle}</p>
</div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Shared data loading
# -----------------------------------------------------------------------------
def invalidate_sheet_cache():
    for key in ("analyzed_df", "analyzed_error", "analyzed_refreshed_at"):
        st.session_state.pop(key, None)


def load_analyzed_df(force: bool = False) -> tuple[pd.DataFrame, str | None]:
    """Return (dataframe, error_message). Empty frame if unavailable."""
    if force:
        invalidate_sheet_cache()

    if "analyzed_df" in st.session_state:
        return st.session_state["analyzed_df"], st.session_state.get("analyzed_error")

    if not config.credentials_exist():
        st.session_state["analyzed_df"] = pd.DataFrame()
        st.session_state["analyzed_error"] = None
        return st.session_state["analyzed_df"], None

    try:
        rows = ingest.fetch_analyzed_rows()
        df = pd.DataFrame(rows) if rows else pd.DataFrame()
        st.session_state["analyzed_df"] = df
        st.session_state["analyzed_error"] = None
        st.session_state["analyzed_refreshed_at"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M"
        )
    except Exception as e:
        st.session_state["analyzed_df"] = pd.DataFrame()
        st.session_state["analyzed_error"] = str(e)
    return st.session_state["analyzed_df"], st.session_state.get("analyzed_error")


def go_to(page: str):
    st.session_state["nav_page"] = page
    st.query_params["page"] = page


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
def render_sidebar() -> str:
    st.sidebar.markdown(
        """
<div class="rb-brand">
  <div class="rb-mark" aria-label="Robbot logo">
    R
  </div>
  <div>
    <div class="rb-name">Robbot</div>
    <div class="rb-tag">Hatchery water chemistry</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # Allow deep-link / CTA navigation via ?page=
    qp = st.query_params.get("page")
    if qp in PAGES:
        st.session_state["nav_page"] = qp

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    st.sidebar.markdown(
        '<div class="rb-nav-label">Navigate</div>',
        unsafe_allow_html=True,
    )
    for name in PAGES:
        is_current = st.session_state["nav_page"] == name
        if st.sidebar.button(
            name,
            key=f"nav_btn_{name}",
            use_container_width=True,
            type="primary" if is_current else "secondary",
        ):
            st.session_state["nav_page"] = name
            st.query_params["page"] = name
            st.rerun()

    page = st.session_state["nav_page"]

    st.sidebar.divider()
    st.sidebar.markdown(
        '<div class="rb-nav-label">Status</div>',
        unsafe_allow_html=True,
    )
    if config.credentials_exist():
        st.sidebar.success("Google connected")
    else:
        st.sidebar.error("Credentials missing")

    st.sidebar.markdown(
        f"[Open shared sheet]({config.SHARED_SPREADSHEET_URL})"
    )
    refreshed = st.session_state.get("analyzed_refreshed_at")
    if refreshed:
        st.sidebar.caption(f"Refreshed {refreshed}")

    return page


# -----------------------------------------------------------------------------
# Home
# -----------------------------------------------------------------------------
def page_home():
    page_header(
        "Monitor",
        "Dataset health at a glance — labels, water types, and what needs attention.",
        kicker="Operations",
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        if st.button("Refresh data", type="primary", use_container_width=True):
            load_analyzed_df(force=True)
            st.rerun()
    with c2:
        if st.button("Open Samples", use_container_width=True):
            go_to("Samples")
            st.rerun()
    with c3:
        if st.button("Upload ATI", use_container_width=True):
            go_to("Upload ATI")
            st.rerun()

    df, err = load_analyzed_df()
    metrics = ui_data.compute_metrics(df, sheet_error=err)
    if st.session_state.get("analyzed_refreshed_at"):
        metrics.refreshed_at = st.session_state["analyzed_refreshed_at"]

    mcols = st.columns(5)
    mcols[0].metric("Total rows", metrics.total_rows)
    mcols[1].metric("Labeled RQ", metrics.with_run_quality)
    mcols[2].metric("Cultured", metrics.cultured)
    mcols[3].metric("Incoming", metrics.incoming)
    mcols[4].metric("Unmatched labels", metrics.unmatched_labels)

    st.caption(
        f"Local master.csv: **{metrics.local_master_rows}** rows · "
        f"Google: **{'connected' if metrics.credentials_ok else 'not connected'}**"
        + (f" · Refreshed **{metrics.refreshed_at}**" if metrics.refreshed_at else "")
    )

    alerts = ui_data.build_alerts(metrics)
    if alerts:
        st.subheader("Needs attention")
        for a in alerts:
            st.warning(a)

        unmatched = ui_data.unmatched_label_rows(df)
        if not unmatched.empty:
            with st.expander(
                f"Show {len(unmatched)} unmatched row(s) missing Run Quality",
                expanded=False,
            ):
                st.caption(
                    "These analyses are on the sheet but have no Run Quality in "
                    "Hatchery_con. Add Sample ID / RQ / Water Type there, then refresh."
                )
                st.dataframe(
                    ui_data.display_safe_df(unmatched),
                    use_container_width=True,
                    hide_index=True,
                )
                if st.button(
                    "Open these in Samples",
                    key="home_open_unmatched_samples",
                ):
                    st.session_state["samples_rq_filter"] = "Missing"
                    go_to("Samples")
                    st.rerun()
    else:
        st.success("No actionable alerts. Dataset looks ready for monitoring.")

    st.divider()
    st.subheader("Next steps")
    st.markdown(
        "1. **Upload ATI** — add CSV/XLSX files and sync to the shared sheet  \n"
        "2. **Hatchery_con** — fill Run Quality and Water Types for new analyses  \n"
        "3. **Samples** — inspect a row versus the population  \n"
        "4. **Insights** — run crash analysis when you have enough labels"
    )


# -----------------------------------------------------------------------------
# Samples
# -----------------------------------------------------------------------------
def page_samples():
    page_header(
        "Samples",
        "Browse joined ATI and hatchery rows, then compare one sample to the population.",
        kicker="Browse",
    )

    top = st.columns([1, 1, 2])
    with top[0]:
        if st.button("Refresh from Google Sheets", type="primary"):
            load_analyzed_df(force=True)
            st.rerun()
    with top[1]:
        sync = st.button(
            "Sync local master → Sheet",
            disabled=not config.credentials_exist(),
        )
    if sync:
        with st.spinner("Pushing master.csv to Google Sheets…"):
            try:
                res = ingest.sync_master_to_sheet()
                st.success(res.summary())
                load_analyzed_df(force=True)
            except Exception as e:
                st.error(f"Sync failed: {e}")

    if not config.credentials_exist():
        st.warning("Add Google credentials in **Settings** to load samples.")
        return

    df, err = load_analyzed_df()
    if err:
        st.error(f"Could not fetch sheet: {err}")
        return
    if df.empty:
        st.info("No rows in Hatchery_Robbot_analyzed yet. Use **Upload ATI** to add files.")
        return

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        search = st.text_input(
            "Search",
            placeholder="Analysis ID, Sample ID, or Tank ID",
        )
    with f2:
        wt_opts = ["All"]
        if "Water Types Submitted" in df.columns:
            wt_opts += sorted(
                {
                    str(v).strip()
                    for v in df["Water Types Submitted"].dropna().unique()
                    if str(v).strip()
                }
            )
        water_type = st.selectbox("Water type", wt_opts)
    with f3:
        rq_opts = ["All", "Missing"]
        if "Run Quality" in df.columns:
            rq_vals = sorted(
                {
                    int(v)
                    for v in pd.to_numeric(df["Run Quality"], errors="coerce").dropna()
                    .unique()
                }
            )
            rq_opts += [str(v) for v in rq_vals]
        default_rq = st.session_state.pop("samples_rq_filter", "All")
        rq_index = rq_opts.index(default_rq) if default_rq in rq_opts else 0
        run_quality = st.selectbox("Run Quality", rq_opts, index=rq_index)

    filtered = ui_data.filter_analyzed_df(
        df, search=search, water_type=water_type, run_quality=run_quality
    )
    st.caption(f"Showing **{len(filtered)}** of **{len(df)}** rows")

    preview_cols = ui_data.preview_columns(filtered)
    display = ui_data.display_safe_df(
        filtered[preview_cols] if preview_cols else filtered
    )

    # Full-width browse table first
    st.dataframe(display, use_container_width=True, height=360)
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered CSV",
        data=csv_bytes,
        file_name=f"hatchery_samples_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Compare one sample to the population")
    st.caption(
        "Pick a row from the filtered list above, then see where its chemistry "
        "sits versus All / Cultured / Incoming."
    )

    if filtered.empty:
        st.info("No rows match the current filters.")
        return

    label_opts = []
    value_opts = []
    for _, row in filtered.iterrows():
        aid = str(row.get("ATI Analysis ID Number", "") or "").strip()
        sid = str(row.get("Sample ID", "") or "").strip()
        tank = str(row.get("ATI Tank ID number", "") or "").strip()
        value = aid or sid or tank
        if not value:
            continue
        rq = row.get("Run Quality", "")
        wtype = row.get("Water Types Submitted", "")
        label = " · ".join(
            str(x) for x in (aid or sid, f"RQ {rq}" if str(rq) != "" else None, wtype)
            if x not in (None, "", "nan")
        )
        if value not in value_opts:
            value_opts.append(value)
            label_opts.append(label or value)

    if not value_opts:
        st.info("Filtered rows have no Sample/Analysis/Tank ID to inspect.")
        return

    c_pick, c_pop = st.columns([2, 1])
    with c_pick:
        pick_i = st.selectbox(
            "Sample",
            options=list(range(len(value_opts))),
            format_func=lambda i: label_opts[i],
        )
        focus = value_opts[pick_i]
    with c_pop:
        pop = st.radio(
            "Compare against",
            ["All", "Cultured", "Incoming"],
            horizontal=True,
        )
    pop_filter = None if pop == "All" else pop

    comparison = analysis.compare_sample_to_population(
        df, focus_sample=focus, water_type_filter=pop_filter
    )
    if comparison is None:
        st.warning("Sample not found in the selected population.")
        return

    id_cols = st.columns(5)
    id_cols[0].metric("Sample ID", comparison["sample_id"] or "—")
    id_cols[1].metric("Analysis ID", comparison["analysis_id"] or "—")
    id_cols[2].metric("Tank ID", comparison["tank_id"] or "—")
    id_cols[3].metric("Water type", comparison["water_type"] or "—")
    rq_val = comparison["run_quality"]
    id_cols[4].metric(
        "Run Quality",
        str(rq_val) if rq_val is not None else "—",
        help=f"{comparison['n_same_rq']} of {comparison['n_population']} "
        "in this population share this score",
    )
    st.caption(
        f"{comparison['n_same_rq']} of {comparison['n_population']} samples "
        f"in **{pop}** share this Run Quality."
    )

    chem_rows = comparison.get("chemicals") or []
    if chem_rows:
        chem_df = pd.DataFrame(
            [
                {
                    "Chemical": r["name"],
                    "This sample": round(r["value"], 3),
                    "Median": round(r["median"], 3),
                    "P25–P75": f"{r['p25']:.3f} – {r['p75']:.3f}",
                    "Percentile": f"{r['percentile']:.0f}th",
                    "Band": r["band"],
                }
                for r in chem_rows
            ]
        )
        st.dataframe(chem_df, use_container_width=True, hide_index=True)
        st.caption(
            "Bottom 25% / Middle 50% / Top 25% are descriptive positions "
            "in this population — not causal claims."
        )
    else:
        st.info("No comparable chemistry values for this sample.")


# -----------------------------------------------------------------------------
# Upload ATI
# -----------------------------------------------------------------------------
def page_upload_ati():
    page_header(
        "Upload ATI",
        "Add ATI CSV or Excel files to local master.csv, then sync to the shared sheet in one batch.",
        kicker="Intake",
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

    if sync_to_sheet and config.credentials_exist() and parsed_ok:
        status.markdown("Syncing local `master.csv` to Google Sheets in one batch…")
        try:
            result = ingest.sync_master_to_sheet()
            log_lines.append(
                f"📤 **Sheet sync:** {result.summary()} "
                f"(spreadsheet: **{result.spreadsheet_title}**)"
            )
            invalidate_sheet_cache()
        except ingest.CredentialsMissing as e:
            log_lines.append(f"⚠️ Sheet sync skipped: {e}")
        except Exception as e:
            log_lines.append(
                f"❌ Sheet sync failed: `{e}`. "
                "Your files are still in local `master.csv` — use "
                "**Samples → Sync local master → Sheet** to retry."
            )

    progress.empty()
    status.empty()
    st.success(f"Processed {len(uploads)} file(s).")
    st.info(
        "Next: label new analyses in **Hatchery_con** (Run Quality / Water Types), "
        "then review them on **Samples**."
    )
    with st.expander("Full log", expanded=True):
        st.markdown("\n\n".join(log_lines))


# -----------------------------------------------------------------------------
# Insights
# -----------------------------------------------------------------------------
def page_insights():
    page_header(
        "Insights",
        "Train on labeled Run Quality rows to rank which chemicals track with crash quality.",
        kicker="Analysis",
    )

    if not config.credentials_exist():
        st.warning("Add Google credentials in **Settings** to run analysis.")
        return

    df, err = load_analyzed_df()
    if err:
        st.error(f"Could not fetch sheet: {err}")
        return
    if df is None or df.empty:
        st.info("No data available. Use **Upload ATI** to add files first.")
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
            "Combined model (one model on all data, findings split by water type)",
            "Cultured water only",
            "Incoming water only",
            "Both separately (independent model per water type)",
        ],
        index=0,
    )
    label_to_key = {
        "Combined model (one model on all data, findings split by water type)": "combined",
        "Cultured water only": "cultured",
        "Incoming water only": "incoming",
        "Both separately (independent model per water type)": "both",
    }
    choice_key = label_to_key[choice_label]

    focus_options = analysis.focus_sample_options(df, choice=choice_key)
    focus_sample = None
    if focus_options:
        focus_labels = ["None — population report only"] + [
            o["label"] for o in focus_options
        ]
        focus_values = [None] + [o["value"] for o in focus_options]
        picked = st.selectbox(
            "Focus sample (optional)",
            options=list(range(len(focus_labels))),
            format_func=lambda i: focus_labels[i],
            help=(
                "Pick one labelled sample to highlight in the HTML report against "
                "this population. Leave as None for a cohort-only report."
            ),
        )
        focus_sample = focus_values[picked]
    else:
        st.caption("No labelled samples available yet for a focus comparison.")

    run_clicked = st.button("Run analysis", type="primary")
    if run_clicked:
        with st.spinner(
            "Training models, computing SHAP values, and generating reports…"
        ):
            try:
                result = analysis.run_crash_analysis(
                    choice=choice_key, df=df, focus_sample=focus_sample
                )
                st.session_state["last_analysis_result"] = result
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                return

    result = st.session_state.get("last_analysis_result")
    if result is None:
        return

    if not result.report_paths:
        st.warning(
            "No report was generated. Common cause: not enough labelled rows. "
            "You need at least 10 rows with Run Quality filled in, and at least "
            "2 different Run Quality scores."
        )
        return

    st.success(
        f"Generated {len(result.report_paths)} report(s)"
        + (f" — {result.label}" if result.label else "")
    )

    for i, summary in enumerate(result.summaries):
        st.subheader(summary.get("label") or f"Summary {i + 1}")
        scols = st.columns(4)
        if summary.get("best_name"):
            scols[0].metric("Best model", summary["best_name"])
        if summary.get("accuracy") is not None:
            scols[1].metric("CV accuracy", f"{summary['accuracy']:.0%}")
        if summary.get("auc") is not None:
            scols[2].metric("CV ROC AUC", f"{summary['auc']:.2f}")
        if summary.get("n_samples") is not None:
            scols[3].metric("Samples used", summary["n_samples"])

        if summary.get("underpowered"):
            st.warning(
                f"Small / thin labels for this slice (minority RQ class has "
                f"{summary.get('min_class_count', '?')} sample(s); "
                f"{summary.get('n_folds', '?')}-fold CV). Treat rankings as "
                "directional, not precise."
            )

        drivers = summary.get("top_drivers") or []
        if drivers:
            st.markdown("**Top drivers (SHAP on full fit)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Chemical": d["name"],
                            "Mean |SHAP|": round(float(d["importance"]), 4),
                        }
                        for d in drivers
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        stability = summary.get("driver_stability") or []
        if stability:
            n_folds = summary.get("n_folds") or 0
            st.markdown(
                f"**Driver stability across {n_folds}-fold CV** "
                "(how often a chemical was in that fold’s top 5 by "
                "tree importance — higher = more repeatable)"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Chemical": d["name"],
                            "In top 5": f"{d['top_k_hits']}/{n_folds}",
                            "Rate": f"{d['top_k_rate']:.0%}",
                        }
                        for d in stability[:10]
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        confusion = summary.get("confusion")
        if confusion and confusion.get("matrix"):
            st.markdown(
                "**Out-of-fold confusion** (held-out predictions during CV — "
                "rows = true RQ, columns = predicted RQ)"
            )
            labels = confusion["labels"]
            cm_df = pd.DataFrame(
                confusion["matrix"],
                index=[f"True {lab}" for lab in labels],
                columns=[f"Pred {lab}" for lab in labels],
            )
            st.dataframe(cm_df, use_container_width=True)

    st.divider()
    with st.expander("Full HTML report", expanded=len(result.report_paths) == 1):
        for path in result.report_paths:
            name = os.path.basename(path)
            st.markdown(f"**{name}**")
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
# Settings
# -----------------------------------------------------------------------------
def page_settings():
    page_header(
        "Settings",
        "Credentials, shared sheet, and local file paths for this Robbot install.",
        kicker="Configuration",
    )

    st.subheader("Google credentials")
    st.caption(
        "Robbot uses a shared Google service account for the whole team. "
        "Drop the JSON key here to save it as `./credentials/credentials.json`."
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
    st.caption("All colleagues read and write the same sheet.")
    st.markdown("**Sheet ID**")
    st.code(config.SHARED_SPREADSHEET_ID, language="text")
    st.markdown("**Sheet URL**")
    st.code(config.SHARED_SPREADSHEET_URL, language="text")
    st.markdown(f"[Open the shared sheet ↗]({config.SHARED_SPREADSHEET_URL})")

    st.divider()
    st.subheader("Local files")
    st.caption("Where Robbot stores data on this computer.")
    st.code(
        f"Workspace (ROBBOT_HOME): {config.HOME_DIR}\n"
        f"Repo root (code):        {config.REPO_ROOT}\n"
        f"Credentials:             {config.DEFAULT_CREDENTIALS_PATH}\n"
        f"Master CSV:              {config.DEFAULT_MASTER_PATH}\n"
        f"Reports:                 {config.REPORTS_DIR}\n"
        f"Samples:                 {config.SAMPLES_DIR}\n",
        language="text",
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    inject_styles()
    page = render_sidebar()

    if page == "Home":
        page_home()
    elif page == "Samples":
        page_samples()
    elif page == "Upload ATI":
        page_upload_ati()
    elif page == "Insights":
        page_insights()
    else:
        page_settings()


if __name__ == "__main__":
    main()

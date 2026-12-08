"""
Ingest engine for Robbot.

Public API used by the Streamlit app. All functions are non-interactive — they
take their arguments explicitly so the UI can drive them.

The heavy lifting (CSV parsing, Google Sheets sync) is ported from the
original robbot.py.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from typing import Iterable, Optional

import gspread
from google.oauth2.service_account import Credentials

from . import config


# =============================================================================
# Schema constants (master sheet column order)
# =============================================================================
ELEMENT_COLUMNS = [
    "ATI Tank ID number", "ATI Analysis ID Number",
    "Salinity", "Carbonate_hardness", "Chloride", "Sodium", "Magnesium", "Sulfur",
    "Calcium", "Potassium", "Bromine", "Strontium", "Boron", "Fluorine", "Lithium",
    "Silicon", "Iodine", "Barium", "Molybdenum", "Nickel", "Rubidium", "Manganese",
    "Arsenic", "Beryllium", "Chrome", "Cobalt", "Iron", "Copper", "Selenium",
    "Silver", "Vanadium", "Zinc", "Tin", "Nitrate", "Phosphorus", "Phosphate",
    "Aluminium", "Antimony", "Bismuth", "Lead", "Cadmium", "Lanthanum", "Thallium",
    "Zirconium", "Germanium", "Gallium", "Neodym", "Niobium", "Titanium", "Tungsten",
    "Mercury", "Tellur",
]

HATCHERY_CON_COLUMNS = [
    "Sample ID", "ATI Tank ID number", "ATI Analysis ID Number",
    "Run Quality", "Water Types Submitted",
]

# Map element name as it appears in the ATI CSV → master-sheet column name
ELEMENT_MAP = {
    "Salinity": "Salinity",
    "Carbonate hardness": "Carbonate_hardness",
    "Chloride": "Chloride",
    "Sodium": "Sodium",
    "Magnesium": "Magnesium",
    "Sulfur": "Sulfur",
    "Calcium": "Calcium",
    "Potassium": "Potassium",
    "Bromine": "Bromine",
    "Strontium": "Strontium",
    "Boron": "Boron",
    "Fluorine": "Fluorine",
    "Lithium": "Lithium",
    "Silicon": "Silicon",
    "Iodine": "Iodine",
    "Barium": "Barium",
    "Molybdenum": "Molybdenum",
    "Nickel": "Nickel",
    "Rubidium": "Rubidium",
    "Manganese": "Manganese",
    "Arsenic": "Arsenic",
    "Beryllium": "Beryllium",
    "Chrome": "Chrome",
    "Cobalt": "Cobalt",
    "Iron": "Iron",
    "Copper": "Copper",
    "Selenium": "Selenium",
    "Silver": "Silver",
    "Vanadium": "Vanadium",
    "Zinc": "Zinc",
    "Tin": "Tin",
    "Nitrate": "Nitrate",
    "Phosphorus": "Phosphorus",
    "Phosphate": "Phosphate",
    "Aluminium": "Aluminium",
    "Antimony": "Antimony",
    "Bismuth": "Bismuth",
    "Lead": "Lead",
    "Cadmium": "Cadmium",
    "Lanthanum": "Lanthanum",
    "Thallium": "Thallium",
    "Zirconium": "Zirconium",
    "Germanium": "Germanium",
    "Gallium": "Gallium",
    "Neodym": "Neodym",
    "Niobium": "Niobium",
    "Titanium": "Titanium",
    "Tungsten": "Tungsten",
    "Mercury": "Mercury",
    "Tellur": "Tellur",
}


# =============================================================================
# Auth
# =============================================================================
class CredentialsMissing(Exception):
    """Raised when the service-account JSON is missing or unreadable."""


def get_gspread_client() -> gspread.Client:
    """Authenticate with Google Sheets using the bundled service account JSON."""
    creds_path = config.get_credentials_path()
    if not os.path.exists(creds_path):
        raise CredentialsMissing(
            f"Service-account JSON not found at {creds_path}. "
            "Drop your credentials.json into the credentials/ folder."
        )
    credentials = Credentials.from_service_account_file(
        creds_path, scopes=config.GOOGLE_SCOPES
    )
    return gspread.authorize(credentials)


def open_spreadsheet(client: Optional[gspread.Client] = None,
                     spreadsheet_id: Optional[str] = None):
    """Open the shared spreadsheet. Defaults to the configured shared sheet."""
    client = client or get_gspread_client()
    spreadsheet_id = spreadsheet_id or config.SHARED_SPREADSHEET_ID
    return client.open_by_key(spreadsheet_id)


def get_service_account_email() -> Optional[str]:
    """Read the client_email from the credentials JSON, for display in the UI."""
    creds_path = config.get_credentials_path()
    if not os.path.exists(creds_path):
        return None
    try:
        import json
        with open(creds_path, "r") as f:
            return json.load(f).get("client_email")
    except (OSError, ValueError):
        return None


def extract_spreadsheet_id(url_or_id: str) -> str:
    """Pull the spreadsheet ID out of a Google Sheets URL, or return as-is."""
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url_or_id)
    return match.group(1) if match else url_or_id


# =============================================================================
# CSV parsing
# =============================================================================
def _decode_ati_text(data: bytes) -> str:
    """
    Decode ATI CSV bytes.

    Newer ATI exports often use Windows-1252 / Latin-1 (degree °, micro µ in
    unit columns). Older exports are UTF-8. Try UTF-8 first, then fall back.
    """
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    # Last resort: never raise on decode; replace undecodable bytes.
    return data.decode("utf-8", errors="replace")


def _detect_ati_delimiter(text: str) -> str:
    """ATI exports are either comma-separated or semicolon-separated."""
    first_line = text.splitlines()[0] if text else ""
    # Count separators outside of a naive first-line scan. Semicolon exports
    # typically look like: "User";"Tank ID";"Analysis ID";"Date"
    if first_line.count(";") > first_line.count(","):
        return ";"
    return ","


def _cell_to_str(value) -> str:
    """Normalize Excel/CSV cell values to plain strings for parsing."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        # Tank / Analysis IDs often arrive as 87836.0 from Excel.
        if value.is_integer():
            return str(int(value))
        return str(value)
    if isinstance(value, int):
        return str(value)
    return str(value).strip()


def _parse_ati_rows(rows: list[list[str]]) -> dict:
    """Turn parsed CSV/Excel rows into a master-sheet dict."""
    parsed: dict = {col: "" for col in ELEMENT_COLUMNS}

    # Header pattern:
    #   Row 0: User, Tank ID, Analysis ID, Date, ...
    #   Row 1: Marta Gomez-Chiarri, 87836, 283369, ...
    if len(rows) > 1:
        values = rows[1]
        if len(values) > 1:
            parsed["ATI Tank ID number"] = values[1].strip()
        if len(values) > 2:
            parsed["ATI Analysis ID Number"] = values[2].strip()

    # Element block starts after the "Element,Symbol,Value,..." header row.
    start = 4
    for i, row in enumerate(rows):
        if row and row[0].strip().lower() == "element":
            start = i + 1
            break

    for row in rows[start:]:
        if len(row) < 3:
            continue
        element_name = row[0].strip()
        raw_value = row[2].strip()
        # European decimal: "12,34" -> "12.34"
        value = raw_value.replace(",", ".") if raw_value else "0.00"
        col_name = ELEMENT_MAP.get(element_name)
        if col_name:
            parsed[col_name] = value

    return parsed


def _rows_from_ati_csv_bytes(data: bytes) -> list[list[str]]:
    import io

    text = _decode_ati_text(data)
    delimiter = _detect_ati_delimiter(text)
    return list(csv.reader(io.StringIO(text), delimiter=delimiter))


def _rows_from_ati_xlsx_bytes(data: bytes) -> list[list[str]]:
    """Read the first sheet of an ATI .xlsx export into string rows."""
    import io

    try:
        import openpyxl
    except ImportError as e:
        raise ImportError(
            "Excel (.xlsx) support requires openpyxl. "
            "Install it with: pip install openpyxl"
        ) from e

    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    try:
        ws = wb.active
        rows: list[list[str]] = []
        for row in ws.iter_rows(values_only=True):
            rows.append([_cell_to_str(cell) for cell in row])
        return rows
    finally:
        wb.close()


def parse_ati_file(filepath: str) -> dict:
    """Parse an ATI analysis CSV or Excel (.xlsx) file."""
    with open(filepath, "rb") as f:
        return parse_ati_file_bytes(f.read(), filename=os.path.basename(filepath))


def parse_ati_csv(filepath: str) -> dict:
    """Backward-compatible alias for parse_ati_file()."""
    return parse_ati_file(filepath)


def parse_ati_file_bytes(data: bytes, filename: str = "<upload>") -> dict:
    """
    Parse an ATI CSV or Excel upload.

    Supported:
      - .csv  (comma or semicolon; UTF-8 or Latin-1/cp1252)
      - .xlsx (ATI Excel export; same table layout as CSV)
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        rows = _rows_from_ati_xlsx_bytes(data)
    elif ext in (".xls",):
        raise ValueError(
            "Old Excel .xls is not supported. Re-save as .xlsx or .csv and try again."
        )
    else:
        # Default / .csv / unknown text exports
        rows = _rows_from_ati_csv_bytes(data)
    return _parse_ati_rows(rows)


def parse_ati_csv_bytes(data: bytes, filename: str = "<upload>") -> dict:
    """Backward-compatible alias for parse_ati_file_bytes()."""
    return parse_ati_file_bytes(data, filename=filename)


# =============================================================================
# Master CSV (local cache)
# =============================================================================
def normalize_master_row(row: dict) -> dict:
    """Map old column names (Tank_ID, ATI_Analysis_ID) to new ones."""
    normalized: dict = {}
    tank_id = row.get("ATI Tank ID number") or row.get("Tank_ID") or row.get("Tank ID") or ""
    normalized["ATI Tank ID number"] = str(tank_id).strip()
    analysis_id = (
        row.get("ATI Analysis ID Number")
        or row.get("ATI_Analysis_ID")
        or row.get("Analysis_ID")
        or ""
    )
    normalized["ATI Analysis ID Number"] = str(analysis_id).strip()
    for col in ELEMENT_COLUMNS:
        if col not in ("ATI Tank ID number", "ATI Analysis ID Number"):
            normalized[col] = row.get(col, "")
    return normalized


def append_to_master(data: dict, master_path: Optional[str] = None,
                     overwrite_duplicate: bool = False) -> tuple[bool, str]:
    """
    Append a parsed ATI row to the local master.csv.

    Returns (was_added, message).
    If the analysis ID already exists and overwrite_duplicate is False, returns (False, ...).
    """
    master_path = master_path or config.DEFAULT_MASTER_PATH

    # Create with header if missing
    if not os.path.exists(master_path):
        with open(master_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(ELEMENT_COLUMNS)

    # Detect duplicate
    analysis_id = str(data.get("ATI Analysis ID Number", "")).strip()
    if analysis_id:
        with open(master_path, "r", encoding="utf-8") as f:
            existing_ids = {
                str(r.get("ATI Analysis ID Number", "")).strip()
                for r in csv.DictReader(f)
            }
        if analysis_id in existing_ids and not overwrite_duplicate:
            return False, f"Analysis ID {analysis_id} already in master.csv (skipped)."

    with open(master_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([data.get(col, "") for col in ELEMENT_COLUMNS])

    return True, f"Appended Analysis ID {analysis_id} to master.csv."


def read_master(master_path: Optional[str] = None) -> list[dict]:
    """Load and normalize all rows from master.csv. Returns [] if file missing."""
    master_path = master_path or config.DEFAULT_MASTER_PATH
    if not os.path.exists(master_path):
        return []
    with open(master_path, "r", encoding="utf-8") as f:
        return [normalize_master_row(row) for row in csv.DictReader(f)]


# =============================================================================
# Google Sheets sync
# =============================================================================
def _get_or_create_worksheet(spreadsheet, title: str, headers: Optional[Iterable[str]] = None):
    try:
        return spreadsheet.worksheet(title)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=title, rows=1000, cols=60)
        if headers:
            ws.update("A1", [list(headers)])
        return ws


@dataclass
class SyncResult:
    added: int
    skipped: int
    matched: int
    unmatched: int
    spreadsheet_title: str

    def summary(self) -> str:
        return (
            f"Added {self.added} new rows, skipped {self.skipped} duplicates. "
            f"Joined with Hatchery_con: {self.matched} matched, {self.unmatched} unmatched."
        )


def sync_master_to_sheet(master_path: Optional[str] = None,
                         spreadsheet_id: Optional[str] = None) -> SyncResult:
    """
    Push everything in master.csv to the shared Google Sheet, then refresh the
    Hatchery_Robbot_analyzed tab. Skips rows already present (by Analysis ID).
    """
    rows = read_master(master_path)
    if not rows:
        return SyncResult(0, 0, 0, 0, "")

    spreadsheet = open_spreadsheet(spreadsheet_id=spreadsheet_id)
    ati_sheet = _get_or_create_worksheet(spreadsheet, config.TAB_ATI_REFORMAT, ELEMENT_COLUMNS)

    # Existing analysis IDs in Google Sheet
    try:
        existing = ati_sheet.get_all_records()
        existing_ids = {str(r.get("ATI Analysis ID Number", "")).strip() for r in existing}
    except Exception:
        existing_ids = set()

    new_rows = []
    skipped = 0
    for r in rows:
        aid = str(r.get("ATI Analysis ID Number", "")).strip()
        if aid in existing_ids:
            skipped += 1
            continue
        new_rows.append([r.get(col, "") for col in ELEMENT_COLUMNS])

    if new_rows:
        if not existing_ids:
            ati_sheet.update("A1", [ELEMENT_COLUMNS])
        ati_sheet.append_rows(new_rows)

    # Refresh the analyzed tab
    matched, unmatched = _refresh_analyzed_tab(spreadsheet)

    return SyncResult(
        added=len(new_rows),
        skipped=skipped,
        matched=matched,
        unmatched=unmatched,
        spreadsheet_title=spreadsheet.title,
    )


def sync_single_row_to_sheet(data: dict,
                             spreadsheet_id: Optional[str] = None,
                             overwrite_duplicate: bool = True) -> SyncResult:
    """Push one parsed ATI row to the sheet (used by the Upload tab)."""
    spreadsheet = open_spreadsheet(spreadsheet_id=spreadsheet_id)
    ati_sheet = _get_or_create_worksheet(spreadsheet, config.TAB_ATI_REFORMAT, ELEMENT_COLUMNS)

    target_aid = str(data.get("ATI Analysis ID Number", "")).strip()
    added = 0
    skipped = 0

    try:
        existing = ati_sheet.get_all_records()
        for i, row in enumerate(existing, start=2):
            if str(row.get("ATI Analysis ID Number", "")).strip() == target_aid:
                if overwrite_duplicate:
                    ati_sheet.delete_rows(i)
                else:
                    skipped = 1
                break
    except Exception:
        pass

    if not skipped:
        ati_sheet.append_row([data.get(col, "") for col in ELEMENT_COLUMNS])
        added = 1

    matched, unmatched = _refresh_analyzed_tab(spreadsheet)
    return SyncResult(
        added=added,
        skipped=skipped,
        matched=matched,
        unmatched=unmatched,
        spreadsheet_title=spreadsheet.title,
    )


def _refresh_analyzed_tab(spreadsheet) -> tuple[int, int]:
    """
    Rebuild the Hatchery_Robbot_analyzed tab by joining ATI_Reformat_Robbot
    with Hatchery_con on ATI Tank ID number / ATI Analysis ID Number.

    Returns (matched, unmatched) row counts.
    """
    try:
        ati_sheet = spreadsheet.worksheet(config.TAB_ATI_REFORMAT)
        ati_data = ati_sheet.get_all_records()
    except gspread.WorksheetNotFound:
        return 0, 0
    if not ati_data:
        return 0, 0

    # Build lookup from Hatchery_con
    try:
        hatchery_sheet = spreadsheet.worksheet(config.TAB_HATCHERY_CON)
        hatchery_data = hatchery_sheet.get_all_records()
    except gspread.WorksheetNotFound:
        hatchery_sheet = spreadsheet.add_worksheet(
            title=config.TAB_HATCHERY_CON, rows=1000, cols=10
        )
        hatchery_sheet.update("A1", [HATCHERY_CON_COLUMNS])
        hatchery_data = []

    by_tank, by_analysis = {}, {}
    for row in hatchery_data:
        meta = {
            "Sample ID": str(row.get("Sample ID", "")).strip(),
            "Run Quality": row.get("Run Quality", ""),
            "Water Types Submitted": row.get("Water Types Submitted", ""),
        }
        tank = str(row.get("ATI Tank ID number", "")).strip()
        analysis = str(row.get("ATI Analysis ID Number", "")).strip()
        if tank:
            by_tank[tank] = meta
        if analysis:
            by_analysis[analysis] = meta

    element_cols = [c for c in ELEMENT_COLUMNS
                    if c not in ("ATI Tank ID number", "ATI Analysis ID Number")]
    headers = [
        "Sample ID", "ATI Tank ID number", "ATI Analysis ID Number",
        "Run Quality", "Water Types Submitted",
    ] + element_cols
    out_rows = [headers]

    matched = unmatched = 0
    for ati_row in ati_data:
        tank = str(ati_row.get("ATI Tank ID number", "")).strip()
        analysis = str(ati_row.get("ATI Analysis ID Number", "")).strip()
        meta = by_analysis.get(analysis) or by_tank.get(tank) or {}
        if meta:
            matched += 1
        else:
            unmatched += 1
        row_values = [
            meta.get("Sample ID", ""),
            tank,
            analysis,
            meta.get("Run Quality", ""),
            meta.get("Water Types Submitted", ""),
        ] + [ati_row.get(col, "") for col in element_cols]
        out_rows.append(row_values)

    analyzed_sheet = _get_or_create_worksheet(spreadsheet, config.TAB_ANALYZED)
    analyzed_sheet.clear()
    analyzed_sheet.update("A1", out_rows)

    return matched, unmatched


# =============================================================================
# Convenience: read the analyzed tab as a list of dicts (for the Master tab in UI)
# =============================================================================
def fetch_analyzed_rows(spreadsheet_id: Optional[str] = None) -> list[dict]:
    """Pull the joined Hatchery_Robbot_analyzed tab. Returns [] if empty/missing."""
    spreadsheet = open_spreadsheet(spreadsheet_id=spreadsheet_id)
    try:
        ws = spreadsheet.worksheet(config.TAB_ANALYZED)
        return ws.get_all_records()
    except gspread.WorksheetNotFound:
        return []

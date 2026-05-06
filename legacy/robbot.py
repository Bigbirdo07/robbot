#!/usr/bin/env python3
"""
Robbot - ATI Water Analysis CSV Manager
A terminal-based assistant for managing ATI water analysis data.
Now with Google Sheets integration!
"""

import os
import csv
import glob
import re
import json
import shutil
from datetime import datetime

# Google Sheets integration (optional - will auto-install if needed)
import subprocess
import sys

def _auto_install_google_packages():
    """Auto-install Google Sheets packages if missing (runs once at startup)."""
    try:
        import gspread
        return  # Already installed, nothing to do
    except ImportError:
        pass

    print("First-time setup: Installing Google Sheets packages...")
    install_commands = [
        [sys.executable, "-m", "pip", "install", "gspread", "google-auth"],
        [sys.executable, "-m", "pip", "install", "--user", "gspread", "google-auth"],
        [sys.executable, "-m", "pip", "install", "--break-system-packages", "gspread", "google-auth"],
    ]
    for cmd in install_commands:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode == 0:
                print("Google Sheets packages installed successfully!\n")
                return
        except (subprocess.SubprocessError, FileNotFoundError):
            continue
    print("Warning: Could not auto-install Google Sheets packages.")
    print("  Install manually with: pip install gspread google-auth\n")

_auto_install_google_packages()

try:
    import gspread
    from google.oauth2.service_account import Credentials
    GSPREAD_AVAILABLE = True
except ImportError:
    GSPREAD_AVAILABLE = False

# =============================================================================
# CONFIGURATION
# =============================================================================
DEFAULT_MASTER_NAME = "master_sheet.csv"
# Config file stored next to the script
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robbot_config.json")

# Google Sheets tab names
TAB_HATCHERY_CON = "Hatchery_con"
TAB_ATI_REFORMAT = "ATI_Reformat_Robbot"
TAB_ANALYZED = "Hatchery_Robbot_analyzed"

# Google Sheets API scopes
GOOGLE_SCOPES = [
    'https://www.googleapis.com/auth/spreadsheets',
    'https://www.googleapis.com/auth/drive'
]
# =============================================================================


def load_config():
    """Load configuration from file. Returns None if no config exists."""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                return json.load(f)
        except:
            return None
    return None


def save_config(config):
    """Save configuration to file."""
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=2)


def get_master_directory():
    """Get the master directory from config, or None if not set."""
    config = load_config()
    if config and 'master_directory' in config:
        return config['master_directory']
    return None


def set_master_directory(path):
    """Set and save the master directory."""
    config = load_config() or {}
    config['master_directory'] = path
    save_config(config)


def get_script_directory():
    """Get the directory where robbot.py is located."""
    return os.path.dirname(os.path.abspath(__file__))


def get_google_credentials_path():
    """Get the path to Google credentials JSON file from config."""
    config = load_config()
    if config and 'google_credentials_path' in config:
        return config['google_credentials_path']
    return None


def set_google_credentials_path(path):
    """Set and save the Google credentials path."""
    config = load_config() or {}
    config['google_credentials_path'] = path
    save_config(config)


def get_google_spreadsheet_id():
    """Get the saved Google Spreadsheet ID from config."""
    config = load_config()
    if config and 'google_spreadsheet_id' in config:
        return config['google_spreadsheet_id']
    return None


def set_google_spreadsheet_id(spreadsheet_id):
    """Set and save the Google Spreadsheet ID."""
    config = load_config() or {}
    config['google_spreadsheet_id'] = spreadsheet_id
    save_config(config)


def get_gspread_client():
    """Get authenticated gspread client using service account credentials."""
    if not GSPREAD_AVAILABLE:
        return None

    creds_path = get_google_credentials_path()
    if not creds_path or not os.path.exists(creds_path):
        return None

    try:
        credentials = Credentials.from_service_account_file(creds_path, scopes=GOOGLE_SCOPES)
        client = gspread.authorize(credentials)
        return client
    except Exception as e:
        print(f"Error authenticating with Google: {e}")
        return None


def extract_spreadsheet_id(url_or_id):
    """Extract spreadsheet ID from a Google Sheets URL or return the ID if already provided."""
    if '/' in url_or_id:
        # It's a URL - extract the ID
        # Format: https://docs.google.com/spreadsheets/d/SPREADSHEET_ID/edit...
        match = re.search(r'/spreadsheets/d/([a-zA-Z0-9-_]+)', url_or_id)
        if match:
            return match.group(1)
    return url_or_id


def setup_google_sheets():
    """Interactive setup for Google Sheets integration."""
    if not GSPREAD_AVAILABLE:
        print("\nGoogle Sheets integration requires additional packages.")
        print("Please install them with:")
        print("  pip install gspread google-auth")
        return False

    print("\n" + "=" * 50)
    print("       Google Sheets Setup")
    print("=" * 50)
    print()
    print("To use Google Sheets, you need a Service Account credentials file.")
    print()
    print("Steps to get credentials:")
    print("1. Go to Google Cloud Console (console.cloud.google.com)")
    print("2. Create a project (or select existing)")
    print("3. Enable 'Google Sheets API' and 'Google Drive API'")
    print("4. Create a Service Account and download the JSON key file")
    print("5. Share your Google Spreadsheet with the service account email")
    print()

    creds_path = input("Enter path to your credentials JSON file (or drag it here): ").strip()
    creds_path = creds_path.strip('"').strip("'").replace("\\ ", " ").replace("\\", "")

    if not os.path.exists(creds_path):
        print(f"File not found: {creds_path}")
        return False

    set_google_credentials_path(creds_path)

    # Test the credentials
    client = get_gspread_client()
    if client:
        print("\nGoogle Sheets authentication successful!")

        # Get the service account email to display
        try:
            with open(creds_path, 'r') as f:
                creds_data = json.load(f)
                email = creds_data.get('client_email', 'Unknown')
                print(f"\nIMPORTANT: Share your Google Spreadsheet with this email:")
                print(f"  {email}")
        except:
            pass

        return True
    else:
        print("Failed to authenticate with Google Sheets.")
        return False


def get_or_create_worksheet(spreadsheet, title, headers=None):
    """Get a worksheet by title, or create it if it doesn't exist."""
    try:
        worksheet = spreadsheet.worksheet(title)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(title=title, rows=1000, cols=60)
        if headers:
            worksheet.update('A1', [headers])
    return worksheet


def sync_to_google_sheets(data, spreadsheet_id=None):
    """
    Sync ATI data to Google Sheets with 3-tab structure:
    - Tab 1: Hatchery_con (read metadata)
    - Tab 2: ATI_Reformat_Robbot (write ATI results)
    - Tab 3: Hatchery_Robbot_analyzed (merged data)
    """
    if not GSPREAD_AVAILABLE:
        print("Google Sheets not available. Install with: pip install gspread google-auth")
        return False

    client = get_gspread_client()
    if not client:
        print("Not authenticated with Google Sheets. Run setup first.")
        return False

    # Get spreadsheet ID if not provided
    if not spreadsheet_id:
        spreadsheet_id = get_google_spreadsheet_id()

    if not spreadsheet_id:
        print("\nNo Google Spreadsheet configured.")
        url_or_id = input("Enter Google Spreadsheet URL or ID: ").strip()
        spreadsheet_id = extract_spreadsheet_id(url_or_id)
        set_google_spreadsheet_id(spreadsheet_id)

    try:
        spreadsheet = client.open_by_key(spreadsheet_id)
        print(f"\nConnected to: {spreadsheet.title}")
    except Exception as e:
        print(f"Error opening spreadsheet: {e}")
        print("Make sure you've shared the spreadsheet with your service account email.")
        return False

    # --- Tab 2: ATI_Reformat_Robbot (write ATI results) ---
    print(f"\nWriting to tab: {TAB_ATI_REFORMAT}...")

    # Define headers for ATI results (Tank_ID, ATI_Analysis_ID + all elements)
    ati_headers = ELEMENT_COLUMNS  # Already has Tank_ID, ATI_Analysis_ID, and all elements

    ati_sheet = get_or_create_worksheet(spreadsheet, TAB_ATI_REFORMAT, ati_headers)

    # Check if this record already exists (by ATI Analysis ID Number - unique per analysis)
    try:
        existing_data = ati_sheet.get_all_records()
        existing_analysis_ids = {str(row.get('ATI Analysis ID Number', '')).strip() for row in existing_data}

        if str(data.get('ATI Analysis ID Number', '')).strip() in existing_analysis_ids:
            print(f"  ATI Analysis ID Number {data['ATI Analysis ID Number']} already exists in Google Sheet.")
            response = input("  Overwrite? (y/n): ").strip().lower()
            if response != 'y':
                print("  Skipped Google Sheets update.")
                return True
            # Find and delete the existing row
            for i, row in enumerate(existing_data, start=2):  # start=2 to account for header
                if str(row.get('ATI Analysis ID Number', '')).strip() == str(data['ATI Analysis ID Number']).strip():
                    ati_sheet.delete_rows(i)
                    break
    except Exception as e:
        print(f"  Note: Could not check for existing records: {e}")

    # Prepare and append the new row
    new_row = [data.get(col, '') for col in ati_headers]
    ati_sheet.append_row(new_row)
    print(f"  Added ATI Tank ID number: {data['ATI Tank ID number']}, ATI Analysis ID Number: {data['ATI Analysis ID Number']}")

    # --- Tab 3: Hatchery_Robbot_analyzed (merged data) ---
    print(f"\nUpdating merged tab: {TAB_ANALYZED}...")
    update_analyzed_tab(spreadsheet)

    print("\nGoogle Sheets sync complete!")
    return True


def update_analyzed_tab(spreadsheet):
    """
    Update the Hatchery_Robbot_analyzed tab by joining:
    - ATI_Reformat_Robbot (ATI results with Tank_ID, ATI_Analysis_ID, elements)
    - Hatchery_con (metadata with exact headers: Sample ID, ATI Tank ID number, ATI Analysis ID Number, Run Quality, Water Types Submitted)

    Join is performed on "ATI Tank ID number" and/or "ATI Analysis ID Number".
    """
    try:
        # Get ATI results from Tab 2
        ati_sheet = spreadsheet.worksheet(TAB_ATI_REFORMAT)
        ati_data = ati_sheet.get_all_records()

        if not ati_data:
            print("  No ATI data to merge.")
            return

        # Get metadata from Tab 1 (Hatchery_con)
        try:
            hatchery_sheet = spreadsheet.worksheet(TAB_HATCHERY_CON)
            hatchery_data = hatchery_sheet.get_all_records()

            # Create lookup dicts by both Tank ID and Analysis ID for matching
            # Using exact column names from Hatchery_con: "ATI Tank ID number", "ATI Analysis ID Number"
            hatchery_by_tank = {}
            hatchery_by_analysis = {}

            print(f"  Reading {len(hatchery_data)} rows from {TAB_HATCHERY_CON}...")

            for row in hatchery_data:
                # Get values using exact column names from Hatchery_con
                sample_id = str(row.get('Sample ID', '')).strip()
                tank_id = str(row.get('ATI Tank ID number', '')).strip()
                analysis_id = str(row.get('ATI Analysis ID Number', '')).strip()
                run_quality = row.get('Run Quality', '')
                water_types = row.get('Water Types Submitted', '')

                metadata = {
                    'Sample ID': sample_id,
                    'Run Quality': run_quality,
                    'Water Types Submitted': water_types
                }

                # Store in lookup dicts (only if IDs are not empty)
                if tank_id:
                    hatchery_by_tank[tank_id] = metadata
                if analysis_id:
                    hatchery_by_analysis[analysis_id] = metadata

            print(f"  Found {len(hatchery_by_tank)} Tank IDs and {len(hatchery_by_analysis)} Analysis IDs in Hatchery_con")

        except gspread.WorksheetNotFound:
            print(f"  Note: {TAB_HATCHERY_CON} tab not found. Creating with template.")
            hatchery_sheet = spreadsheet.add_worksheet(title=TAB_HATCHERY_CON, rows=1000, cols=10)
            hatchery_sheet.update('A1', [HATCHERY_CON_COLUMNS])
            hatchery_by_tank = {}
            hatchery_by_analysis = {}

        # Define headers for analyzed tab - key columns first, then elements (excluding ID columns already listed)
        element_cols = [col for col in ELEMENT_COLUMNS if col not in ['ATI Tank ID number', 'ATI Analysis ID Number']]
        analyzed_headers = ['Sample ID', 'ATI Tank ID number', 'ATI Analysis ID Number', 'Run Quality', 'Water Types Submitted'] + element_cols

        # Build merged data
        merged_rows = [analyzed_headers]
        matched = 0
        unmatched = 0

        for ati_row in ati_data:
            # Get ATI Tank ID number and ATI Analysis ID Number from ATI data
            # (column names now match between ATI_Reformat_Robbot and Hatchery_con)
            tank_id = str(ati_row.get('ATI Tank ID number', '')).strip()
            analysis_id = str(ati_row.get('ATI Analysis ID Number', '')).strip()

            # Try to find matching metadata (first by analysis_id, then by tank_id)
            metadata = hatchery_by_analysis.get(analysis_id) or hatchery_by_tank.get(tank_id) or {}

            if metadata:
                matched += 1
            else:
                unmatched += 1

            # Build row with key columns first
            row_values = [
                metadata.get('Sample ID', ''),              # Sample ID from Hatchery_con
                tank_id,                                     # ATI Tank ID number from ATI data
                analysis_id,                                 # ATI Analysis ID Number from ATI data
                metadata.get('Run Quality', ''),             # Run Quality from Hatchery_con
                metadata.get('Water Types Submitted', '')    # Water Types Submitted from Hatchery_con
            ]

            # Add element values
            for col in element_cols:
                row_values.append(ati_row.get(col, ''))

            merged_rows.append(row_values)

        # Write to analyzed tab
        analyzed_sheet = get_or_create_worksheet(spreadsheet, TAB_ANALYZED)
        analyzed_sheet.clear()
        analyzed_sheet.update('A1', merged_rows)

        print(f"  Merged {len(merged_rows) - 1} ATI records.")
        print(f"  Matched with Hatchery_con: {matched}, No match: {unmatched}")

    except Exception as e:
        print(f"  Error updating analyzed tab: {e}")


def first_time_setup():
    """Run first-time setup to configure master directory."""
    # Use the folder where robbot.py is located
    master_dir = get_script_directory()

    print("=" * 50)
    print("       ROBBOT - First Time Setup")
    print("=" * 50)
    print()
    print("Welcome! It looks like this is your first time running Robbot.")
    print()
    print("Your Master Sheet will be stored in this folder:")
    print(f"  {master_dir}")
    print()
    print("  1. Continue")
    print()

    input("Press 1 to continue: ")

    set_master_directory(master_dir)
    print()
    print("Setup complete! This folder will store all your ATI data.")
    print()
    input("Press Enter to continue...")
    return master_dir

# Master sheet column order (matching ATI analysis format)
# Column names match Hatchery_con format for easy joining
ELEMENT_COLUMNS = [
    "ATI Tank ID number", "ATI Analysis ID Number",
    "Salinity", "Carbonate_hardness", "Chloride", "Sodium", "Magnesium", "Sulfur",
    "Calcium", "Potassium", "Bromine", "Strontium", "Boron", "Fluorine", "Lithium",
    "Silicon", "Iodine", "Barium", "Molybdenum", "Nickel", "Rubidium", "Manganese",
    "Arsenic", "Beryllium", "Chrome", "Cobalt", "Iron", "Copper", "Selenium",
    "Silver", "Vanadium", "Zinc", "Tin", "Nitrate", "Phosphorus", "Phosphate",
    "Aluminium", "Antimony", "Bismuth", "Lead", "Cadmium", "Lanthanum", "Thallium",
    "Zirconium", "Germanium", "Gallium", "Neodym", "Niobium", "Titanium", "Tungsten",
    "Mercury", "Tellur"
]

# Hatchery_con expected columns (user maintains this tab) - exact header names with spaces
HATCHERY_CON_COLUMNS = [
    "Sample ID", "ATI Tank ID number", "ATI Analysis ID Number", "Run Quality", "Water Types Submitted"
]

# Mapping from ATI element names to column names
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


def clear_screen():
    """Clear the terminal screen."""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header():
    """Print Robbot header."""
    print("=" * 50)
    print("       ROBBOT - ATI Water Analysis Manager")
    print("=" * 50)
    print()


def parse_ati_csv(filepath):
    """
    Parse an ATI analysis CSV file and extract data into a flat row format.
    Returns a dictionary with Tank_ID, ATI_Analysis_ID, and all element values.
    """
    data = {}

    with open(filepath, 'r', encoding='utf-8') as f:
        # Use csv.reader to properly handle quoted fields with commas
        reader = csv.reader(f)
        rows = list(reader)

    # Parse header info (first two lines)
    # Line 1: User,Tank ID,Analysis ID,Date,,,
    # Line 2: Marta Gomez-Chiarri,87836,283369,,,,
    values_line = rows[1] if len(rows) > 1 else []

    # Extract Tank ID and Analysis ID as separate columns
    tank_id = values_line[1].strip() if len(values_line) > 1 else ""
    analysis_id = values_line[2].strip() if len(values_line) > 2 else ""

    # Store with column names matching Hatchery_con format
    data["ATI Tank ID number"] = tank_id
    data["ATI Analysis ID Number"] = analysis_id

    # Initialize all elements with empty values
    for col in ELEMENT_COLUMNS:
        if col not in data:
            data[col] = ""

    # Parse element data (starting from row 5, after "Element,Symbol,Value,..." header)
    for row in rows[4:]:
        if len(row) >= 3:
            element_name = row[0].strip()
            raw_value = row[2].strip()  # Value column (index 2)

            # If value is empty, use 0.00
            if not raw_value:
                value = "0.00"
            else:
                # Convert European decimal format (comma to period)
                # The csv.reader already removed the quotes, so we just need to
                # replace comma with period for decimal conversion
                value = raw_value.replace(',', '.')

            # Map element name to column name
            if element_name in ELEMENT_MAP:
                col_name = ELEMENT_MAP[element_name]
                data[col_name] = value

    return data


def create_master_sheet(filepath):
    """Create a new master sheet with headers."""
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(ELEMENT_COLUMNS)
    print(f"Created new master sheet: {filepath}")


def append_to_master(master_path, data):
    """Append a data row to the master sheet."""
    # Check if file exists, if not create it
    if not os.path.exists(master_path):
        create_master_sheet(master_path)

    # Read existing data to check for duplicates
    existing_ids = set()
    with open(master_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if 'ATI Analysis ID Number' in row:
                existing_ids.add(row['ATI Analysis ID Number'])

    # Check if this analysis already exists
    if data.get('ATI Analysis ID Number') in existing_ids:
        print(f"Warning: ATI Analysis ID Number {data['ATI Analysis ID Number']} already exists in master sheet.")
        response = input("Do you want to add it anyway? (y/n): ").strip().lower()
        if response != 'y':
            print("Skipped.")
            return False

    # Append the new row
    with open(master_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        row = [data.get(col, "") for col in ELEMENT_COLUMNS]
        writer.writerow(row)

    return True


def move_uploaded_file(filepath, master_dir):
    """Move the uploaded CSV file to the master folder after processing."""
    try:
        # Get the filename
        filename = os.path.basename(filepath)
        source_path = os.path.abspath(filepath)
        dest_path = os.path.join(master_dir, filename)

        # Check if file is already in the master folder
        if os.path.abspath(os.path.dirname(filepath)) == os.path.abspath(master_dir):
            print(f"\nFile already in master folder: {filename}")
            return True

        # Check if file already exists in destination
        if os.path.exists(dest_path):
            # Add timestamp to make unique filename
            name, ext = os.path.splitext(filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{name}_{timestamp}{ext}"
            dest_path = os.path.join(master_dir, filename)

        # Move the file
        shutil.move(source_path, dest_path)
        print(f"\nMoved CSV file to master folder: {filename}")
        return True

    except Exception as e:
        print(f"\nNote: Could not move file to master folder: {e}")
        return False


def list_ati_files(directory="."):
    """List all ATI analysis CSV files in the directory.
    Handles various naming patterns like:
    - analysis-283369.csv
    - analysis-283369 - analysis-283369.csv
    - analysis-283369 (1).csv
    """
    # Get all CSV files that start with "analysis"
    all_files = glob.glob(os.path.join(directory, "analysis*.csv"))
    return sorted(all_files)


def get_master_path():
    """Get the full path to the default master sheet."""
    master_dir = get_master_directory()
    return os.path.join(master_dir, DEFAULT_MASTER_NAME)


def list_master_files():
    """List all potential master sheet files in the master directory."""
    master_dir = get_master_directory()
    all_csvs = glob.glob(os.path.join(master_dir, "*.csv"))
    master_files = [f for f in all_csvs if not os.path.basename(f).startswith("analysis")]
    return sorted(master_files)


def option_upload_ati():
    """Handle Option 1: Upload an ATI CSV."""
    print("\n--- Upload ATI CSV ---\n")

    # List available ATI files from current directory AND master directory
    master_dir = get_master_directory()
    ati_files = list_ati_files(".")
    if master_dir and os.path.abspath(master_dir) != os.path.abspath("."):
        ati_files.extend(list_ati_files(master_dir))
    # Remove duplicates by converting to absolute paths
    seen = set()
    unique_files = []
    for f in ati_files:
        abs_path = os.path.abspath(f)
        if abs_path not in seen:
            seen.add(abs_path)
            unique_files.append(f)
    ati_files = sorted(unique_files)

    if not ati_files:
        print("No ATI analysis files found (analysis*.csv)")
        print("Tip: You can drag and drop a file into this window.")
        filepath = input("Enter the full path to your ATI CSV file: ").strip()
    else:
        print("Available ATI files:")
        for i, f in enumerate(ati_files, 1):
            print(f"  {i}. {os.path.basename(f)}")
        print(f"  {len(ati_files) + 1}. Enter custom path (or drag file here)")

        choice = input("\nSelect a file (number or drag file): ").strip()
        try:
            choice_num = int(choice)
            if 1 <= choice_num <= len(ati_files):
                filepath = ati_files[choice_num - 1]
            else:
                filepath = input("Enter the full path to your ATI CSV file: ").strip()
        except ValueError:
            filepath = choice  # Assume they entered/dragged a path

    # Clean up the filepath - handle drag-and-drop escaped spaces and quotes
    filepath = filepath.strip().strip('"').strip("'")  # Remove surrounding quotes
    filepath = filepath.replace("\\ ", " ")  # Convert escaped spaces to regular spaces
    filepath = filepath.replace("\\", "")  # Remove any remaining backslashes

    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    # Parse the ATI file
    print(f"\nParsing: {os.path.basename(filepath)}...")
    try:
        data = parse_ati_csv(filepath)
        print(f"  ATI Tank ID number: {data['ATI Tank ID number']}")
        print(f"  ATI Analysis ID Number: {data['ATI Analysis ID Number']}")
        print(f"  Salinity: {data.get('Salinity', 'N/A')}")
    except Exception as e:
        print(f"Error parsing file: {e}")
        return

    # Use the configured master directory
    master_dir = get_master_directory()
    print(f"\n--- Master Sheet (in {master_dir}) ---")
    master_files = list_master_files()

    if master_files:
        print("Existing master sheets:")
        for i, f in enumerate(master_files, 1):
            print(f"  {i}. {os.path.basename(f)}")
        print(f"  {len(master_files) + 1}. Create new master sheet")

        choice = input("\nSelect master sheet (number): ").strip()
        try:
            choice_num = int(choice)
            if 1 <= choice_num <= len(master_files):
                master_path = master_files[choice_num - 1]
            else:
                name = input("Enter name for new master sheet (without .csv): ").strip()
                if not name:
                    name = "master_sheet"
                master_path = os.path.join(master_dir, f"{name}.csv")
        except ValueError:
            master_path = os.path.join(master_dir, DEFAULT_MASTER_NAME)
    else:
        print(f"No master sheets found. Will create: {DEFAULT_MASTER_NAME}")
        master_path = get_master_path()

    # Append to master
    print(f"\nAppending to: {os.path.basename(master_path)}...")
    if append_to_master(master_path, data):
        print("Success! Data added to master sheet.")
        print(f"\nMaster sheet location: {os.path.abspath(master_path)}")

        # Move the uploaded CSV to the master folder
        move_uploaded_file(filepath, master_dir)

        # Google Sheets integration prompt
        print("\n" + "-" * 50)
        sync_choice = input("Do you want to send this to a Google Sheet? (y/n): ").strip().lower()

        if sync_choice == 'y':
            if not GSPREAD_AVAILABLE:
                print("\nGoogle Sheets packages not available. Install manually with:")
                print("  pip install gspread google-auth")
            elif not get_google_credentials_path():
                print("\nGoogle Sheets not configured yet.")
                setup_choice = input("Would you like to set it up now? (y/n): ").strip().lower()
                if setup_choice == 'y':
                    if setup_google_sheets():
                        sync_to_google_sheets(data)
            else:
                sync_to_google_sheets(data)


def option_fix_master_columns():
    """Fix master.csv to use the new column names."""
    print("\n--- Fix Master Sheet Column Names ---\n")

    master_files = list_master_files()
    if not master_files:
        print("No master files found.")
        return

    print("This will update old column names to the new format:")
    print("  Tank_ID → ATI Tank ID number")
    print("  ATI_Analysis_ID → ATI Analysis ID Number")
    print()

    print("Select master file to fix:")
    for i, f in enumerate(master_files, 1):
        print(f"  {i}. {os.path.basename(f)}")

    choice = input("\nSelect file (number): ").strip()
    try:
        choice_num = int(choice)
        if 1 <= choice_num <= len(master_files):
            master_path = master_files[choice_num - 1]
        else:
            print("Invalid selection.")
            return
    except ValueError:
        print("Invalid input.")
        return

    # Read existing data
    with open(master_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        raw_data = list(reader)
        old_headers = reader.fieldnames

    if not raw_data:
        print("Master file is empty.")
        return

    print(f"\nCurrent columns: {old_headers[:5]}...")  # Show first 5

    # Check if migration is needed
    needs_migration = 'Tank_ID' in old_headers or 'ATI_Analysis_ID' in old_headers

    if not needs_migration:
        print("\nMaster file already uses the new column names. No changes needed.")
        return

    confirm = input("\nUpdate column names? (y/n): ").strip().lower()
    if confirm != 'y':
        print("Cancelled.")
        return

    # Normalize and rewrite
    normalized_data = [normalize_master_row(row) for row in raw_data]

    # Create backup
    backup_path = master_path + ".backup"
    shutil.copy(master_path, backup_path)
    print(f"Created backup: {os.path.basename(backup_path)}")

    # Write with new headers
    with open(master_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=ELEMENT_COLUMNS)
        writer.writeheader()
        for row in normalized_data:
            writer.writerow({col: row.get(col, '') for col in ELEMENT_COLUMNS})

    print(f"Updated {len(normalized_data)} rows with new column names.")
    print("Done!")


def option_access_master():
    """Handle Option 2: Access Master Sheet."""
    master_dir = get_master_directory()
    print("\n--- Access Master Sheet ---\n")
    print(f"Master directory: {master_dir}\n")

    master_files = list_master_files()

    if not master_files:
        print("No master sheets found.")
        create = input("Would you like to create one? (y/n): ").strip().lower()
        if create == 'y':
            name = input("Enter name for new master sheet (without .csv): ").strip()
            if not name:
                name = "master_sheet"
            master_path = os.path.join(master_dir, f"{name}.csv")
            create_master_sheet(master_path)
        return

    print("Available master sheets:")
    for i, f in enumerate(master_files, 1):
        # Count rows
        try:
            with open(f, 'r', encoding='utf-8') as file:
                row_count = sum(1 for _ in file) - 1  # Subtract header
        except:
            row_count = "?"
        print(f"  {i}. {os.path.basename(f)} ({row_count} records)")

    choice = input("\nSelect a master sheet to view (number): ").strip()
    try:
        choice_num = int(choice)
        if 1 <= choice_num <= len(master_files):
            master_path = master_files[choice_num - 1]
        else:
            print("Invalid selection.")
            return
    except ValueError:
        print("Invalid input.")
        return

    # Display master sheet summary
    print(f"\n--- {os.path.basename(master_path)} ---\n")
    with open(master_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("Master sheet is empty.")
        return

    print(f"Total records: {len(rows)}")
    print("\nRecent entries:")
    print("-" * 70)
    print(f"{'ATI Tank ID number':<20} {'ATI Analysis ID Number':<25} {'Salinity':<10}")
    print("-" * 70)

    for row in rows[-10:]:  # Show last 10
        tank_id = row.get('ATI Tank ID number', '')[:20]
        analysis_id = row.get('ATI Analysis ID Number', '')
        salinity = row.get('Salinity', '')
        print(f"{tank_id:<20} {analysis_id:<25} {salinity:<10}")

    print("-" * 60)
    print(f"\nFull path: {os.path.abspath(master_path)}")


def option_google_sheets():
    """Handle Option 3: Google Sheets Settings & Sync."""
    print("\n--- Google Sheets Integration ---\n")

    if not GSPREAD_AVAILABLE:
        print("Google Sheets packages not available. Install manually with:")
        print("  pip install gspread google-auth")
        return

    creds_path = get_google_credentials_path()
    spreadsheet_id = get_google_spreadsheet_id()

    print("Current Configuration:")
    print(f"  Credentials: {'Configured' if creds_path else 'Not configured'}")
    print(f"  Spreadsheet: {'Configured' if spreadsheet_id else 'Not configured'}")
    print()

    print("Options:")
    print("  1. Setup/Update credentials")
    print("  2. Change Google Spreadsheet")
    print("  3. Refresh Analyzed Tab (re-merge data)")
    print("  4. View tab structure info")
    print("  5. Back to main menu")

    choice = input("\nSelect option (1-5): ").strip()

    if choice == '1':
        setup_google_sheets()

    elif choice == '2':
        url_or_id = input("Enter Google Spreadsheet URL or ID: ").strip()
        if url_or_id:
            spreadsheet_id = extract_spreadsheet_id(url_or_id)
            set_google_spreadsheet_id(spreadsheet_id)
            print(f"Spreadsheet ID saved: {spreadsheet_id}")

    elif choice == '3':
        client = get_gspread_client()
        if not client:
            print("Please set up credentials first.")
            return

        spreadsheet_id = get_google_spreadsheet_id()
        if not spreadsheet_id:
            print("Please configure a Google Spreadsheet first.")
            return

        try:
            spreadsheet = client.open_by_key(spreadsheet_id)
            print(f"Connected to: {spreadsheet.title}")
            print("\nRefreshing Hatchery_Robbot_analyzed tab...")
            update_analyzed_tab(spreadsheet)
            print("Done!")
        except Exception as e:
            print(f"Error: {e}")

    elif choice == '4':
        print("\n" + "=" * 50)
        print("       Google Sheets Tab Structure")
        print("=" * 50)
        print()
        print(f"Tab 1: {TAB_HATCHERY_CON}")
        print("  - Your metadata tab (you maintain this)")
        print("  - Required columns (exact names):")
        print("      'Sample ID'")
        print("      'ATI Tank ID number'")
        print("      'ATI Analysis ID Number'")
        print("      'Run Quality' (0-3)")
        print("      'Water Types Submitted'")
        print()
        print(f"Tab 2: {TAB_ATI_REFORMAT}")
        print("  - Robbot writes cleaned ATI results here")
        print("  - Columns: 'ATI Tank ID number', 'ATI Analysis ID Number', + all elements")
        print("  - Unique key: 'ATI Analysis ID Number' (no duplicates)")
        print()
        print(f"Tab 3: {TAB_ANALYZED}")
        print("  - Auto-generated merged/analyzed tab")
        print("  - Joins Tab 2 + Tab 1 on 'ATI Tank ID number' or 'ATI Analysis ID Number'")
        print("  - Output columns: Sample ID, ATI Tank ID number, ATI Analysis ID Number,")
        print("                    Run Quality, Water Types Submitted, + all elements")
        print()
        print("Data Flow:")
        print("  1. You upload analysis-####.csv")
        print("  2. Robbot extracts Tank_ID + ATI_Analysis_ID + elements")
        print("  3. Robbot saves to local Master CSV")
        print("  4. Robbot writes to ATI_Reformat_Robbot tab")
        print("  5. Robbot looks up matching rows in Hatchery_con")
        print("  6. Robbot fills in Sample ID, Run Quality, Water Types Submitted")
        print("  7. Robbot outputs merged data to Hatchery_Robbot_analyzed")


def option_batch_import():
    """Scan folder for CSV files not yet in master and add them."""
    print("\n--- Batch Import CSVs to Master ---\n")

    master_dir = get_master_directory()
    print(f"Scanning folder: {master_dir}\n")

    # Get all ATI CSV files in the folder
    ati_files = list_ati_files(master_dir)

    if not ati_files:
        print("No ATI analysis files found (analysis*.csv)")
        return

    print(f"Found {len(ati_files)} ATI CSV files in folder.")

    # Get the master file
    master_files = list_master_files()
    if not master_files:
        print(f"\nNo master sheet found. Will create: {DEFAULT_MASTER_NAME}")
        master_path = get_master_path()
    elif len(master_files) == 1:
        master_path = master_files[0]
        print(f"Using master sheet: {os.path.basename(master_path)}")
    else:
        print("\nSelect master sheet:")
        for i, f in enumerate(master_files, 1):
            print(f"  {i}. {os.path.basename(f)}")
        choice = input("\nSelect (number): ").strip()
        try:
            choice_num = int(choice)
            if 1 <= choice_num <= len(master_files):
                master_path = master_files[choice_num - 1]
            else:
                print("Invalid selection.")
                return
        except ValueError:
            print("Invalid input.")
            return

    # Get existing Analysis IDs from master
    existing_ids = set()
    if os.path.exists(master_path):
        with open(master_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                aid = row.get('ATI Analysis ID Number', '').strip()
                if aid:
                    existing_ids.add(aid)

    print(f"\nMaster sheet has {len(existing_ids)} existing records.")

    # Check which files are not yet in master
    files_to_add = []
    already_in_master = []

    for filepath in ati_files:
        try:
            data = parse_ati_csv(filepath)
            analysis_id = data.get('ATI Analysis ID Number', '').strip()

            if analysis_id in existing_ids:
                already_in_master.append((filepath, analysis_id))
            else:
                files_to_add.append((filepath, data))
        except Exception as e:
            print(f"  Error parsing {os.path.basename(filepath)}: {e}")

    print(f"\nScan Results:")
    print(f"  Already in master: {len(already_in_master)}")
    print(f"  New files to add: {len(files_to_add)}")

    if not files_to_add:
        print("\nNo new files to import. Master is up to date!")
        return

    # Show files to be added
    print("\nFiles to import:")
    for filepath, data in files_to_add:
        print(f"  - {os.path.basename(filepath)} (ATI Analysis ID: {data.get('ATI Analysis ID Number', 'N/A')})")

    confirm = input(f"\nAdd {len(files_to_add)} files to master? (y/n): ").strip().lower()

    if confirm != 'y':
        print("Cancelled.")
        return

    # Add files to master
    added = 0
    for filepath, data in files_to_add:
        try:
            # Append to master (skip duplicate check since we already checked)
            if not os.path.exists(master_path):
                create_master_sheet(master_path)

            with open(master_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                row = [data.get(col, "") for col in ELEMENT_COLUMNS]
                writer.writerow(row)

            added += 1
            print(f"  Added: {os.path.basename(filepath)}")
        except Exception as e:
            print(f"  Error adding {os.path.basename(filepath)}: {e}")

    print(f"\nBatch import complete! Added {added} records to master.")

    # Ask about Google Sheets sync
    if added > 0 and GSPREAD_AVAILABLE and get_google_credentials_path():
        sync_choice = input("\nSync to Google Sheets now? (y/n): ").strip().lower()
        if sync_choice == 'y':
            # Read the newly added data and normalize
            with open(master_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                raw_data = list(reader)

            all_data = [normalize_master_row(row) for row in raw_data]

            client = get_gspread_client()
            if client:
                spreadsheet_id = get_google_spreadsheet_id()
                if spreadsheet_id:
                    try:
                        spreadsheet = client.open_by_key(spreadsheet_id)
                        print(f"\nConnected to: {spreadsheet.title}")

                        ati_headers = ELEMENT_COLUMNS
                        ati_sheet = get_or_create_worksheet(spreadsheet, TAB_ATI_REFORMAT, ati_headers)

                        # Get existing IDs in Google Sheet
                        try:
                            existing_data = ati_sheet.get_all_records()
                            gs_existing_ids = {str(row.get('ATI Analysis ID Number', '')).strip() for row in existing_data}
                        except:
                            gs_existing_ids = set()

                        # Filter to only new records
                        new_rows = []
                        for data in all_data:
                            aid = str(data.get('ATI Analysis ID Number', '')).strip()
                            if aid and aid not in gs_existing_ids:
                                row = [data.get(col, '') for col in ati_headers]
                                new_rows.append(row)

                        if new_rows:
                            if not gs_existing_ids:
                                ati_sheet.update('A1', [ati_headers])
                            ati_sheet.append_rows(new_rows)
                            print(f"  Added {len(new_rows)} records to Google Sheet.")

                        # Update analyzed tab
                        print(f"\nUpdating {TAB_ANALYZED}...")
                        update_analyzed_tab(spreadsheet)
                        print("Done!")

                    except Exception as e:
                        print(f"Error syncing to Google Sheets: {e}")


def normalize_master_row(row):
    """
    Normalize a row from master CSV to use the new column names.
    Handles both old (Tank_ID, ATI_Analysis_ID) and new (ATI Tank ID number, ATI Analysis ID Number) formats.
    """
    normalized = {}

    # Handle Tank ID - check both old and new column names
    tank_id = row.get('ATI Tank ID number', '') or row.get('Tank_ID', '') or row.get('Tank ID', '')
    normalized['ATI Tank ID number'] = str(tank_id).strip()

    # Handle Analysis ID - check both old and new column names
    analysis_id = row.get('ATI Analysis ID Number', '') or row.get('ATI_Analysis_ID', '') or row.get('Analysis_ID', '')
    normalized['ATI Analysis ID Number'] = str(analysis_id).strip()

    # Copy all element columns
    for col in ELEMENT_COLUMNS:
        if col not in ['ATI Tank ID number', 'ATI Analysis ID Number']:
            normalized[col] = row.get(col, '')

    return normalized


def option_bulk_sync():
    """Sync all data from Master CSV to Google Sheets (smart sync - no duplicates)."""
    print("\n--- Bulk Sync to Google Sheets ---\n")

    if not GSPREAD_AVAILABLE:
        print("Google Sheets packages not available. Install manually with:")
        print("  pip install gspread google-auth")
        return

    client = get_gspread_client()
    if not client:
        print("Please set up Google Sheets credentials first (Option 4).")
        return

    spreadsheet_id = get_google_spreadsheet_id()
    if not spreadsheet_id:
        url_or_id = input("Enter Google Spreadsheet URL or ID: ").strip()
        spreadsheet_id = extract_spreadsheet_id(url_or_id)
        set_google_spreadsheet_id(spreadsheet_id)

    # Get master file
    master_files = list_master_files()
    if not master_files:
        print("No master files found.")
        return

    print("Select master file to sync:")
    for i, f in enumerate(master_files, 1):
        print(f"  {i}. {os.path.basename(f)}")

    choice = input("\nSelect file (number): ").strip()
    try:
        choice_num = int(choice)
        if 1 <= choice_num <= len(master_files):
            master_path = master_files[choice_num - 1]
        else:
            print("Invalid selection.")
            return
    except ValueError:
        print("Invalid input.")
        return

    # Read all data from master and normalize column names
    with open(master_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        raw_data = list(reader)

    # Normalize all rows to use new column names
    all_data = [normalize_master_row(row) for row in raw_data]

    if not all_data:
        print("Master file is empty.")
        return

    print(f"\nFound {len(all_data)} records in master file.")

    # Show sample of IDs to verify data is being read correctly
    if all_data:
        sample = all_data[0]
        print(f"  Sample - Tank ID: {sample.get('ATI Tank ID number', 'MISSING')}, Analysis ID: {sample.get('ATI Analysis ID Number', 'MISSING')}")

    try:
        spreadsheet = client.open_by_key(spreadsheet_id)
        print(f"Connected to: {spreadsheet.title}")

        # Define headers for ATI results (Tank_ID, ATI_Analysis_ID + elements)
        ati_headers = ELEMENT_COLUMNS

        # Get or create ATI sheet
        ati_sheet = get_or_create_worksheet(spreadsheet, TAB_ATI_REFORMAT, ati_headers)

        # Get existing ATI Analysis ID Numbers from Google Sheet to avoid duplicates
        print(f"\nChecking existing records in {TAB_ATI_REFORMAT}...")
        try:
            existing_data = ati_sheet.get_all_records()
            existing_analysis_ids = {str(row.get('ATI Analysis ID Number', '')).strip() for row in existing_data}
            print(f"  Found {len(existing_analysis_ids)} existing records in Google Sheet.")
        except Exception:
            existing_analysis_ids = set()
            print("  Sheet is empty or new.")

        # Filter to only new records (not already in Google Sheet)
        new_records = []
        skipped = 0
        for data in all_data:
            analysis_id = str(data.get('ATI Analysis ID Number', '')).strip()

            # Skip if ATI Analysis ID Number already exists (unique identifier)
            if analysis_id in existing_analysis_ids:
                skipped += 1
                continue
            new_records.append(data)

        print(f"\nSync Summary:")
        print(f"  Already in Google Sheet: {skipped} (skipped)")
        print(f"  New records to add: {len(new_records)}")

        if not new_records:
            print("\nNo new records to sync. Google Sheet is up to date!")
            # Still update analyzed tab in case Hatchery_con changed
            print(f"\nRefreshing {TAB_ANALYZED}...")
            update_analyzed_tab(spreadsheet)
            print("Done!")
            return

        confirm = input(f"\nAdd {len(new_records)} new records? (y/n): ").strip().lower()

        if confirm != 'y':
            print("Cancelled.")
            return

        # Append only new records
        print(f"\nAdding to {TAB_ATI_REFORMAT}...")
        rows_to_add = []
        for data in new_records:
            row = [data.get(col, '') for col in ati_headers]
            rows_to_add.append(row)

        # If sheet is empty, add headers first
        if not existing_analysis_ids:
            ati_sheet.update('A1', [ati_headers])

        # Append new rows
        ati_sheet.append_rows(rows_to_add)
        print(f"  Added {len(new_records)} new records.")

        # Update analyzed tab
        print(f"\nUpdating {TAB_ANALYZED}...")
        update_analyzed_tab(spreadsheet)

        print("\nBulk sync complete!")
        print(f"  Total records now in Google Sheet: {len(existing_analysis_ids) + len(new_records)}")

    except Exception as e:
        print(f"Error: {e}")


def main():
    """Main program loop."""
    clear_screen()

    # Check if this is first time setup
    if get_master_directory() is None:
        first_time_setup()
        clear_screen()

    print_header()
    print("Hello! Welcome to Robbot. What would you like to do today?\n")

    while True:
        print("\nOptions:")
        print("  1. Upload an ATI.csv")
        print("  2. Access Master Sheet")
        print("  3. Batch Import (add all CSVs in folder to master)")
        print("  4. Fix Master Column Names (migrate old format)")
        print("  5. Google Sheets Settings")
        print("  6. Bulk Sync to Google Sheets")
        print("  7. Exit")

        choice = input("\nEnter your choice (1-7): ").strip()

        if choice == '1':
            option_upload_ati()
        elif choice == '2':
            option_access_master()
        elif choice == '3':
            option_batch_import()
        elif choice == '4':
            option_fix_master_columns()
        elif choice == '5':
            option_google_sheets()
        elif choice == '6':
            option_bulk_sync()
        elif choice == '7':
            print("\nGoodbye! Thank you for using Robbot.")
            break
        else:
            print("Invalid choice. Please enter 1-7.")

        input("\nPress Enter to continue...")
        clear_screen()
        print_header()


if __name__ == "__main__":
    main()

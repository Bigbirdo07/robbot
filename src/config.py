"""
Central configuration for Robbot.

This is the single source of truth for paths and the shared Google Sheet ID.
Colleagues never need to edit this — they just drop their service-account JSON
into ./credentials/ and the rest works automatically.
"""

import os

# -----------------------------------------------------------------------------
# Repo paths (portable — no hardcoded /Users/... here)
# -----------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Local runtime workspace (where generated/user files are stored).
# Defaults to ~/robbot so a fresh download can behave like a local app install.
ENV_HOME_VAR = "ROBBOT_HOME"
DEFAULT_HOME_DIR = os.path.join(os.path.expanduser("~"), "robbot")
HOME_DIR = os.path.abspath(os.environ.get(ENV_HOME_VAR, DEFAULT_HOME_DIR))

CREDENTIALS_DIR = os.path.join(HOME_DIR, "credentials")
REPORTS_DIR = os.path.join(HOME_DIR, "reports")
SAMPLES_DIR = os.path.join(HOME_DIR, "samples")
DATA_DIR = HOME_DIR  # master.csv lives in the local workspace

# -----------------------------------------------------------------------------
# Shared Google Sheet — all colleagues read/write the same sheet
# -----------------------------------------------------------------------------
SHARED_SPREADSHEET_ID = "1IU_axH5in3v1eA8wt1nRM6rXGfRgykDov6XQ8Dc9MKo"
SHARED_SPREADSHEET_URL = (
    f"https://docs.google.com/spreadsheets/d/{SHARED_SPREADSHEET_ID}"
)

# -----------------------------------------------------------------------------
# Credentials
# -----------------------------------------------------------------------------
# By convention, colleagues drop their shared service-account JSON here:
DEFAULT_CREDENTIALS_FILENAME = "credentials.json"
DEFAULT_CREDENTIALS_PATH = os.path.join(CREDENTIALS_DIR, DEFAULT_CREDENTIALS_FILENAME)

# Optional: override via env var (useful for hosted deployments)
ENV_CREDENTIALS_VAR = "ROBBOT_CREDENTIALS_PATH"


# -----------------------------------------------------------------------------
# Master sheet
# -----------------------------------------------------------------------------
DEFAULT_MASTER_FILENAME = "master.csv"
DEFAULT_MASTER_PATH = os.path.join(DATA_DIR, DEFAULT_MASTER_FILENAME)


# -----------------------------------------------------------------------------
# Google Sheet tab names
# -----------------------------------------------------------------------------
TAB_HATCHERY_CON = "Hatchery_con"
TAB_ATI_REFORMAT = "ATI_Reformat_Robbot"
TAB_ANALYZED = "Hatchery_Robbot_analyzed"

# -----------------------------------------------------------------------------
# Google API scopes
# -----------------------------------------------------------------------------
GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def get_credentials_path() -> str:
    """
    Resolve the path to the Google service-account JSON.

    Order of precedence:
    1. ROBBOT_CREDENTIALS_PATH environment variable (if set)
    2. ./credentials/credentials.json (the default — what colleagues should use)
    """
    env_path = os.environ.get(ENV_CREDENTIALS_VAR)
    if env_path:
        return env_path
    return DEFAULT_CREDENTIALS_PATH


def credentials_exist() -> bool:
    """True if the service-account JSON has been dropped in place."""
    return os.path.exists(get_credentials_path())


def ensure_dirs() -> None:
    """Make sure the runtime folders exist in ROBBOT_HOME."""
    os.makedirs(HOME_DIR, exist_ok=True)
    os.makedirs(CREDENTIALS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)

# 💧 Robbot

**Hatchery water-chemistry pipeline + crash-prediction ML, in a browser.**

Robbot turns a folder of ATI water-analysis CSVs into:

1. A clean **master sheet** in Google Sheets (shared across the team).
2. A **machine-learning report** that ranks which chemicals drive each Run Quality score (0/1/2/3) — with SHAP plots, feature importance, partial-dependence curves, and a presentation-ready HTML dashboard.

It runs as a local web app — open your browser, drag in CSVs, click *Run analysis*. Think of it like Power BI for tank chemistry.

---

## 🚀 Quick start (5 minutes)

### macOS / Linux

```bash
git clone https://github.com/Bigbirdo07/robbot.git
cd robbot
./setup.sh                       # one-time install (~3 min)
# Drop credentials.json into ./credentials/  (ask Alberto for the file)
./run.sh                          # opens the app in your browser
```

### Windows

1. Download or `git clone` the repo.
2. Double-click **`setup.bat`** and wait for it to finish.
3. Drop **`credentials.json`** into the **`credentials\`** folder (ask Alberto).
4. Double-click **`run.bat`** — your browser will open.

That's it. No terminal commands needed after install.

---

## 🧰 What you need

| Requirement | How to get it |
|---|---|
| **Python 3.10+** | macOS: `brew install python3`. Windows: [python.org/downloads](https://www.python.org/downloads/) (check **"Add Python to PATH"**). Linux: usually pre-installed. |
| **The shared `credentials.json`** | Ask Alberto. It's the same file for everyone. |
| **Edit access to the shared Google Sheet** | The service account already has it. You just need view access if you want to look at the raw sheet. |

---

## 🖥️ Using the app

The app has four tabs:

### 1. 📥 Upload
Drag in one or more `analysis-*.csv` files from ATI. Each one is parsed,
appended to your local `master.csv`, and pushed to the shared Google Sheet.
Duplicates (by Analysis ID) are automatically detected.

### 2. 📊 Master sheet
Live view of the joined `Hatchery_Robbot_analyzed` tab — the dataset the ML
model trains on. Includes a download button if you want a CSV copy.

There's also a **Sync local master.csv → Sheet** button that pushes everything
in your local CSV up to Google Sheets in one shot (useful for batch imports).

### 3. 🔬 Crash analysis
Pick a water-type slice and click **Run analysis**. The ML pipeline runs in
30 seconds to a couple minutes:

- Trains both Random Forest and XGBoost
- Picks the better model, computes SHAP values per Run Quality score
- Generates a self-contained HTML report (charts, top drivers, executive summary)
- Renders it inline + offers a download

### 4. ⚙️ Settings
Upload a fresh `credentials.json`, see the shared sheet ID, and check where
files live on your disk.

---

## 📂 Where things live

```
robbot/
├── app.py                    # Streamlit UI entry point
├── setup.sh / setup.bat       # one-time installer
├── run.sh / run.bat           # launches the app
├── requirements.txt           # Python dependencies
├── src/                       # engine code (don't edit)
│   ├── config.py              # paths + shared sheet ID
│   ├── ingest.py              # CSV parsing + Google Sheets sync
│   ├── analysis.py            # public API for ML pipeline
│   └── crash_engine.py        # ML internals (training, SHAP, report)
├── credentials/               # YOU drop credentials.json here (gitignored)
├── reports/                   # generated HTML reports (gitignored)
├── master.csv                 # local cache of all uploads (gitignored)
└── legacy/                    # old terminal scripts, kept as fallback
```

---

## ❓ Troubleshooting

| Problem | Solution |
|---|---|
| `command not found: python3` | Install Python 3.10+ from python.org or `brew install python3`. |
| Sidebar says "No Google credentials" | Drop `credentials.json` into `credentials/`. Reload the app. |
| `Error opening spreadsheet` | The service-account email needs view/edit access to the sheet. Ask Alberto. |
| `Fewer than 10 labeled samples` (in Analysis tab) | You need at least 10 rows with Run Quality filled in, and at least 2 different scores. |
| Browser doesn't auto-open | Visit [http://localhost:8501](http://localhost:8501) manually. |
| Want to start over | Delete the `.venv/` folder and re-run `setup.sh`. |

---

## 🔒 Security notes

- `credentials/credentials.json` is **gitignored** — it never leaves your machine.
- The shared sheet is read/write only via that service-account JSON. Treat it like a password.
- Don't post the JSON in Slack/email screenshots.

---

## 🛠️ For developers

- **Engine code** lives in `src/`. Both `ingest.py` (CSV+Sheets) and `analysis.py` (ML) expose clean, non-interactive functions.
- **The Streamlit UI** in `app.py` is a thin layer that calls those functions and renders results.
- **The legacy terminal scripts** (`legacy/robbot.py`, `legacy/crash_model.py`) still work if invoked directly, but they require the old `robbot_config.json` setup. Not recommended.
- **To change the shared sheet:** edit `SHARED_SPREADSHEET_ID` in `src/config.py`.

To run linter/type checker before committing:

```bash
source .venv/bin/activate
python -m py_compile app.py src/*.py
```

---

## 📜 License

Internal hatchery tooling. Not currently licensed for public reuse.

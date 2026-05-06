# Crash Model - Tank Crash Quality Predictor

A tool that analyzes your water chemistry data to figure out **what chemicals characterize each Run Quality score (0, 1, 2, and 3) separately**. It reads your data from Google Sheets (the same one Robbot uses), runs machine learning models, and tells you which chemicals matter most — and how they differ across each run quality level.

---

## What You Need Before Running

### 1. Robbot must already be set up
- You should have already run `robbot.py` at least once
- Google Sheets credentials must be configured (the `robbot_config.json` file)
- Your Google Sheet should have the **Hatchery_Robbot_analyzed** tab with data

### 2. Your Google Sheet needs these columns filled in

| Column | What it is | Who fills it |
|---|---|---|
| **Sample ID** | Your sample identifier | You (in Hatchery_con tab) |
| **Run Quality** | 0, 1, 2, or 3 (how good the run was) | You (in Hatchery_con tab) |
| **Water Types Submitted** | e.g., "Saltwater", "Freshwater" | You (in Hatchery_con tab) |
| Chemical columns (Salinity, Chloride, etc.) | ATI water test results | Robbot fills these automatically |

**Important:** The model needs **Run Quality** filled in for each sample. Samples without Run Quality are skipped. You need at least 10 samples with Run Quality, and at least 2 different Run Quality scores represented in your data.

### 3. Python virtual environment
The crash model uses a virtual environment (`.venv` folder) that has all the required software packages pre-installed.

---

## How to Run It (Step by Step)

### Step 1: Open Terminal
- On Mac: Press `Cmd + Space`, type **Terminal**, press Enter

### Step 2: Activate the virtual environment
Copy and paste this command, then press Enter:
```
source /Users/albertopaz/Downloads/Robbot/.venv/bin/activate
```
You should see `(.venv)` appear at the beginning of your terminal line. This means it worked.

### Step 3: Run the crash model
Copy and paste this command, then press Enter:
```
python3 /Users/albertopaz/Downloads/Robbot/crash_model.py
```

### Step 4: Wait for it to finish
The script will:
1. Connect to your Google Sheet
2. Download the data
3. Train the models (this may take 30 seconds to a couple minutes)
4. Save image files and print a summary in the terminal

### Step 5: View the results
Open the `/Users/albertopaz/Downloads/Robbot/` folder in Finder. You will see these new image files:

| File | What it shows |
|---|---|
| **crash_feature_importance.png** | Bar chart ranking the top 15 most important chemicals (overall, across all run quality scores) |
| **crash_shap_summary_rq0.png** | Dot plot showing what chemicals drive a Run Quality **0** result |
| **crash_shap_summary_rq1.png** | Dot plot showing what chemicals drive a Run Quality **1** result |
| **crash_shap_summary_rq2.png** | Dot plot showing what chemicals drive a Run Quality **2** result |
| **crash_shap_summary_rq3.png** | Dot plot showing what chemicals drive a Run Quality **3** result |
| **crash_correlation_heatmap.png** | Which top chemicals are related to each other |

> Only plots for Run Quality scores that exist in your data will be saved. If you have no Run Quality 0 samples, there will be no `_rq0.png` file.

The terminal will also print a text summary of the top 10 crash drivers with mean chemical values broken down by each Run Quality score.

---

## How to Read the Results

### Feature Importance Plot
- Longer bars = more important chemical
- Two colors show two different models (XGBoost and Random Forest)
- If both models agree a chemical is important, you can be more confident it really matters

### SHAP Summary Plots (one per Run Quality score)
- Each plot is specific to one Run Quality score (0, 1, 2, or 3)
- Each dot is one sample
- Dots to the **right** mean that chemical pushed the model **toward** predicting that Run Quality score
- Dots to the **left** mean that chemical pushed the model **away from** that score
- **Red dots** = high values of that chemical, **Blue dots** = low values
- Example: In `crash_shap_summary_rq1.png`, if red dots for "Chloride" are on the right, high Chloride is associated with Run Quality 1 specifically

### Correlation Heatmap
- Shows how the top chemicals relate to each other
- Numbers close to **+1** = these chemicals go up and down together
- Numbers close to **-1** = when one goes up, the other goes down
- Numbers close to **0** = no relationship

### Terminal Summary
For each top driver, you'll see the mean chemical value broken down by every Run Quality score in your data, plus an overall trend. For example:

```
  #1: Chloride  (higher values -> worse run quality)
       Run Quality 0  (n= 5):  mean = 480.123
       Run Quality 1  (n= 8):  mean = 390.456
       Run Quality 2  (n=12):  mean = 310.789
       Run Quality 3  (n= 6):  mean = 250.001
```

This tells you not just "Chloride matters" but exactly how Chloride levels differ across each run quality score.

---

## What the Model Does (Plain English)

1. **Gets your data** from the Google Sheet that Robbot manages
2. **Keeps all 4 Run Quality scores** (0, 1, 2, 3) as separate categories — no longer collapsed into just "good" or "bad"
3. **Removes unhelpful data**: trace elements that are zero in almost every sample (like Thallium, Germanium, etc.) are removed because they don't help predict anything
4. **Trains two models** (Random Forest and XGBoost) that learn patterns in the chemical data to predict which Run Quality score a sample belongs to
5. **Figures out which chemicals matter most** using a technique called SHAP (SHapley Additive exPlanations) — producing one breakdown per Run Quality score so you can see what makes a "1" different from a "2", for example
6. **Creates plots and a report** so you can see the results visually, per score

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `command not found: python3` | Install Python from python.org or `brew install python3` |
| `ERROR: robbot_config.json not found` | Run `robbot.py` first to set up Google Sheets |
| `ERROR: No data found` | Make sure Robbot has synced data to the Hatchery_Robbot_analyzed tab |
| `ERROR: Fewer than 10 labeled samples` | You need more samples with Run Quality filled in |
| `ERROR: Only one Run Quality score present` | You need at least 2 different Run Quality scores in your data |
| `ModuleNotFoundError` | Make sure you activated the venv first (Step 2 above) |
| `(.venv)` doesn't appear | The venv may need to be recreated. Run: `python3 -m venv /Users/albertopaz/Downloads/Robbot/.venv && source /Users/albertopaz/Downloads/Robbot/.venv/bin/activate && pip install pandas scikit-learn xgboost shap seaborn gspread google-auth matplotlib` |

---

## Note: Water Types Submitted and Its Role

> **The short version:** Water type is already included in the model. If culture water vs incoming water is driving run quality differences, the model will detect it — but results are not yet broken down *by* water type.

### How it works today

`Water Types Submitted` (e.g., "Culture Water", "Incoming Water") is automatically included as a predictor alongside all the chemistry columns. The model converts each water type category into its own on/off feature — for example `WaterType_Culture` = 1 or 0.

This means:
- If water type shows up high in `crash_feature_importance.png`, it means **which type of water was tested matters** for predicting run quality
- If it shows up in a SHAP summary plot (e.g., `crash_shap_summary_rq1.png`), it means water type is pushing samples toward or away from that specific run quality score

### What the model currently cannot tell you

The model treats water type as **one input among many**. It does not yet run separate analyses for culture water vs incoming water. So you cannot currently answer questions like:

- *"For culture water samples only — what chemistry drives run quality 1?"*
- *"Is chloride a problem in incoming water, culture water, or both?"*

### What a future improvement could look like

To answer those questions, the model would need to either:

1. **Filter by water type before running** — run the full analysis twice: once on culture water samples only, once on incoming water samples only, and compare the results
2. **Add a per-water-type breakdown to the terminal summary** — for each top chemical driver, show mean values split by both run quality score AND water type

**For now:** Keep filling in `Water Types Submitted` consistently and accurately for every sample. The more complete that column is, the more the model can learn from it — and the more useful a water-type breakdown will be once it is built.

---

## Re-running After Adding More Data

Every time you upload new ATI CSVs through Robbot and fill in Run Quality in the Google Sheet, you can re-run the crash model to get updated results. Just repeat Steps 1-3 above. The old plots will be overwritten with the new analysis.

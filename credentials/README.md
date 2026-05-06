# Credentials

Drop the shared Google service-account JSON here as **`credentials.json`**.

```
credentials/credentials.json
```

That file is **gitignored** — it will never be committed to GitHub.

## How to get the credentials file

Ask the project owner (Alberto) to share the service-account JSON with you
via Slack/Drive/email. The team uses **one shared file** so everyone reads
and writes the same Google Sheet.

## Verify it works

Once `credentials/credentials.json` exists, launch Robbot:

```bash
./run.sh        # macOS/Linux
run.bat         # Windows
```

The sidebar should show **"Google credentials loaded"** in green.

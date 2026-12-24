# AI Address Match Tester

## Features
- Load an Excel workbook (`.xlsx` or `.xls`).
- Connect to Google Sheets using a service account stored in Streamlit Secrets.
- Select a worksheet/tab and fetch or refresh its data.
- Choose the address column.
- Search with TinyBERT, MiniLM, BGE Base, or multilingual BGE reranker.
- Run multiple models and compare their top-ranked matches.
- Export ranked results to Excel with original source columns retained.
- CPU inference; no GPU required.

## Setup

```bash
python -m venv venv
# Windows:
venv\\Scripts\\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Google Sheets setup
1. Enable Google Sheets API and Google Drive API in your Google Cloud project.
2. Create/download a service-account JSON key.
3. Add the service account's `client_email` as a Viewer on the spreadsheet.
4. Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml`.
5. Put the real service-account values in `secrets.toml`.
6. Paste the Google Spreadsheet URL in the app and fetch the desired worksheet.

For Streamlit Community Cloud, paste the TOML contents into the app's Settings > Secrets.

## Security
- Keep `.streamlit/secrets.toml` private and out of version control.
- If a real private key was exposed publicly, revoke it and generate a replacement.
- This app requests read-only Google Sheets and Drive scopes.

## Notes
- Models download from Hugging Face on first use and are cached.
- Cross-encoder raw scores are not probabilities.
- Scores from different models are not directly comparable.
- Verify top-ranked matches against known labels to measure accuracy.

import io
import re
import time
from typing import Dict, List, Tuple

import gspread
import pandas as pd
import streamlit as st
import torch
from google.oauth2.service_account import Credentials
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Address Match Tester",
    page_icon="📍",
    layout="wide",
)

st.title("📍 AI Address Match Tester")
st.caption(
    "Automatically connects to Google Sheets, loads the selected worksheet, "
    "and ranks address matches with TinyBERT by default."
)

DEVICE = torch.device("cpu")
CPU_THREADS = 4
torch.set_num_threads(CPU_THREADS)

# The exact worksheet/tab name inside the spreadsheet configured in Secrets.
WORKSHEET_NAME = "Start From-67378- Offer No."

MODELS = {
    "TinyBERT - Fastest": "cross-encoder/ms-marco-TinyBERT-L2-v2",
    "MiniLM - Balanced": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "BGE Reranker - Base": "BAAI/bge-reranker-base",
    "BGE Reranker - Multilingual": "BAAI/bge-reranker-v2-m3",
}

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]


# ============================================================
# SESSION STATE
# ============================================================

def init_state():
    defaults = {
        "dataframe": None,
        "data_source_label": None,
        "last_results": {},
        "last_query": "",
        "sheet_loaded": False,
        "sheet_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model(model_id: str):
    """Download once and cache the tokenizer/model for this app process."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


# ============================================================
# GOOGLE SHEETS
# ============================================================

@st.cache_resource(show_spinner=False)
def get_google_client():
    if "gcp_service_account" not in st.secrets:
        raise RuntimeError(
            "Missing [gcp_service_account] in Streamlit Secrets. "
            "Add the service-account JSON fields before deploying."
        )

    credentials = Credentials.from_service_account_info(
        dict(st.secrets["gcp_service_account"]),
        scopes=SCOPES,
    )
    return gspread.authorize(credentials)


def get_sheet_url() -> str:
    url = str(st.secrets.get("sheet_url", "")).strip()
    if not url:
        raise RuntimeError(
            'Missing "sheet_url" in Streamlit Secrets. Add the Google '
            "Spreadsheet URL as sheet_url = \"https://docs.google.com/...\"."
        )
    return url


def fetch_google_sheet() -> pd.DataFrame:
    """Fetch the configured worksheet automatically; no manual tab selection."""
    client = get_google_client()
    spreadsheet = client.open_by_url(get_sheet_url())

    available_tabs = [ws.title for ws in spreadsheet.worksheets()]
    if WORKSHEET_NAME not in available_tabs:
        raise RuntimeError(
            f'Worksheet "{WORKSHEET_NAME}" was not found. '
            f"Available worksheet tabs: {', '.join(available_tabs)}"
        )

    worksheet = spreadsheet.worksheet(WORKSHEET_NAME)
    values = worksheet.get_all_values()

    if not values:
        raise ValueError("The selected worksheet is empty.")

    headers = [str(value).strip() for value in values[0]]
    if not any(headers):
        raise ValueError("The first row must contain column headers.")

    # Make duplicate and blank headers safe for pandas.
    safe_headers = []
    seen = {}
    for index, header in enumerate(headers):
        name = header or f"Unnamed_{index + 1}"
        count = seen.get(name, 0)
        seen[name] = count + 1
        if count:
            name = f"{name}_{count + 1}"
        safe_headers.append(name)

    normalized_rows = []
    for row in values[1:]:
        row = list(row)
        if len(row) < len(safe_headers):
            row.extend([""] * (len(safe_headers) - len(row)))
        normalized_rows.append(row[:len(safe_headers)])

    df = pd.DataFrame(normalized_rows, columns=safe_headers)
    df = df.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").fillna("")

    if df.empty:
        raise ValueError("The worksheet has headers but no data rows.")

    return df


def auto_load_sheet():
    """Load the worksheet on the first app run; cache data in session state."""
    if st.session_state.dataframe is not None:
        return

    with st.spinner(f'Connecting to Google Sheets and loading "{WORKSHEET_NAME}"...'):
        fetched = fetch_google_sheet()

    st.session_state.dataframe = fetched
    st.session_state.data_source_label = f"Google Sheets · {WORKSHEET_NAME}"
    st.session_state.sheet_loaded = True
    st.session_state.sheet_error = None


# ============================================================
# ADDRESS NORMALIZATION AND SCORING
# ============================================================

def clean_address(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).lower().strip()
    # Preserve house numbers, hyphens, sectors, and locality information.
    return re.sub(r"\s+", " ", text)


def calculate_scores(
    query: str,
    addresses: List[str],
    tokenizer,
    model,
    batch_size: int = 16,
    max_length: int = 256,
) -> List[float]:
    scores = []
    total = len(addresses)
    progress = st.progress(0.0, text="Scoring address candidates...")

    for start in range(0, total, batch_size):
        batch = addresses[start:start + batch_size]
        encoded = tokenizer(
            [query] * len(batch),
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(DEVICE) for key, value in encoded.items()}

        with torch.inference_mode():
            logits = model(**encoded).logits.reshape(-1)
            scores.extend(float(score) for score in logits.detach().cpu().tolist())

        done = min(start + len(batch), total)
        progress.progress(done / total, text=f"Scoring addresses: {done:,}/{total:,}")

    progress.empty()
    return scores


def run_model_search(
    df: pd.DataFrame,
    address_column: str,
    query: str,
    model_label: str,
    top_k: int,
    batch_size: int,
) -> Tuple[pd.DataFrame, float, int]:
    tokenizer, model = load_model(MODELS[model_label])

    work = df.copy()
    # Google Sheets row 1 contains headers, so first data row is row 2.
    work.insert(0, "Source Row", range(2, len(work) + 2))
    work["_normalized_address"] = work[address_column].apply(clean_address)

    valid = work[work["_normalized_address"] != ""].copy()
    if valid.empty:
        raise ValueError("The selected address column has no non-empty addresses.")

    started = time.perf_counter()
    scores = calculate_scores(
        query=clean_address(query),
        addresses=valid["_normalized_address"].tolist(),
        tokenizer=tokenizer,
        model=model,
        batch_size=batch_size,
    )
    elapsed = time.perf_counter() - started

    valid["Match Score"] = scores
    valid["Model"] = model_label
    valid = valid.sort_values(
        by="Match Score",
        ascending=False,
        kind="stable",
    ).head(top_k)

    valid.insert(0, "Rank", range(1, len(valid) + 1))
    valid = valid.drop(columns=["_normalized_address"], errors="ignore")
    return valid, elapsed, len(scores)


def highlight_best_rows(result_df: pd.DataFrame):
    """Highlight the three highest-ranked results in red."""
    def row_style(row):
        if int(row["Rank"]) <= min(3, len(result_df)):
            return [
                "background-color: #c62828; color: white; font-weight: 700;"
            ] * len(row)
        return [""] * len(row)

    return result_df.style.apply(row_style, axis=1).format(
        {"Match Score": "{:.4f}"}
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("⚙️ App settings")
    st.success("Data source: Google Sheets")
    st.write(f"**Worksheet:** {WORKSHEET_NAME}")
    st.write("**Default model:** TinyBERT - Fastest")
    st.caption(
        "The app uses read-only Google Sheets access. "
        "Model inference runs locally on the app server using CPU."
    )
    if st.button("🔄 Refresh Google Sheet", use_container_width=True):
        st.session_state.dataframe = None
        st.session_state.data_source_label = None
        st.session_state.last_results = {}
        st.session_state.sheet_loaded = False
        st.rerun()


# ============================================================
# AUTOMATIC STARTUP
# ============================================================

try:
    auto_load_sheet()
except Exception as exc:
    st.session_state.sheet_error = str(exc)

if st.session_state.sheet_error:
    st.error("Could not automatically load the Google Sheet.")
    st.code(st.session_state.sheet_error)
    st.info(
        "Check that Streamlit Secrets contains sheet_url and "
        "[gcp_service_account], and that the service-account email has "
        "Viewer access to the spreadsheet."
    )
    st.stop()

df = st.session_state.dataframe
if df is None or df.empty:
    st.warning("The Google worksheet contains no records.")
    st.stop()

df = df.copy()
df.columns = [str(column).strip() for column in df.columns]

st.success(
    f'Connected · Loaded **{len(df):,} records** from '
    f'**{WORKSHEET_NAME}**.'
)

# Warm the default model on app startup so the first search is ready to run.
with st.spinner("Preparing TinyBERT - Fastest (first startup downloads model weights)..."):
    try:
        load_model(MODELS["TinyBERT - Fastest"])
        st.success("TinyBERT is loaded and ready.")
    except Exception as exc:
        st.error(f"TinyBERT could not be loaded: {exc}")
        st.stop()


# ============================================================
# DATA OVERVIEW
# ============================================================

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total records", f"{len(df):,}")
metric2.metric("Total columns", f"{len(df.columns):,}")

address_candidates = [
    column for column in df.columns
    if "address" in str(column).lower()
]
metric3.metric("Possible address columns", len(address_candidates))

with st.expander("Preview loaded Google Sheet", expanded=False):
    st.dataframe(df.head(15), use_container_width=True, hide_index=True)


# ============================================================
# SEARCH WORKSPACE
# ============================================================

st.divider()
st.header("🔎 Find matching addresses")

if address_candidates:
    default_address_index = 0
    address_column_default = address_candidates[0]
else:
    address_column_default = df.columns[0]

left, right = st.columns([2, 3])

with left:
    address_column = st.selectbox(
        "Address column",
        options=list(df.columns),
        index=list(df.columns).index(address_column_default),
    )

with right:
    search_address = st.text_input(
        "Enter address to search",
        placeholder="Example: D-52, Prashant Vihar, New Delhi",
    )

model_col, top_col, batch_col = st.columns([2, 1, 1])

with model_col:
    selected_models = st.multiselect(
        "Transformer models",
        options=list(MODELS.keys()),
        default=["TinyBERT - Fastest"],
        help="TinyBERT is selected by default for fast CPU inference.",
    )

with top_col:
    top_k = st.selectbox("Top matches", [5, 10, 20, 50, 100], index=1)

with batch_col:
    batch_size = st.selectbox("CPU batch size", [4, 8, 16, 32], index=2)

search_clicked = st.button(
    "🚀 Find matching addresses",
    type="primary",
    use_container_width=True,
)

if search_clicked:
    if not search_address.strip():
        st.warning("Enter an address before searching.")
    elif not selected_models:
        st.warning("Select at least one transformer model.")
    else:
        model_results: Dict[str, pd.DataFrame] = {}
        summary_rows = []
        st.session_state.last_query = search_address.strip()

        for model_label in selected_models:
            st.subheader(f"Results · {model_label}")
            try:
                with st.spinner(f"Running {model_label}..."):
                    result_df, elapsed, scored_count = run_model_search(
                        df=df,
                        address_column=address_column,
                        query=search_address,
                        model_label=model_label,
                        top_k=top_k,
                        batch_size=batch_size,
                    )

                model_results[model_label] = result_df

                best_score = float(result_df["Match Score"].iloc[0])
                a, b, c = st.columns(3)
                a.metric("Best raw score", f"{best_score:.4f}")
                b.metric("Addresses scored", f"{scored_count:,}")
                c.metric("Scoring time", f"{elapsed:.2f} sec")

                st.dataframe(
                    highlight_best_rows(result_df),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Red rows mark the three highest-ranked matches. "
                    "Raw reranker scores are model-specific relevance scores, "
                    "not calibrated probabilities or guaranteed correctness."
                )

                summary_rows.append({
                    "Model": model_label,
                    "Top Match": str(result_df[address_column].iloc[0]),
                    "Top Score": best_score,
                    "Scoring Time (sec)": elapsed,
                    "Records Scored": scored_count,
                })

            except Exception as exc:
                st.error(f"{model_label} failed: {exc}")

        st.session_state.last_results = model_results

        if summary_rows:
            st.divider()
            st.subheader("📊 Model comparison")
            st.dataframe(
                pd.DataFrame(summary_rows),
                use_container_width=True,
                hide_index=True,
            )
            if len(summary_rows) > 1:
                st.info(
                    "Compare rankings within each model. Scores from different "
                    "models are not directly comparable."
                )


# ============================================================
# EXPORT RESULTS
# ============================================================

if st.session_state.last_results:
    st.divider()
    st.subheader("⬇️ Export matching results")

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for model_label, result_df in st.session_state.last_results.items():
            safe_sheet_name = re.sub(r"[\[\]:*?/\\]", "_", model_label)[:31]
            result_df.to_excel(writer, sheet_name=safe_sheet_name, index=False)

            # Apply red fill to the top three ranked rows in the exported workbook.
            from openpyxl.styles import Font, PatternFill

            ws = writer.sheets[safe_sheet_name]
            red_fill = PatternFill(
                fill_type="solid",
                fgColor="C62828",
            )
            white_font = Font(color="FFFFFF", bold=True)
            for row_num in range(2, min(4, ws.max_row) + 1):
                for cell in ws[row_num]:
                    cell.fill = red_fill
                    cell.font = white_font

        context = pd.DataFrame([{
            "Search Address": st.session_state.last_query,
            "Data Source": st.session_state.data_source_label,
            "Exported At": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        }])
        context.to_excel(writer, sheet_name="Search Info", index=False)

    st.download_button(
        "Download ranked matches (.xlsx)",
        data=output.getvalue(),
        file_name="address_matching_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

st.divider()
st.caption(
    "Address Match Tester · Google Sheets access is read-only. "
    "Original source columns are retained in the ranked results."
)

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
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Address Match Tester",
    page_icon="📍",
    layout="wide",
)

st.title("📍 AI Address Match Tester")
st.caption(
    "Find and compare matching addresses using CPU-friendly "
    "transformer rerankers. Supports Excel and Google Sheets."
)

DEVICE = torch.device("cpu")

# Keep CPU usage configurable and avoid oversubscribing small servers.
CPU_THREADS = 4
torch.set_num_threads(CPU_THREADS)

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
        "google_sheet_url": "",
        "google_worksheet": "",
        "last_results": {},
        "last_query": "",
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
    """Download/cache one tokenizer and sequence-classification model."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


# ============================================================
# GOOGLE SHEETS
# ============================================================

def get_service_account_info() -> dict:
    """Read the service-account JSON fields from Streamlit Secrets."""
    if "gcp_service_account" not in st.secrets:
        raise RuntimeError(
            "Google credentials are not configured. Add a "
            "[gcp_service_account] section to Streamlit Secrets."
        )
    return dict(st.secrets["gcp_service_account"])


@st.cache_resource(show_spinner=False)
def get_google_client():
    info = get_service_account_info()
    credentials = Credentials.from_service_account_info(
        info,
        scopes=SCOPES,
    )
    return gspread.authorize(credentials)


def get_spreadsheet_worksheets(sheet_url: str) -> List[str]:
    client = get_google_client()
    spreadsheet = client.open_by_url(sheet_url)
    return [worksheet.title for worksheet in spreadsheet.worksheets()]


def fetch_google_sheet(sheet_url: str, worksheet_name: str) -> pd.DataFrame:
    client = get_google_client()
    spreadsheet = client.open_by_url(sheet_url)
    worksheet = spreadsheet.worksheet(worksheet_name)

    # get_all_values avoids gspread's numeric/type inference surprises.
    values = worksheet.get_all_values()
    if not values:
        raise ValueError("The selected worksheet is empty.")

    headers = [str(value).strip() for value in values[0]]
    if not any(headers):
        raise ValueError("The first row must contain column headers.")

    # Make duplicate/blank headers safe for pandas.
    safe_headers = []
    seen = {}
    for index, header in enumerate(headers):
        name = header or f"Unnamed_{index + 1}"
        count = seen.get(name, 0)
        seen[name] = count + 1
        if count:
            name = f"{name}_{count + 1}"
        safe_headers.append(name)

    rows = values[1:]
    normalized_rows = []
    for row in rows:
        row = list(row)
        if len(row) < len(safe_headers):
            row.extend([""] * (len(safe_headers) - len(row)))
        normalized_rows.append(row[:len(safe_headers)])

    df = pd.DataFrame(normalized_rows, columns=safe_headers)
    # Drop completely blank rows but preserve original data values.
    df = df.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").fillna("")
    if df.empty:
        raise ValueError("The worksheet has headers but no data rows.")
    return df


# ============================================================
# DATA LOADING
# ============================================================

def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [str(column).strip() for column in result.columns]
    return result


def load_excel(uploaded_file) -> pd.DataFrame:
    df = pd.read_excel(uploaded_file)
    if df.empty:
        raise ValueError("The uploaded Excel file is empty.")
    return normalize_headers(df)


# ============================================================
# ADDRESS NORMALIZATION AND SCORING
# ============================================================

def clean_address(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).lower().strip()
    # Normalize whitespace only. Do not remove house numbers,
    # hyphens, sector identifiers, or locality information.
    text = re.sub(r"\s+", " ", text)
    return text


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
        queries = [query] * len(batch)

        encoded = tokenizer(
            queries,
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(DEVICE) for key, value in encoded.items()}

        with torch.inference_mode():
            logits = model(**encoded).logits.reshape(-1)
            batch_scores = logits.detach().cpu().tolist()

        scores.extend(float(score) for score in batch_scores)
        done = min(start + len(batch), total)
        progress.progress(
            done / total,
            text=f"Scoring addresses: {done:,}/{total:,}",
        )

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
    model_id = MODELS[model_label]
    tokenizer, model = load_model(model_id)

    work = df.copy()
    # Keep the source row number visible in results.
    work.insert(0, "Source Row", range(2, len(work) + 2))
    work["_normalized_address"] = work[address_column].apply(clean_address)

    valid = work[work["_normalized_address"] != ""].copy()
    if valid.empty:
        raise ValueError("The selected address column has no non-empty addresses.")

    start_time = time.perf_counter()
    scores = calculate_scores(
        query=clean_address(query),
        addresses=valid["_normalized_address"].tolist(),
        tokenizer=tokenizer,
        model=model,
        batch_size=batch_size,
    )
    elapsed = time.perf_counter() - start_time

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


# ============================================================
# SIDEBAR / DATA SOURCE
# ============================================================

with st.sidebar:
    st.header("⚙️ Data source")
    source_type = st.radio(
        "Choose database",
        ["Excel Upload", "Google Sheets"],
        help="Choose an Excel workbook or connect to a Google Spreadsheet.",
    )

    st.divider()
    st.caption("Models run locally on CPU. The first model load may take time because weights are downloaded and cached.")


# Clear old data when switching source type.
current_source = source_type
if st.session_state.get("_current_source") != current_source:
    st.session_state.dataframe = None
    st.session_state.data_source_label = None
    st.session_state.last_results = {}
    st.session_state["_current_source"] = current_source


if source_type == "Excel Upload":
    st.subheader("📄 Upload Excel database")
    uploaded_file = st.file_uploader(
        "Choose an Excel file",
        type=["xlsx", "xls"],
        key="excel_upload",
    )

    if uploaded_file is not None:
        try:
            # Reload only when the uploaded file changes.
            file_signature = (uploaded_file.name, uploaded_file.size)
            if st.session_state.get("_excel_signature") != file_signature:
                df_loaded = load_excel(uploaded_file)
                st.session_state.dataframe = df_loaded
                st.session_state.data_source_label = uploaded_file.name
                st.session_state["_excel_signature"] = file_signature
                st.session_state.last_results = {}
        except Exception as exc:
            st.error(f"Could not read Excel file: {exc}")

else:
    st.subheader("🔗 Connect Google Sheets")
    st.write(
        "Paste the Google Spreadsheet URL. The service account configured "
        "in Streamlit Secrets will access it in read-only mode."
    )

    sheet_url = st.secrets.get("sheet_url", "").strip()
    if not sheet_url:
        st.error("Google sheet URL is missing from streamlit secrets.")
        st.stop()
    st.success("Google Sheets URL loaded from streamlit Secrets.")

    if sheet_url != st.session_state.google_sheet_url:
        st.session_state.google_sheet_url = sheet_url
        st.session_state.google_worksheet = ""
        st.session_state.dataframe = None
        st.session_state.data_source_label = None
        st.session_state.last_results = {}

    if sheet_url.strip():
        try:
            with st.spinner("Connecting to Google Sheets..."):
                worksheet_names = get_spreadsheet_worksheets(sheet_url.strip())

            if not worksheet_names:
                st.warning("No worksheets were found in this spreadsheet.")
            else:
                default_index = (
                    worksheet_names.index(st.session_state.google_worksheet)
                    if st.session_state.google_worksheet in worksheet_names
                    else 0
                )
                selected_worksheet = st.selectbox(
                    "Select worksheet/tab",
                    worksheet_names,
                    index=default_index,
                )
                st.session_state.google_worksheet = selected_worksheet

                if st.button(
                    "Fetch / Refresh Google Sheet",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Fetching spreadsheet records..."):
                        fetched = fetch_google_sheet(
                            sheet_url.strip(),
                            selected_worksheet,
                        )
                    st.session_state.dataframe = fetched
                    st.session_state.data_source_label = (
                        f"Google Sheets · {selected_worksheet}"
                    )
                    st.session_state.last_results = {}
                    st.success(f"Fetched {len(fetched):,} rows successfully.")

                # Keep loaded sheet available across Streamlit reruns.
                if (
                    st.session_state.dataframe is not None
                    and st.session_state.data_source_label
                    == f"Google Sheets · {selected_worksheet}"
                ):
                    st.caption("Previously fetched data is loaded. Use Fetch / Refresh to retrieve the latest sheet values.")

        except Exception as exc:
            st.error(
                "Google Sheets connection failed. Check the URL, API enablement, "
                "service-account Secrets, and spreadsheet sharing permissions. "
                f"Details: {exc}"
            )


# ============================================================
# MAIN WORKSPACE
# ============================================================

df = st.session_state.dataframe

if df is None:
    st.info("Load an Excel file or fetch a Google Sheet to begin.")
    st.markdown(
        """
        **Example addresses you can test**
        - `D-52 Prashant Vihar Delhi`
        - `Boranada Jodhpur Rajasthan`
        - `H-19 South City-2 Gurgaon`
        - `Sec-105 Mohali Hills Emarr Mohali`
        """
    )
    st.stop()

df = normalize_headers(df)

if df.empty:
    st.warning("The loaded data contains no records.")
    st.stop()

st.success(
    f"Loaded **{len(df):,} records** from **{st.session_state.data_source_label}**."
)

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total records", f"{len(df):,}")
metric2.metric("Total columns", f"{len(df.columns):,}")
address_candidates = [
    column for column in df.columns
    if "address" in str(column).lower()
]
metric3.metric("Possible address columns", len(address_candidates))

with st.expander("Preview loaded data", expanded=False):
    st.dataframe(df.head(15), use_container_width=True, hide_index=True)


# ============================================================
# SEARCH CONTROLS
# ============================================================

st.divider()
st.header("🔎 Find matching addresses")

default_address_index = (
    list(df.columns).index(address_candidates[0])
    if address_candidates
    else 0
)

left, right = st.columns([2, 3])

with left:
    address_column = st.selectbox(
        "Address column",
        options=list(df.columns),
        index=default_address_index,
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
        default=["MiniLM - Balanced"],
        help="Select one model for normal use or multiple models to benchmark rankings.",
    )

with top_col:
    top_k = st.selectbox(
        "Top matches",
        options=[5, 10, 20, 50, 100],
        index=1,
    )

with batch_col:
    batch_size = st.selectbox(
        "CPU batch size",
        options=[4, 8, 16, 32],
        index=2,
    )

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
                with st.spinner(f"Loading and running {model_label}..."):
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
                    result_df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    "Raw reranker scores are model-specific relevance scores, "
                    "not calibrated probabilities or guaranteed correctness."
                )

                summary_rows.append(
                    {
                        "Model": model_label,
                        "Top Match": str(result_df[address_column].iloc[0]),
                        "Top Score": best_score,
                        "Scoring Time (sec)": elapsed,
                        "Records Scored": scored_count,
                    }
                )

            except Exception as exc:
                st.error(f"{model_label} failed: {exc}")

        st.session_state.last_results = model_results

        if summary_rows:
            st.divider()
            st.subheader("📊 Model comparison")
            summary_df = pd.DataFrame(summary_rows)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            if len(summary_rows) > 1:
                st.info(
                    "Compare the ranked addresses and verify the correct record manually. "
                    "A higher score from one model cannot be compared directly with "
                    "another model's score."
                )


# ============================================================
# EXPORT LAST SEARCH RESULTS
# ============================================================

if st.session_state.last_results:
    st.divider()
    st.subheader("⬇️ Export matching results")

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for model_label, result_df in st.session_state.last_results.items():
            safe_sheet_name = re.sub(r"[\[\]:*?/\\]", "_", model_label)[:31]
            result_df.to_excel(
                writer,
                sheet_name=safe_sheet_name,
                index=False,
            )

        # Include search context in a separate sheet.
        context = pd.DataFrame(
            [
                {
                    "Search Address": st.session_state.last_query,
                    "Data Source": st.session_state.data_source_label,
                    "Exported At": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            ]
        )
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

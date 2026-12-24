import io
import re
import time
from difflib import SequenceMatcher
from typing import List, Tuple

import gspread
import pandas as pd
import streamlit as st
import torch
from google.oauth2.service_account import Credentials
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from openpyxl.styles import Font, PatternFill


# ============================================================
# APP CONFIG
# ============================================================

st.set_page_config(page_title="AI Address Match Tester", page_icon="📍", layout="wide")
st.title("📍 AI Address Match Tester")
st.caption(
    "Hybrid address matching: house/plot number + sector + locality, "
    "with optional TinyBERT reranking."
)

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

WORKSHEET_NAME = "Start From-67378- Offer No."
MODEL_ID = "cross-encoder/ms-marco-TinyBERT-L2-v2"
SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]

st.session_state.setdefault("dataframe", None)
st.session_state.setdefault("last_results", None)
st.session_state.setdefault("last_query", "")


# ============================================================
# GOOGLE SHEETS
# ============================================================

@st.cache_resource(show_spinner=False)
def get_google_client():
    if "gcp_service_account" not in st.secrets:
        raise RuntimeError("Add [gcp_service_account] credentials to Streamlit Secrets.")
    credentials = Credentials.from_service_account_info(
        dict(st.secrets["gcp_service_account"]), scopes=SCOPES
    )
    return gspread.authorize(credentials)


def fetch_sheet() -> pd.DataFrame:
    url = str(st.secrets.get("sheet_url", "")).strip()
    if not url:
        raise RuntimeError('Add sheet_url = "YOUR_GOOGLE_SHEET_URL" to Streamlit Secrets.')

    spreadsheet = get_google_client().open_by_url(url)
    try:
        worksheet = spreadsheet.worksheet(WORKSHEET_NAME)
    except gspread.WorksheetNotFound:
        names = ", ".join(ws.title for ws in spreadsheet.worksheets())
        raise RuntimeError(f'Worksheet "{WORKSHEET_NAME}" not found. Available tabs: {names}')

    values = worksheet.get_all_values()
    if not values:
        raise ValueError("The worksheet is empty.")

    headers = [str(x).strip() or f"Unnamed_{i+1}" for i, x in enumerate(values[0])]
    seen, unique_headers = {}, []
    for header in headers:
        count = seen.get(header, 0)
        seen[header] = count + 1
        unique_headers.append(f"{header}_{count+1}" if count else header)

    rows = []
    for row in values[1:]:
        row = list(row) + [""] * max(0, len(headers) - len(row))
        rows.append(row[:len(headers)])

    df = pd.DataFrame(rows, columns=unique_headers)
    df = df.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").fillna("")
    if df.empty:
        raise ValueError("The worksheet has headers but no data rows.")
    return df


@st.cache_resource(show_spinner=False)
def load_tinybert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def load_data(force=False):
    if force:
        st.session_state.dataframe = None
        st.session_state.last_results = None
    if st.session_state.dataframe is None:
        with st.spinner(f'Connecting to Google Sheets · {WORKSHEET_NAME}...'):
            st.session_state.dataframe = fetch_sheet()
    return st.session_state.dataframe


# ============================================================
# ADDRESS PARSING / HYBRID MATCHING
# ============================================================

def norm(value) -> str:
    value = "" if value is None else str(value)
    value = value.lower().strip()
    value = value.replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def compact(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def extract_sector(text: str):
    match = re.search(r"\b(?:sector|sec)\s*[-:#]?\s*(\d+[a-z]?)\b", text, re.I)
    return match.group(1).lower() if match else None


def extract_house(text: str):
    """Extract plot/house token before sector; A-254, A254 and 254 are supported."""
    normalized = norm(text)
    sector_match = re.search(r"\b(?:sector|sec)\s*[-:#]?\s*\d+[a-z]?\b", normalized)
    prefix = normalized[:sector_match.start()] if sector_match else normalized
    prefix = re.sub(r"^(?:house\s+no|h\s+no|plot\s+no|flat\s+no|no)\s+", "", prefix)
    match = re.match(r"^\s*([a-z]{0,3})\s*(\d+[a-z]?)\b", prefix)
    if match:
        return (match.group(1) + match.group(2)).lower()
    tokens = re.findall(r"\b[a-z]{0,3}\d+[a-z]?\b", prefix)
    return tokens[0] if tokens else None


def house_similarity(q_house, c_house) -> float:
    if not q_house or not c_house:
        return 0.0
    q, c = compact(q_house), compact(c_house)
    if q == c:
        return 1.0
    q_num = re.sub(r"\D", "", q)
    c_num = re.sub(r"\D", "", c)
    if q_num and q_num == c_num:
        return 0.82
    return SequenceMatcher(None, q, c).ratio()


def normalize_mobile(value) -> str:
    """Keep digits only; compare Indian numbers by their last 10 digits."""
    digits = re.sub(r"\D", "", "" if value is None else str(value))
    if len(digits) >= 10:
        return digits[-10:]
    return digits


def component_score(query: str, candidate: str):
    qn, cn = norm(query), norm(candidate)
    q_house, c_house = extract_house(query), extract_house(candidate)
    q_sector, c_sector = extract_sector(query), extract_sector(candidate)
    house_sim = house_similarity(q_house, c_house)
    sector_sim = 1.0 if q_sector and c_sector and q_sector == c_sector else 0.0
    q_words, c_words = set(qn.split()), set(cn.split())
    locality_words = {"noida", "gurgaon", "gurugram", "delhi", "greater", "mohali"}
    q_locality = q_words & locality_words
    locality_sim = 1.0 if q_locality and q_locality.issubset(c_words) else 0.0
    sector_conflict = bool(q_sector and c_sector and q_sector != c_sector)
    score = 60.0 * house_sim + 30.0 * sector_sim + 10.0 * locality_sim
    if sector_conflict:
        score -= 25.0
    if q_house and not c_house:
        score -= 12.0
    if not q_house and not q_sector:
        overlap = len(q_words & c_words) / max(1, len(q_words))
        score = max(score, overlap * 65.0)
    return max(0.0, min(100.0, score)), q_house, c_house, q_sector, c_sector


def build_hybrid_candidates(df, address_column, query, mobile_column=None,
                            mobile_query="", batch_size=500):
    """Scan address and mobile fields together; exact mobile hits always rank first."""
    progress = st.progress(0.0, text="Scanning address and mobile fields...")
    live = st.empty()
    records = []
    total = len(df)
    query_mobile = normalize_mobile(mobile_query)

    for start in range(0, total, batch_size):
        batch = df.iloc[start:start + batch_size]
        for offset, (_, row) in enumerate(batch.iterrows()):
            address = str(row.get(address_column, "")) if address_column else ""
            if query.strip() and address_column:
                score, qh, ch, qs, cs = component_score(query, address)
            else:
                score, qh, ch, qs, cs = 0.0, None, None, None, None

            record = row.to_dict()
            row_mobile = normalize_mobile(row.get(mobile_column, "")) if mobile_column else ""
            mobile_exact = bool(query_mobile and row_mobile and row_mobile == query_mobile)
            record.update({
                "Source Row": start + offset + 2,
                "Address Match Score": round(score, 2),
                "House Match": "Exact" if qh and ch and compact(qh) == compact(ch)
                               else ("Number similar" if qh and ch and re.sub(r"\D", "", compact(qh)) == re.sub(r"\D", "", compact(ch)) else "Partial/No match"),
                "Query House": qh or "",
                "Record House": ch or "",
                "Query Sector": qs or "",
                "Record Sector": cs or "",
                "Mobile Match": "EXACT MATCH" if mobile_exact else ("No match" if query_mobile else "Not searched"),
                "Mobile Exact": int(mobile_exact),
                "Normalized Mobile": row_mobile,
            })
            records.append(record)

        done = min(start + len(batch), total)
        progress.progress(done / total, text=f"Checking both fields: {done:,}/{total:,}")
        current = pd.DataFrame(records).sort_values(
            ["Mobile Exact", "Address Match Score"], ascending=[False, False], kind="stable"
        ).head(1)
        if not current.empty:
            best = current.iloc[0]
            mobile_note = " · **Exact mobile match**" if best["Mobile Exact"] else ""
            live.markdown(
                f"**LIVE BEST MATCH · {done:,}/{total:,} records checked**  \n"
                f"**{best.get(address_column, '') if address_column else 'Mobile match'}**  \n"
                f"Address score: **{best['Address Match Score']:.1f}/100** · "
                f"Source row: **{best['Source Row']}**{mobile_note}"
            )

    progress.empty()
    live.empty()
    result = pd.DataFrame(records).sort_values(
        ["Mobile Exact", "Address Match Score"], ascending=[False, False], kind="stable"
    )
    return result.reset_index(drop=True)

def rerank_with_tinybert(candidates: pd.DataFrame, address_column: str, query: str,
                          rerank_count: int, batch_size: int = 32):
    """Use TinyBERT only on a small shortlist; structured address score remains dominant."""
    tokenizer, model = load_tinybert()
    work = candidates.head(rerank_count).copy()
    texts = work[address_column].astype(str).tolist()
    scores = []
    progress = st.progress(0.0, text="TinyBERT reranking shortlist...")

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(
            [query] * len(batch), batch, padding=True, truncation=True,
            max_length=128, return_tensors="pt"
        )
        with torch.inference_mode():
            logits = model(**{k: v.to(DEVICE) for k, v in encoded.items()}).logits.reshape(-1)
        scores.extend(logits.cpu().tolist())
        progress.progress(min(start + len(batch), len(texts)) / max(1, len(texts)),
                          text=f"TinyBERT reranking: {min(start+len(batch),len(texts)):,}/{len(texts):,}")

    progress.empty()
    work["TinyBERT Raw Score"] = scores

    # Normalize only within this query's shortlist. Do not display as probability.
    low, high = min(scores), max(scores)
    if high > low:
        work["TinyBERT Relative Score"] = [
            (s - low) / (high - low) * 100.0 for s in scores
        ]
    else:
        work["TinyBERT Relative Score"] = 50.0

    # Address structure dominates; model is a modest tie-breaker.
    work["Final Match Score"] = (
        0.85 * work["Address Match Score"] +
        0.15 * work["TinyBERT Relative Score"]
    ).round(2)

    return work.sort_values(
        ["Mobile Exact", "Final Match Score"], ascending=[False, False], kind="stable"
    )


def style_results(df):
    def styles(row):
        rank = int(row["Rank"])
        if rank == 1:
            color = "background-color:#b71c1c;color:white;font-weight:700;"
        elif rank <= 3:
            color = "background-color:#ef9a9a;color:#300;font-weight:700;"
        else:
            color = ""
        return [color] * len(row)
    return df.style.apply(styles, axis=1)


# ============================================================
# SIDEBAR / STARTUP
# ============================================================

with st.sidebar:
    st.header("⚙️ App settings")
    st.write("**Data source:** Google Sheets")
    st.write(f"**Worksheet:** {WORKSHEET_NAME}")
    st.write("**Default model:** TinyBERT · shortlist reranking")
    if st.button("🔄 Refresh Google Sheet", use_container_width=True):
        load_data(force=True)
        st.rerun()
    st.caption("Read-only Google Sheets connection. Address matching runs locally on CPU.")

try:
    df = load_data()
except Exception as exc:
    st.error(f"Google Sheets connection failed: {exc}")
    st.info("Check sheet_url, service-account credentials, and spreadsheet sharing.")
    st.stop()

df.columns = [str(c).strip() for c in df.columns]
st.success(f"Connected · Loaded **{len(df):,} records** from **{WORKSHEET_NAME}**.")

address_cols = [c for c in df.columns if "address" in c.lower()]
if not address_cols:
    st.error("No column containing 'address' was found. Please check the worksheet headers.")
    st.stop()

mobile_cols = [
    c for c in df.columns
    if any(term in c.lower().replace("_", " ") for term in
           ["mobile", "mob no", "mob.", "phone", "contact no", "contact number"])
]

try:
    with st.spinner("Loading TinyBERT for optional shortlist reranking..."):
        load_tinybert()
    st.caption("TinyBERT loaded and ready.")
except Exception as exc:
    st.warning(f"TinyBERT unavailable; hybrid address matching will still work. Details: {exc}")

m1, m2, m3 = st.columns(3)
m1.metric("Total records", f"{len(df):,}")
m2.metric("Total columns", f"{len(df.columns):,}")
m3.metric("Mobile columns detected", len(mobile_cols))

with st.expander("Preview Google Sheet", expanded=False):
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)

st.divider()
st.header("🔎 Address + mobile search")
st.caption("Address and mobile are checked together. An exact mobile-number match is always placed above address-only matches.")
col_a, col_m = st.columns(2)
with col_a:
    address_column = st.selectbox("Address column", address_cols)
    query = st.text_input("Address (optional if mobile is entered)", placeholder="e.g. A254 Sector 43 Noida")
with col_m:
    mobile_column = st.selectbox(
        "Mobile number column (optional)", ["— Do not use mobile —"] + mobile_cols,
        index=1 if mobile_cols else 0
    )
    mobile_query = st.text_input("Mobile number (optional)", placeholder="e.g. 9414502820")

c1, c2, c3 = st.columns([1, 1, 2])
with c1:
    top_k = st.selectbox("Results to display", [5, 10, 20, 50, 100], index=2)
with c2:
    rerank_count = st.selectbox("TinyBERT shortlist", [0, 25, 50, 100, 200], index=2)
with c3:
    st.caption("TinyBERT only refines address candidates. Exact mobile matches remain at the top. Set shortlist to 0 for fastest matching.")

if st.button("🚀 Find best match", type="primary", use_container_width=True):
    selected_mobile_column = None if mobile_column == "— Do not use mobile —" else mobile_column
    if not query.strip() and not mobile_query.strip():
        st.warning("Enter an address, a mobile number, or both.")
    elif mobile_query.strip() and not selected_mobile_column:
        st.warning("Select the mobile-number column to search the entered mobile number.")
    else:
        started = time.perf_counter()
        st.session_state.last_query = query.strip()
        candidates = build_hybrid_candidates(
            df, address_column, query.strip(), selected_mobile_column, mobile_query.strip()
        )

        if rerank_count > 0 and query.strip():
            try:
                with st.spinner("Refining address candidates with TinyBERT..."):
                    final = rerank_with_tinybert(
                        candidates, address_column, query.strip(), rerank_count
                    )
            except Exception as exc:
                st.warning(f"TinyBERT reranking skipped: {exc}")
                final = candidates.head(max(top_k, 200)).copy()
                final["Final Match Score"] = final["Address Match Score"]
                final["TinyBERT Raw Score"] = None
        else:
            final = candidates.head(max(top_k, 200)).copy()
            final["Final Match Score"] = final["Address Match Score"]
            final["TinyBERT Raw Score"] = None

        # Reassert exact mobile priority after every optional reranking step.
        final = final.sort_values(
            ["Mobile Exact", "Final Match Score"], ascending=[False, False], kind="stable"
        ).head(top_k).copy()
        final.insert(0, "Rank", range(1, len(final) + 1))
        final["Final Match Score"] = final["Final Match Score"].round(2)
        st.session_state.last_results = final
        elapsed = time.perf_counter() - started

        if not final.empty:
            best = final.iloc[0]
            if int(best["Mobile Exact"]) == 1:
                st.success(f"📱 EXACT MOBILE MATCH: {best.get(selected_mobile_column, '')} · {best.get(address_column, '')}")
            else:
                st.success(f"🏆 BEST ADDRESS MATCH: {best.get(address_column, '')}")
            st.caption(
                f"Address score: {best['Address Match Score']:.2f}/100 · "
                f"Mobile: {best['Mobile Match']} · Source row: {best['Source Row']}"
            )
            x, y, z = st.columns(3)
            x.metric("Exact mobile matches", int(final["Mobile Exact"].sum()))
            y.metric("Records checked", f"{len(df):,}")
            z.metric("Total search time", f"{elapsed:.2f} sec")

            display_cols = [
                "Rank", "Source Row", address_column, selected_mobile_column,
                "Mobile Match", "Address Match Score", "House Match",
                "Query House", "Record House", "Query Sector", "Record Sector",
                "Final Match Score", "TinyBERT Raw Score",
            ]
            display_cols = [c for c in display_cols if c and c in final.columns]
            st.subheader("Ranked matches")
            st.dataframe(style_results(final[display_cols]), use_container_width=True, hide_index=True)
            st.caption(
                "Exact mobile matches are ranked first. Remaining rows are ranked by structured address similarity; "
                "TinyBERT is only a secondary address reranker. Scores are ranking aids, not probabilities."
            )


# ============================================================
# EXPORT
# ============================================================

if st.session_state.last_results is not None:
    st.divider()
    st.subheader("⬇️ Export results")
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        st.session_state.last_results.to_excel(writer, index=False, sheet_name="Matches")
        ws = writer.sheets["Matches"]
        red = PatternFill(fill_type="solid", fgColor="B71C1C")
        pale = PatternFill(fill_type="solid", fgColor="EF9A9A")
        white = Font(color="FFFFFF", bold=True)
        dark = Font(color="300000", bold=True)
        for row_num in range(2, min(4, ws.max_row) + 1):
            fill, font = (red, white) if row_num == 2 else (pale, dark)
            for cell in ws[row_num]:
                cell.fill = fill
                cell.font = font

    st.download_button(
        "Download matches (.xlsx)",
        data=output.getvalue(),
        file_name="address_match_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

st.divider()
st.caption("AI Address Match Tester · Google Sheets access is read-only.")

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

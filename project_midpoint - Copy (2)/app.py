#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import threading
from collections import defaultdict
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# =================== CONFIG ===================
DEFAULT_CSV = os.getenv("CSV_PATH", "groceries - groceries.csv")
DEFAULT_MIN_SUPPORT = float(os.getenv("MIN_SUPPORT", "0.01"))
DEFAULT_MIN_CONF = float(os.getenv("MIN_CONFIDENCE", "0.20"))
DEFAULT_MIN_LIFT = float(os.getenv("MIN_LIFT", "1.0"))
IMAGE_BASE = os.getenv("IMAGE_BASE", "").rstrip("/")  # optional CDN/Cloud Storage

# =================== APP ======================
app = FastAPI(title="Market Basket Recommender", version="1.0.0")

# You won't need CORS since we serve frontend + API together, but harmless to keep for dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve ./static as the website root
app.mount("/static", StaticFiles(directory="static"), name="static")

# ============== GLOBAL STATE ==================
_lock = threading.Lock()
RULES_DF: Optional[pd.DataFrame] = None
ALL_ITEMS: List[str] = []
CURRENT_MIN_SUPPORT = DEFAULT_MIN_SUPPORT
CURRENT_MIN_CONF = DEFAULT_MIN_CONF
CURRENT_MIN_LIFT = DEFAULT_MIN_LIFT
CURRENT_DATASET = DEFAULT_CSV

# ============== CORE LOGIC ====================
def load_transactions_csv(path: str, basket_size_col="Item(s)"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)

    # keep only item columns (drop Item(s))
    keep_cols = [c for c in df.columns if str(c).strip().lower() != basket_size_col.lower()]
    df = df[keep_cols]

    def row_to_items(row):
        items = []
        for v in row:
            if pd.isna(v):
                continue
            s = str(v).strip()
            if s:
                items.append(s.lower())
        return items

    return df.apply(row_to_items, axis=1).tolist()

def mine_rules(transactions, min_support=0.01, min_confidence=0.20, min_lift=1.0):
    te = TransactionEncoder()
    onehot = te.fit(transactions).transform(transactions)
    df_bin = pd.DataFrame(onehot, columns=[c.lower() for c in te.columns_])

    freq = apriori(df_bin, min_support=min_support, use_colnames=True, low_memory=True)
    if freq.empty:
        return pd.DataFrame(), df_bin.columns.tolist()

    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift].reset_index(drop=True)

    def fs_to_tuple(fs): return tuple(sorted(fs))
    rules["antecedents"] = rules["antecedents"].apply(fs_to_tuple)
    rules["consequents"] = rules["consequents"].apply(fs_to_tuple)
    return rules, df_bin.columns.tolist()

def recommend_from_product(rules_df: pd.DataFrame, product: str, top_k=10):
    p = product.lower().strip()
    if rules_df is None or rules_df.empty:
        return []
    sub = rules_df[rules_df["antecedents"].apply(lambda ants: p in ants)]
    agg = defaultdict(lambda: {"confidence": 0.0, "lift": 0.0, "support": 0.0})
    for _, r in sub.iterrows():
        for c in r["consequents"]:
            if c == p:
                continue
            agg[c]["confidence"] = max(agg[c]["confidence"], float(r["confidence"]))
            agg[c]["lift"]       = max(agg[c]["lift"], float(r["lift"]))
            agg[c]["support"]    = max(agg[c]["support"], float(r["support"]))
    rows = [{"name": k, **v} for k, v in agg.items()]
    rows.sort(key=lambda x: (x["lift"], x["confidence"]), reverse=True)
    return rows[:top_k]

def recommend_from_basket(rules_df: pd.DataFrame, basket_items: List[str], top_k=10):
    want = [s.lower().strip() for s in basket_items if s.strip()]
    if rules_df is None or rules_df.empty or not want:
        return []
    def ants_has_all(ants):
        s = set(ants)
        return all(i in s for i in want)
    sub = rules_df[rules_df["antecedents"].apply(ants_has_all)]
    agg = defaultdict(lambda: {"confidence": 0.0, "lift": 0.0, "support": 0.0})
    for _, r in sub.iterrows():
        for c in r["consequents"]:
            if c in want:
                continue
            agg[c]["confidence"] = max(agg[c]["confidence"], float(r["confidence"]))
            agg[c]["lift"]       = max(agg[c]["lift"], float(r["lift"]))
            agg[c]["support"]    = max(agg[c]["support"], float(r["support"]))
    rows = [{"name": k, **v} for k, v in agg.items()]
    rows.sort(key=lambda x: (x["lift"], x["confidence"]), reverse=True)
    return rows[:top_k]

def to_image_url(name: str) -> str:
    if not IMAGE_BASE:
        return ""
    slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in name.lower()).strip("-")
    return f"{IMAGE_BASE}/{slug}.jpg"

def _load_or_reload(csv_path: str, min_support: float, min_confidence: float, min_lift: float):
    global RULES_DF, ALL_ITEMS, CURRENT_MIN_SUPPORT, CURRENT_MIN_CONF, CURRENT_MIN_LIFT, CURRENT_DATASET
    tx = load_transactions_csv(csv_path)
    rules_df, items = mine_rules(tx, min_support=min_support, min_confidence=min_confidence, min_lift=min_lift)
    if rules_df.empty:
        raise RuntimeError("No rules mined: try lowering MIN_SUPPORT or MIN_CONFIDENCE.")
    RULES_DF = rules_df
    ALL_ITEMS = list(items)
    CURRENT_MIN_SUPPORT = min_support
    CURRENT_MIN_CONF = min_confidence
    CURRENT_MIN_LIFT = min_lift
    CURRENT_DATASET = csv_path

@app.on_event("startup")
def on_startup():
    with _lock:
        _load_or_reload(DEFAULT_CSV, DEFAULT_MIN_SUPPORT, DEFAULT_MIN_CONF, DEFAULT_MIN_LIFT)

# ================== API ENDPOINTS =====================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "dataset": CURRENT_DATASET,
        "items": len(ALL_ITEMS),
        "rules": 0 if RULES_DF is None else int(len(RULES_DF)),
        "min_support": CURRENT_MIN_SUPPORT,
        "min_confidence": CURRENT_MIN_CONF,
        "min_lift": CURRENT_MIN_LIFT,
    }

@app.get("/items")
def items(q: Optional[str] = Query(None, description="Optional substring filter")):
    if not ALL_ITEMS:
        return []
    if not q:
        return sorted(ALL_ITEMS)
    qq = q.lower().strip()
    return sorted([i for i in ALL_ITEMS if qq in i])

@app.get("/recommendations")
def recommendations(
    product: Optional[str] = Query(None, description="Single product name"),
    basket: Optional[str] = Query(None, description="Comma-separated items, e.g. 'bread,butter'"),
    top: int = Query(10, ge=1, le=50)
):
    if RULES_DF is None or RULES_DF.empty:
        raise HTTPException(status_code=503, detail="Rules not loaded")

    if product:
        recs = recommend_from_product(RULES_DF, product, top)
        return {"product": product, "recommendations": [
            {"name": r["name"], "image_url": to_image_url(r["name"]),
             "confidence": r["confidence"], "lift": r["lift"], "support": r["support"]}
            for r in recs
        ]}

    if basket:
        items = [s.strip() for s in basket.split(",") if s.strip()]
        recs = recommend_from_basket(RULES_DF, items, top)
        return {"basket": items, "recommendations": [
            {"name": r["name"], "image_url": to_image_url(r["name"]),
             "confidence": r["confidence"], "lift": r["lift"], "support": r["support"]}
            for r in recs
        ]}

    raise HTTPException(status_code=400, detail="Provide ?product=Milk or ?basket=bread,butter")

# -------- Serve the frontend (same origin) --------
@app.get("/")
def root():
    # static/index.html is your UI
    return FileResponse("static/index.html")

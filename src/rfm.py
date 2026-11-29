"""Pulizia dei dati e calcolo RFM.

RFM = Recency, Frequency, Monetary:
- Recency:   giorni dall'ultimo acquisto (più basso = meglio)
- Frequency: numero di ordini (fatture) distinti
- Monetary:  spesa totale
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "online_retail_ii.parquet"


def load_raw(path=DATA):
    df = pd.read_parquet(path)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    return df


def clean(df, verbose=True):
    """Restituisce solo le righe di vendita valide, con il fatturato di riga.

    Passaggi (ognuno con il numero di righe rimosse):
    1. righe duplicate identiche
    2. righe senza codice cliente (non attribuibili a nessuno)
    3. codici non-prodotto (spese postali, commissioni, rettifiche ...)
    4. acquisti poi annullati: abbino ogni riga di storno ("C...") a un acquisto
       dello stesso cliente, stesso articolo e stessa quantità, e li tolgo entrambi
    5. quantità o prezzi non positivi rimasti
    """
    log = []
    n0 = len(df)

    df = df.drop_duplicates()
    log.append(("righe duplicate", n0 - len(df)))

    n = len(df)
    df = df[df["CustomerID"].notna()].copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    log.append(("senza codice cliente", n - len(df)))

    n = len(df)
    is_product = df["StockCode"].str.match(r"^\d{5}") | df["StockCode"].str.startswith("DCGS")
    df = df[is_product]
    log.append(("codici non-prodotto (posta, commissioni...)", n - len(df)))

    n = len(df)
    is_cancel = df["Invoice"].str.startswith("C")
    cancels = df[is_cancel].assign(Quantity=lambda d: -d["Quantity"])
    sales = df[~is_cancel & (df["Quantity"] > 0)]
    key = ["CustomerID", "StockCode", "Quantity"]
    # abbinamento uno-a-uno: la k-esima cancellazione toglie il k-esimo acquisto
    sales = sales.assign(k=sales.sort_values("InvoiceDate").groupby(key).cumcount())
    cancels = cancels.assign(k=cancels.sort_values("InvoiceDate").groupby(key).cumcount())
    matched = sales.merge(cancels[key + ["k"]], on=key + ["k"], how="left", indicator=True)
    df = matched[matched["_merge"] == "left_only"].drop(columns=["k", "_merge"])
    log.append(("storni e acquisti annullati abbinati", n - len(df)))

    n = len(df)
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    log.append(("quantità o prezzo non positivi", n - len(df)))

    df = df.assign(Revenue=df["Quantity"] * df["Price"])
    if verbose:
        report = pd.DataFrame(log, columns=["passaggio", "righe rimosse"])
        report.loc[len(report)] = ["righe finali", len(df)]
        print(report.to_string(index=False))
    return df.reset_index(drop=True)


def compute_rfm(tx, snapshot):
    """Tabella RFM: una riga per cliente, calcolata con i dati PRIMA di `snapshot`."""
    snapshot = pd.Timestamp(snapshot)
    tx = tx[tx["InvoiceDate"] < snapshot]
    rfm = tx.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
    )
    rfm["recency"] = (snapshot - rfm["last_purchase"]).dt.days
    return rfm[["recency", "frequency", "monetary"]]


def rfm_scores(rfm):
    """Punteggi da 1 a 5 per quintili. Recency: più recente = punteggio più alto."""
    s = rfm.copy()
    s["R"] = pd.qcut(s["recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    # rank(method="first") evita errori con i tanti pareggi (es. molti clienti con 1 solo ordine)
    s["F"] = pd.qcut(s["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    s["M"] = pd.qcut(s["monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return s


# Mappa classica dei segmenti RFM basata su R e F (il valore M serve per le priorità)
SEGMENT_MAP = {
    r"[1-2][1-2]": "Dormienti",
    r"[1-2][3-4]": "A rischio",
    r"[1-2]5": "Da non perdere",
    r"3[1-2]": "In calo",
    r"33": "Da seguire",
    r"[3-4][4-5]": "Fedeli",
    r"41": "Promettenti",
    r"51": "Nuovi",
    r"[4-5][2-3]": "Potenziali fedeli",
    r"5[4-5]": "Champions",
}
SEGMENT_ORDER = ["Champions", "Fedeli", "Potenziali fedeli", "Nuovi", "Promettenti",
                 "Da seguire", "In calo", "A rischio", "Da non perdere", "Dormienti"]


def assign_segments(scores):
    s = scores.copy()
    rf = s["R"].astype(str) + s["F"].astype(str)
    s["segment"] = rf.replace(SEGMENT_MAP, regex=True)
    s["segment"] = pd.Categorical(s["segment"], categories=SEGMENT_ORDER, ordered=True)
    return s


def future_value(tx, start, months=6):
    """Spesa e numero di ordini di ogni cliente nei `months` mesi dopo `start`."""
    start = pd.Timestamp(start)
    end = start + pd.DateOffset(months=months)
    fut = tx[(tx["InvoiceDate"] >= start) & (tx["InvoiceDate"] < end)]
    return fut.groupby("CustomerID").agg(future_revenue=("Revenue", "sum"),
                                         future_orders=("Invoice", "nunique"))

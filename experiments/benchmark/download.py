"""Download raw closes for both markets. Selection rules are fixed in PROTOCOL.md.

Writes data/benchmark/{nifty,sp500}_{prices,index}.csv. Missing prices are only
ever filled from the past; stocks without a price at the start are dropped.
"""
import os
import sys

import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.data_processing.data_pipeline import NIFTY50_TICKERS

OUT = os.path.join(ROOT, "data", "benchmark")
END = "2026-12-29"  # exclusive
N_MATCH = 46        # Nifty universe size after dropping late listings

# S&P 100 members (candidate pool; ranked by dollar volume in 2000, see protocol)
SP100 = """AAPL ABBV ABT ACN ADBE AIG AMD AMGN AMT AMZN AVGO AXP BA BAC BK BKNG BLK BMY
BRK-B C CAT CHTR CL CMCSA COF COP COST CRM CSCO CVS CVX DE DHR DIS DUK EMR FDX GD GE
GILD GM GOOG GOOGL GS HD HON IBM INTC INTU ISRG JNJ JPM KO LIN LLY LMT LOW MA MCD MDLZ
MDT MET META MMM MO MRK MS MSFT NEE NFLX NKE NOW NVDA ORCL PEP PFE PG PLTR PM PYPL QCOM
RTX SBUX SCHW SO SPG T TGT TMO TMUS TSLA TXN UNH UNP UPS USB V VZ WFC WMT XOM""".split()


def fetch(tickers, index, start):
    raw = yf.download(tickers + [index], start=start, end=END, auto_adjust=True,
                      progress=False, threads=True)
    close, vol = raw["Close"], raw["Volume"]
    idx = close[index].dropna()
    # The index calendar defines the trading days.
    return close[tickers].reindex(idx.index), vol[tickers].reindex(idx.index), idx


def clean(px):
    """Keep stocks priced within the first 5 days with >=99% coverage; past-only fill."""
    ok = [t for t in px if px[t].iloc[:5].notna().any() and px[t].notna().mean() >= 0.99]
    return px[ok].ffill().dropna(), [t for t in px if t not in ok]


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, tickers, index, start in [
        ("nifty", NIFTY50_TICKERS, "^NSEI", "2010-01-08"),
        ("sp500", SP100, "^GSPC", "2000-01-01"),
    ]:
        px, vol, idx = fetch(tickers, index, start)
        px, dropped = clean(px)
        if name == "sp500":
            dv = (px * vol[px.columns].reindex(px.index)).loc["2000"].median()
            keep = sorted(dv.nlargest(N_MATCH).index)
            px = px[keep]
        idx = idx.reindex(px.index)
        assert idx.notna().all() and px.notna().all().all() and (px > 0).all().all()
        px.to_csv(os.path.join(OUT, f"{name}_prices.csv"))
        idx.rename("close").to_csv(os.path.join(OUT, f"{name}_index.csv"))
        r = px.pct_change().iloc[1:]
        print(f"{name}: {px.shape} {px.index[0].date()}..{px.index[-1].date()} dropped={dropped}")
        print("  kept:", " ".join(px.columns))
        print("  largest |daily return|:", r.abs().max().nlargest(6).round(3).to_dict(),
              "| max share of zero returns:", (r == 0).mean().nlargest(3).round(3).to_dict())


if __name__ == "__main__":
    main()

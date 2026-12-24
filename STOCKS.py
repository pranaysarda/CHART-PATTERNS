import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

US = "AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD NFLX JPM BAC V MA WMT COST HD UNH LLY JNJ PFE XOM CVX CAT BA DIS NKE CRM ORCL ADBE INTC QCOM MU PLTR UBER SHOP PYPL KO PEP MCD"

NSE_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"

@st.cache_data(ttl=86400)
def nifty500():
    r = requests.get(NSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    return [s + ".NS" for s in pd.read_csv(io.StringIO(r.text))["Symbol"]]

def slope(y):
    """Trend as fraction of price per day."""
    return np.polyfit(np.arange(len(y)), y, 1)[0] / np.mean(y)

def peaks(y, w=4, high=True):
    f = max if high else min
    return [i for i in range(w, len(y) - w) if y[i] == f(y[i-w:i+w+1])]

def detect(df):
    h, l, c = (df[k].to_numpy(float) for k in ("High", "Low", "Close"))
    if len(c) < 150:
        return []
    found, last = [], c[-1]

    # Flags: sharp 15-day move, then a small drift against it
    move = c[-11] / c[-26] - 1
    tight = (h[-10:].max() - l[-10:].min()) / last
    if move > 0.08 and tight < abs(move) * 0.7 and slope(c[-10:]) <= 0.001:
        found.append("Bull flag")
    if move < -0.08 and tight < abs(move) * 0.7 and slope(c[-10:]) >= -0.001:
        found.append("Bear flag")

    # Triangles and wedges over the last 40 days
    sh, sl = slope(h[-40:]), slope(l[-40:])
    if abs(sh) < 0.0006 and sl > 0.001:
        found.append("Ascending triangle")
    if abs(sl) < 0.0006 and sh < -0.001:
        found.append("Descending triangle")
    if sh < -0.0008 and sl > 0.0008:
        found.append("Symmetrical triangle")
    if sl < sh < -0.0008 or sh < sl < -0.0008:
        if sh < sl:
            found.append("Falling wedge")
    if sl > sh > 0.0008:
        found.append("Rising wedge")

    # Cup and handle: two similar rims, rounded base, shallow handle
    seg = c[-130:]
    left = int(np.argmax(seg[:50]))
    low = left + int(np.argmin(seg[left:-10]))
    right = low + int(np.argmax(seg[low:-4]))
    rim = seg[left]
    depth = 1 - seg[low] / rim
    handle = 1 - seg[right:].min() / seg[right]
    if (0.12 < depth < 0.40 and right - left > 40 and abs(seg[right] / rim - 1) < 0.05
            and 0.02 < handle < depth / 2 and len(seg) - right < 30
            and np.sum(seg[left:right] < rim * (1 - depth * 0.6)) > 10):
        found.append("Cup and handle")

    # Double top/bottom and (inverse) head and shoulders
    H, L = h[-100:], l[-100:]
    top, bot = peaks(H), peaks(L, high=False)
    if len(top) >= 2:
        a, b = top[-2:]
        if b - a > 10 and abs(H[a] / H[b] - 1) < 0.02 and L[a:b].min() < H[a] * 0.93 and last < H[b] * 0.98:
            found.append("Double top")
    if len(bot) >= 2:
        a, b = bot[-2:]
        if b - a > 10 and abs(L[a] / L[b] - 1) < 0.02 and H[a:b].max() > L[a] * 1.07 and last > L[b] * 1.02:
            found.append("Double bottom")
    if len(top) >= 3:
        a, b, d = (H[i] for i in top[-3:])
        if b > max(a, d) * 1.03 and abs(a / d - 1) < 0.04:
            found.append("Head and shoulders")
    if len(bot) >= 3:
        a, b, d = (L[i] for i in bot[-3:])
        if b < min(a, d) * 0.97 and abs(a / d - 1) < 0.04:
            found.append("Inverse head and shoulders")
    return found

@st.cache_data(ttl=3600, show_spinner="Downloading daily data...")
def load(tickers):
    out = {}
    bar = st.progress(0.0)
    for i in range(0, len(tickers), 50):
        batch = list(tickers[i:i+50])
        data = yf.download(batch, period="1y", interval="1d", group_by="ticker",
                           auto_adjust=True, progress=False)
        for t in batch:
            if t in data.columns.get_level_values(0):
                df = data[t].dropna()
                if not df.empty:
                    out[t] = df
        bar.progress(min(1.0, (i + 50) / len(tickers)))
        time.sleep(1)
    bar.empty()
    return out

st.set_page_config(page_title="Pattern Scanner", layout="wide")
st.title("📈 Chart Pattern Scanner")
market = st.radio("Market", ["Nifty 500", "US"], horizontal=True)
extra = st.text_input("Add tickers (space separated, use .NS for NSE)")
if market == "US":
    base = US.split()
else:
    try:
        base = nifty500()
    except Exception:
        up = st.file_uploader("NSE blocked the download. Upload ind_nifty500list.csv", type="csv")
        if not up:
            st.stop()
        base = [s + ".NS" for s in pd.read_csv(up)["Symbol"]]
tickers = tuple(dict.fromkeys(base + extra.upper().split()))

data = load(tickers)
st.caption(f"Scanned {len(data)} of {len(tickers)} stocks")
if not data:
    load.clear()
    st.error("No data came back. Yahoo may be rate limiting, so retry in a few minutes.")
    st.stop()

hits = {}
for t, df in data.items():
    for p in detect(df):
        hits.setdefault(p, []).append(t)

if not hits:
    st.info("No patterns found today.")
    st.stop()

pattern = st.selectbox("Pattern", sorted(hits), format_func=lambda p: f"{p} ({len(hits[p])})")
st.caption("Automated, approximate matches. Check each chart yourself. Not financial advice.")
matches = hits[pattern]
pages = (len(matches) - 1) // 10 + 1
page = st.number_input(f"Page (of {pages})", 1, pages, 1)
for t in matches[(page - 1) * 10 : page * 10]:
    df = data[t].tail(140)
    fig = go.Figure(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low, close=df.Close))
    fig.update_layout(title=f"{t}  {df.Close.iloc[-1]:,.2f}", height=380,
                      xaxis_rangeslider_visible=False, margin=dict(l=5, r=5, t=40, b=5))
    st.plotly_chart(fig, use_container_width=True)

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

def confirmed(flat, other):
    """Flat side touched at least twice, and the other side steps toward it."""
    level = flat.max()
    near = np.where(np.abs(flat - level) <= abs(level) * 0.015)[0]
    step = other[20:].min() - other[:20].min()
    return len(near) > 0 and near[-1] - near[0] >= 10 and step > abs(level) * 0.02

BEARISH = {"Bear flag", "Descending triangle", "Rising wedge", "Double top", "Head and shoulders"}

def levels(df, p):
    """Lines to draw as (start, values), plus the value of the breakout line today."""
    h, l = df.High.to_numpy(float), df.Low.to_numpy(float)
    n = len(df)
    down = p in BEARISH
    if any(k in p for k in ("flag", "triangle", "wedge")):
        w = 10 if "flag" in p else 40
        x = np.arange(w)
        lines = []
        for y, edge in ((h, np.max), (l, np.min)):
            seg = y[-w-1:-1]  # today is left out so it can break the line
            m, c = np.polyfit(x, seg, 1)
            c += edge(seg - (m * x + c))
            lines.append((n - w - 1, m * np.arange(w + 1) + c))
        up, low = lines
        if p == "Symmetrical triangle":
            down = df.Close.iloc[-1] < (up[1][-1] + low[1][-1]) / 2
        return lines, (low if down else up)[1][-1], down
    w = {"Cup and handle": 30, "Double top": 40, "Double bottom": 40}.get(p, 50)
    level = l[-w-1:-1].min() if down else h[-w-1:-1].max()
    return [(n - w - 1, np.full(w + 1, level))], level, down

def status(df, p):
    _, level, down = levels(df, p)
    close = df.Close.iloc[-1]
    broke = close < level if down else close > level
    vol = df.Volume.iloc[-1] / max(df.Volume.iloc[-21:-1].mean(), 1)
    return broke, vol

def order_block(df):
    """Latest untouched-through zone: last opposite candle before a 20-day breakout."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    for i in range(len(c) - 1, max(len(c) - 60, 25), -1):
        for side in (1, -1):
            edge = h[i-20:i].max() if side == 1 else l[i-20:i].min()
            prev = h[i-21:i-1].max() if side == 1 else l[i-21:i-1].min()
            if side * (c[i] - edge) <= 0 or side * (c[i-1] - prev) > 0:
                continue
            for j in range(i - 1, i - 8, -1):
                if side * (c[j] - o[j]) < 0:
                    far = l[j] if side == 1 else h[j]
                    if np.all(side * (c[j+1:] - far) >= 0):
                        return side, j, l[j], h[j]
                    break
    return None

def money_flow(df, n=20):
    """Chaikin money flow: above 0 suggests buying pressure, below 0 selling."""
    d = df.tail(n)
    pos = ((2 * d.Close - d.High - d.Low) / (d.High - d.Low).replace(0, np.nan)).fillna(0)
    return float((pos * d.Volume).sum() / max(d.Volume.sum(), 1))

def stage(df, ob):
    """Has price come back to the zone and turned?"""
    side, j, lo, hi = ob
    near, far = (df.Low, hi) if side == 1 else (df.High, lo)
    touched = (side * (near.iloc[j+2:] - far) <= 0).tail(5).any()
    outside = side * (df.Close.iloc[-1] - far) > 0
    turning = side * (df.Close.iloc[-1] - df.Close.iloc[-2]) > 0
    if touched and outside and turning:
        return "BOUNCE" if side == 1 else "REJECTION"
    return "at zone" if not outside else "away from zone"

@st.cache_data(ttl=86400)
def sectors():
    r = requests.get(NSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    return dict(zip(d["Symbol"] + ".NS", d["Industry"]))

def show_flow(data):
    flow = pd.Series({t: money_flow(df) for t, df in data.items() if len(df) > 20})
    st.caption("20-day money flow estimated from price and volume. It is not actual institutional data.")
    try:
        by = flow.groupby(flow.index.map(sectors())).mean().sort_values()
        fig = go.Figure(go.Bar(x=by.values, y=by.index, orientation="h",
                        marker_color=["#2ecc71" if v > 0 else "#ff5c5c" for v in by.values]))
        fig.update_layout(title="Sector money flow", height=600, template="plotly_dark",
                          paper_bgcolor="#111d38", plot_bgcolor="#111d38")
        st.plotly_chart(fig, use_container_width=True, theme=None)
    except Exception:
        st.info("Sector view needs the NSE list, which is not available right now.")
    for title, part in (("Top money inflow", flow.nlargest(10)), ("Top money outflow", flow.nsmallest(10))):
        st.subheader(title)
        st.dataframe(part.round(2).rename("Money flow"), use_container_width=True)

def show_blocks(data):
    side = 1 if st.radio("Side", ["Bullish", "Bearish"], horizontal=True) == "Bullish" else -1
    rows = []
    for t, df in data.items():
        ob = order_block(df) if len(df) > 80 else None
        if ob and ob[0] == side:
            move = (df.Close.iloc[-1] / df.Close.iloc[-6] - 1) * 100
            vol = df.Volume.iloc[-5:].mean() / max(df.Volume.iloc[-25:-5].mean(), 1)
            rows.append((side * move * min(vol, 3), t, move, vol, ob))
    if st.checkbox("Only stocks that returned to the zone and turned"):
        rows = [r for r in rows if stage(data[r[1]], r[4]) in ("BOUNCE", "REJECTION")]
    rows.sort(reverse=True)
    st.caption("Ranked by 5-day move and volume. Daily candles, approximate, not financial advice.")
    if not rows:
        st.info("No zones found.")
    for rank, (_, t, move, vol, (_, j, lo, hi)) in enumerate(rows[:10], 1):
        full = data[t]
        df = full.tail(100)
        fig = go.Figure(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low, close=df.Close))
        fig.add_shape(type="rect", x0=full.index[j], x1=full.index[-1], y0=lo, y1=hi,
                      fillcolor="green" if side == 1 else "red", opacity=0.2, line_width=0)
        # Liquidity: recent swing high and low, where stop orders tend to cluster
        for y, high in ((full.High.to_numpy()[-60:], True), (full.Low.to_numpy()[-60:], False)):
            found = peaks(y, high=high)
            if found:
                fig.add_hline(y=y[found[-1]], line_dash="dot", line_width=1)
        fig.update_layout(title=f"#{rank} {t}  {move:+.1f}% (5d) | vol {vol:.1f}x<br>{stage(full, (side, j, lo, hi))} | flow {money_flow(full):+.2f}", height=380,
                          showlegend=False, xaxis_rangeslider_visible=False, margin=dict(l=5, r=5, t=70, b=5))
        fig.update_layout(template="plotly_dark", paper_bgcolor="#111d38", plot_bgcolor="#111d38")
        st.plotly_chart(fig, use_container_width=True, theme=None)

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
    if abs(sh) < 0.0006 and sl > 0.001 and confirmed(h[-40:], l[-40:]):
        found.append("Ascending triangle")
    if abs(sl) < 0.0006 and sh < -0.001 and confirmed(-l[-40:], -h[-40:]):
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

st.set_page_config(page_title="ZoneRadar", layout="wide")
st.markdown("""<style>
.stApp{background:#0b1426;color:#e8eefc}
header[data-testid="stHeader"]{background:transparent}
.stApp label,.stApp p,.stApp h1{color:#e8eefc}
.hero{padding:18px 20px;border-radius:18px;background:linear-gradient(120deg,#17264a,#0f1b33);border-left:6px solid #ffb020;margin-bottom:14px}
.hero b{font-size:1.7rem}.hero span{display:block;color:#9fb0d6}
div[role="radiogroup"] label{background:#17264a;border-radius:20px;padding:6px 14px}
div[data-baseweb="select"]>div,.stTextInput input,.stNumberInput input{background:#17264a;color:#e8eefc}
div[data-baseweb="select"] *{color:#e8eefc}
ul[role="listbox"],ul[role="listbox"] li{background:#17264a}
div[data-testid="stPlotlyChart"]{border:1px solid #26365f;border-radius:14px;padding:6px;background:#111d38}
</style>
<div class="hero"><b>⚡ ZoneRadar</b><span>Patterns and price zones, scanned daily</span></div>""", unsafe_allow_html=True)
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
up = sum(df.Close.iloc[-1] > df.Close.iloc[-2] for df in data.values() if len(df) > 1)
a, b, c = st.columns(3)
a.metric("Scanned", f"{len(data)}/{len(tickers)}")
b.metric("Advancing", up)
c.metric("Not advancing", len(data) - up)
st.markdown('<style>[data-testid="stMetric"] *{color:#e8eefc}[data-testid="stMetric"]{background:#17264a;border-radius:14px;padding:10px}</style>', unsafe_allow_html=True)
if not data:
    load.clear()
    st.error("No data came back. Yahoo may be rate limiting, so retry in a few minutes.")
    st.stop()

view = st.radio("View", ["Chart patterns", "Order blocks", "Money flow"], horizontal=True)
if view != "Chart patterns":
    (show_blocks if view == "Order blocks" else show_flow)(data)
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
only = st.checkbox("Only breakouts / breakdowns today")
min_vol = st.slider("Minimum volume (x 20-day average)", 0.0, 3.0, 0.0, 0.5)
info = {t: status(data[t], pattern) for t in hits[pattern]}
matches = [t for t, (b, v) in info.items() if (b or not only) and v >= min_vol]
matches.sort(key=lambda t: info[t], reverse=True)
if not matches:
    st.info("No stocks pass these filters.")
    st.stop()
pages = (len(matches) - 1) // 10 + 1
page = st.number_input(f"Page (of {pages})", 1, pages, 1)
for t in matches[(page - 1) * 10 : page * 10]:
    full = data[t]
    df = full.tail(140)
    broke, vol = info[t]
    lines, _, down = levels(full, pattern)
    fig = go.Figure(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low, close=df.Close))
    for start, values in lines:
        fig.add_scatter(x=full.index[start:], y=values, mode="lines", line=dict(width=2))
    word = ("BREAKDOWN" if down else "BREAKOUT") if broke else "forming"
    fig.update_layout(title=f"{t}  {df.Close.iloc[-1]:,.2f} | {word} | vol {vol:.1f}x", height=380, showlegend=False,
                      xaxis_rangeslider_visible=False, margin=dict(l=5, r=5, t=40, b=5))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#111d38", plot_bgcolor="#111d38")
    st.plotly_chart(fig, use_container_width=True, theme=None)

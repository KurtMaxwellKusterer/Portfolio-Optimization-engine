import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize
from statsmodels.tsa.arima.model import ARIMA

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Builder",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #4361ee;
    }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─── Stock universe ───────────────────────────────────────────────────────────
UNIVERSE = {
    "📊 Indices & ETFs": {
        "SPY":  "S&P 500 (SPY)",
        "QQQ":  "NASDAQ 100 (QQQ)",
        "DIA":  "Dow Jones (DIA)",
        "IWM":  "Russell 2000 — Small Caps (IWM)",
        "VTI":  "Total US Market (VTI)",
        "VEA":  "Developed Markets ex-US (VEA)",
        "VWO":  "Emerging Markets (VWO)",
        "GLD":  "Gold (GLD)",
        "TLT":  "US Long-Term Bonds (TLT)",
        "AGG":  "US Total Bond Market (AGG)",
        "VNQ":  "Real Estate / REITs (VNQ)",
        "XLE":  "Energy Sector ETF (XLE)",
        "XLK":  "Technology Sector ETF (XLK)",
        "XLF":  "Financial Sector ETF (XLF)",
    },
    "💻 Technology": {
        "AAPL":  "Apple",
        "MSFT":  "Microsoft",
        "GOOGL": "Alphabet (Google)",
        "NVDA":  "NVIDIA",
        "META":  "Meta (Facebook)",
        "AMZN":  "Amazon",
        "TSLA":  "Tesla",
        "AMD":   "AMD",
        "CRM":   "Salesforce",
        "INTC":  "Intel",
        "NFLX":  "Netflix",
        "ORCL":  "Oracle",
        "ADBE":  "Adobe",
        "QCOM":  "Qualcomm",
        "NOW":   "ServiceNow",
    },
    "🚀 Innovation & Space": {
        "SPCX":  "SpaceX",
        "RKLB":  "Rocket Lab",
        "LUNR":  "Intuitive Machines (lunar logistics)",
        "PLTR":  "Palantir (AI & defence data)",
        "SNOW":  "Snowflake (cloud data)",
        "COIN":  "Coinbase (crypto exchange)",
        "SHOP":  "Shopify (e-commerce)",
        "UBER":  "Uber",
        "ABNB":  "Airbnb",
        "SPOT":  "Spotify",
        "SQ":    "Block (formerly Square)",
        "PYPL":  "PayPal",
        "HOOD":  "Robinhood",
    },
    "🏦 Finance": {
        "JPM":   "JPMorgan Chase",
        "BAC":   "Bank of America",
        "GS":    "Goldman Sachs",
        "MS":    "Morgan Stanley",
        "V":     "Visa",
        "MA":    "Mastercard",
        "BRK-B": "Berkshire Hathaway",
        "AXP":   "American Express",
        "BLK":   "BlackRock",
        "SCHW":  "Charles Schwab",
    },
    "🏥 Healthcare": {
        "JNJ":  "Johnson & Johnson",
        "PFE":  "Pfizer",
        "UNH":  "UnitedHealth",
        "LLY":  "Eli Lilly",
        "MRK":  "Merck",
        "ABBV": "AbbVie",
        "BMY":  "Bristol-Myers Squibb",
        "AMGN": "Amgen",
        "GILD": "Gilead Sciences",
    },
    "⛽ Energy": {
        "XOM": "ExxonMobil",
        "CVX": "Chevron",
        "COP": "ConocoPhillips",
        "SLB": "SLB (Schlumberger)",
        "NEE": "NextEra Energy (renewables)",
        "ENPH": "Enphase Energy (solar)",
        "FSLR": "First Solar",
    },
    "🛒 Consumer": {
        "KO":   "Coca-Cola",
        "PEP":  "PepsiCo",
        "MCD":  "McDonald's",
        "NKE":  "Nike",
        "WMT":  "Walmart",
        "COST": "Costco",
        "SBUX": "Starbucks",
        "TGT":  "Target",
        "HD":   "Home Depot",
        "LOW":  "Lowe's",
        "LVMUY": "LVMH (luxury goods)",
    },
}

RISK_MAP = {"Conservative 🛡️": 5.0, "Balanced ⚖️": 3.0, "Aggressive 🚀": 1.5}
RISK_DESC = {
    "Conservative 🛡️": "Prioritises stability — smaller swings, steadier growth.",
    "Balanced ⚖️":      "A mix of growth and protection — the most common choice.",
    "Aggressive 🚀":    "Chases maximum returns — comfortable with sharp ups and downs.",
}

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏗️ Build Your Portfolio")
    st.markdown("---")

    st.markdown("### Step 1 · Pick your stocks")
    st.caption("Select **at least 3** from any sector below.")

    selected = []
    for sector, stocks in UNIVERSE.items():
        with st.expander(sector, expanded=False):
            for ticker, name in stocks.items():
                if st.checkbox(f"{name}  `{ticker}`", key=ticker):
                    selected.append(ticker)

    st.markdown("---")
    st.markdown("### Step 2 · Your risk appetite")
    profile = st.radio(
        "How do you feel about risk?",
        options=list(RISK_MAP.keys()),
        index=1,
    )
    st.caption(RISK_DESC[profile])
    risk_aversion = RISK_MAP[profile]

    st.markdown("---")
    n_selected = len(selected)
    ready = n_selected >= 3
    if st.button(
        "🚀 Build My Portfolio",
        type="primary",
        disabled=not ready,
        use_container_width=True,
    ):
        st.session_state["portfolio_built"] = True
        st.session_state["portfolio_tickers"] = selected
        st.session_state["portfolio_risk"] = risk_aversion
        st.session_state["portfolio_profile"] = profile

    # Reset if user changes stock selection after building
    if st.session_state.get("portfolio_tickers") != selected:
        st.session_state["portfolio_built"] = False

    if not ready:
        st.warning(f"Select {3 - n_selected} more stock{'s' if 3 - n_selected > 1 else ''} to continue.")

# ─── Landing page ─────────────────────────────────────────────────────────────
st.title("📈 Portfolio Optimization Engine")
st.markdown("*Built on the Black–Litterman model · Enhanced with Ledoit-Wolf risk estimation & momentum signals*")

if not st.session_state.get("portfolio_built"):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1**\n\nChoose stocks you're interested in from the sidebar — mix sectors for better diversification.")
    with col2:
        st.info("**Step 2**\n\nTell us your risk appetite. Conservative investors sleep better; aggressive investors aim higher.")
    with col3:
        st.info("**Step 3**\n\nHit *Build My Portfolio* and the engine will calculate the mathematically optimal allocation.")

    st.markdown("---")
    st.markdown("### What the engine does")
    st.markdown("""
    | Step | What happens | Why it matters |
    |------|-------------|----------------|
    | 📥 Data fetch | 2 years of real price data via Yahoo Finance | More history = more reliable patterns |
    | 🏢 Market weights | Stocks weighted by their real-world market size | Grounds the model in market reality |
    | 📐 Risk estimation | Ledoit-Wolf shrinkage on the covariance matrix | Removes noise from small sample sizes |
    | 📈 Momentum signals | Measures each stock's 12-month price trend | Tilts allocations toward trending stocks |
    | 🧮 Optimisation | Black–Litterman Bayesian portfolio construction | Nobel Prize-winning allocation framework |
    | 🔮 Forecasting | ARIMA statistical model per stock | Gives a short-term price outlook |

    > ⚠️ **Disclaimer:** This tool is for educational purposes only and does not constitute financial advice.
    """)
    st.stop()

# ─── Data loading ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: tuple) -> pd.DataFrame:
    raw = yf.download(list(tickers), period="2y", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    prices.columns = [str(c) for c in prices.columns]
    prices = prices.dropna(axis=1, how="all").ffill().dropna()
    return prices


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_caps(tickers: tuple) -> dict:
    caps = {}
    for t in tickers:
        try:
            caps[t] = yf.Ticker(t).info.get("marketCap") or 1e10
        except Exception:
            caps[t] = 1e10
    return caps


_tickers = st.session_state.get("portfolio_tickers", selected)
_risk    = st.session_state.get("portfolio_risk", risk_aversion)

with st.spinner("Fetching market data…"):
    prices = load_prices(tuple(_tickers))
    valid = prices.columns.tolist()

if len(valid) < 3:
    st.error("Not enough valid price data returned. Please try different stocks.")
    st.stop()

with st.spinner("Fetching market caps…"):
    mkt_caps = load_market_caps(tuple(valid))

# ─── Black-Litterman engine ───────────────────────────────────────────────────
def bl_optimize(prices: pd.DataFrame, mkt_caps: dict, risk_aversion: float) -> dict:
    returns = prices.pct_change().dropna()
    tickers = returns.columns.tolist()
    n = len(tickers)
    T = len(returns)

    # 1 · Ledoit-Wolf covariance (annualised)
    lw = LedoitWolf().fit(returns)
    sigma = lw.covariance_ * 252

    # 2 · Market-cap weights (true prior)
    caps = np.array([mkt_caps.get(t, 1e10) for t in tickers], dtype=float)
    w_mkt = caps / caps.sum()

    # 3 · Implied equilibrium returns (reverse optimisation)
    pi = risk_aversion * sigma @ w_mkt

    # 4 · Momentum views — 12-month minus 1-month (standard cross-sectional signal)
    # Guard per-ticker: newly listed stocks may have fewer rows than the lookback window
    def _momentum(series: pd.Series) -> float:
        n_rows = len(series)
        if n_rows < 5:          # too little history — treat as neutral
            return 0.0
        l1  = min(21,  n_rows - 2)
        l12 = min(252, n_rows - 2)
        p1  = series.iloc[-l1]
        p12 = series.iloc[-l12]
        return float(p1 / p12 - 1) if p12 != 0 else 0.0

    mom = np.array([_momentum(prices[t]) for t in tickers])
    mom_z = (mom - mom.mean()) / (mom.std() + 1e-9)   # z-score

    # Absolute view per stock: equilibrium ± momentum tilt (±2 % per σ)
    tau   = 0.025
    P     = np.eye(n)
    Q     = pi + mom_z * 0.02
    omega = np.diag(np.diag(P @ (tau * sigma) @ P.T))

    # 5 · Bayesian update (BL posterior)
    inv_tSigma = np.linalg.inv(tau * sigma)
    inv_omega  = np.linalg.inv(omega)
    M          = np.linalg.inv(inv_tSigma + P.T @ inv_omega @ P)
    mu_bl      = M @ (inv_tSigma @ pi + P.T @ inv_omega @ Q)
    sigma_bl   = sigma + M

    # 6 · Long-only constrained mean-variance optimisation
    def neg_utility(w):
        return -(w @ mu_bl - 0.5 * risk_aversion * w @ sigma_bl @ w)

    res = minimize(
        neg_utility,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-10, "maxiter": 1000},
    )
    weights = np.clip(res.x, 0, 1)
    weights /= weights.sum()

    return dict(
        tickers=tickers, weights=weights,
        mu_bl=mu_bl, pi=pi, sigma_bl=sigma_bl,
        mom=mom, mom_z=mom_z, returns=returns,
    )


# ─── ARIMA forecasting ────────────────────────────────────────────────────────
def arima_forecast(series: pd.Series, steps: int) -> dict | None:
    try:
        s   = pd.Series(series.dropna().values, dtype=float)
        fit = ARIMA(s, order=(1, 1, 1)).fit()
        fc  = fit.get_forecast(steps=steps)
        ci  = fc.conf_int(alpha=0.05)
        return dict(
            mean=fc.predicted_mean.values,
            lower=ci.iloc[:, 0].values,
            upper=ci.iloc[:, 1].values,
        )
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_all_forecasts(ticker: str, values: tuple) -> dict:
    """Cache all three horizons per ticker so radio switching never re-runs ARIMA."""
    series = pd.Series(list(values), dtype=float)
    return {h: arima_forecast(series, h) for h in (1, 5, 22)}


# ─── Run ──────────────────────────────────────────────────────────────────────
with st.spinner("Running optimisation…"):
    bl = bl_optimize(prices, mkt_caps, _risk)

tickers  = bl["tickers"]
weights  = bl["weights"]
mu_bl    = bl["mu_bl"]
pi       = bl["pi"]
sigma_bl = bl["sigma_bl"]
mom      = bl["mom"]

port_ret = float(weights @ mu_bl)
port_vol = float(np.sqrt(weights @ sigma_bl @ weights))
sharpe   = port_ret / port_vol if port_vol > 0 else 0.0

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab_opt, tab_fc = st.tabs(["📊 Portfolio Allocation", "🔮 Stock Forecasts"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Portfolio Allocation
# ══════════════════════════════════════════════════════════════════════════════
with tab_opt:

    # Top metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected Annual Return",  f"{port_ret * 100:.1f}%")
    m2.metric("Expected Annual Volatility", f"{port_vol * 100:.1f}%")
    m3.metric("Sharpe Ratio",            f"{sharpe:.2f}")
    m4.metric("Stocks in Portfolio",     str(sum(weights > 0.005)))
    st.markdown("---")

    # Build result dataframe
    df = pd.DataFrame({
        "Ticker":              tickers,
        "Allocation (%)":      (weights * 100).round(1),
        "Expected Return (%)": (mu_bl * 100).round(2),
        "Market Prior (%)":    (pi    * 100).round(2),
        "Momentum":            mom,
    })
    df["Momentum Label"] = df["Momentum"].apply(
        lambda x: "📈 Strong" if x > 0.10 else ("📉 Weak" if x < -0.10 else "➡️ Neutral")
    )
    df_active = df[df["Allocation (%)"] > 0.1].sort_values("Allocation (%)", ascending=False)

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Recommended Allocation")
        st.dataframe(
            df_active[["Ticker", "Allocation (%)", "Expected Return (%)", "Momentum Label"]]
                .rename(columns={"Momentum Label": "Momentum"}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("*Allocation % = how to split $10,000 across your chosen stocks.*")

    with right:
        fig_pie = go.Figure(go.Pie(
            labels=df_active["Ticker"],
            values=df_active["Allocation (%)"],
            hole=0.45,
            textinfo="label+percent",
            textfont_size=13,
        ))
        fig_pie.update_layout(
            title_text="Portfolio Split",
            showlegend=False,
            margin=dict(t=40, b=10, l=10, r=10),
            height=360,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Returns comparison
    st.markdown("### Market Expectation vs Model View")
    st.caption(
        "Blue = what the market already prices in. Red = the model's adjusted view after applying momentum signals. "
        "The gap shows where momentum is shifting the model's beliefs."
    )

    fig_bar = go.Figure([
        go.Bar(name="Market Equilibrium", x=tickers, y=(pi * 100).round(2),
               marker_color="#4361ee", text=(pi * 100).round(2), textposition="outside"),
        go.Bar(name="BL Model View",      x=tickers, y=(mu_bl * 100).round(2),
               marker_color="#e63946", text=(mu_bl * 100).round(2), textposition="outside"),
    ])
    fig_bar.update_layout(
        barmode="group",
        yaxis_title="Expected Annual Return (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=380,
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("📖 Plain-English Explanation"):
        _profile = st.session_state.get("portfolio_profile", profile)
        profile_clean = _profile.split(" ")[0].lower()
        st.markdown(f"""
**You're set to a {profile_clean} risk profile** (risk aversion = {_risk}).

| Term | What it means in plain English |
|------|-------------------------------|
| **Allocation %** | Out of every $100 invested, put this much into each stock |
| **Expected Return** | The model's best estimate of annual gain per stock |
| **Market Equilibrium** | What the market is already assuming for each stock |
| **BL Model View** | Equilibrium adjusted by recent momentum — stocks trending up get a positive nudge |
| **Momentum 📈** | Stock has trended strongly upward over the past 12 months |
| **Sharpe Ratio {sharpe:.2f}** | Return per unit of risk — above 1.0 is generally solid |

**How the model works (without the maths):**
The market implicitly prices in expected returns through stock sizes. The model starts there,
then adjusts based on which stocks are trending. It finds the split that gives the best
return for your chosen level of risk — like a GPS finding the fastest route given your
preferences.

> ⚠️ Past momentum and statistical models do not guarantee future performance.
        """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Stock Forecasts
# ══════════════════════════════════════════════════════════════════════════════
with tab_fc:
    st.markdown("### Short-Term Price Forecasts")
    st.markdown(
        "Each chart shows where a stock has been over the last 30 days and where the model "
        "thinks it is heading. Three forecast horizons are plotted — tomorrow, next week, and "
        "next month — so you can compare short vs. medium-term expectations side by side. "
        "Use the **summary table** below each chart for a quick numbers snapshot."
    )

    HORIZONS = {
        1:  ("1 Day",   "#2dc653", "rgba(45,198,83,0.15)"),
        5:  ("1 Week",  "#f4a261", "rgba(244,162,97,0.15)"),
        22: ("1 Month", "#e63946", "rgba(230,57,70,0.15)"),
    }

    stock_tabs = st.tabs(valid)

    for i, ticker in enumerate(valid):
        with stock_tabs[i]:
            with st.spinner(f"Forecasting {ticker}…"):
                forecasts = get_all_forecasts(
                    ticker, tuple(prices[ticker].dropna().values.tolist())
                )

            history    = prices[ticker].iloc[-30:]
            last_price = float(history.iloc[-1])
            anchor_ts  = pd.Timestamp(history.index[-1])
            last_date  = anchor_ts.strftime("%Y-%m-%d")
            hist_dates = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in history.index]

            # Pre-compute horizon data once
            # Use BDay offset instead of bdate_range to avoid integer+Timestamp errors
            horizon_data = {}
            for h, (label, colour, fill_colour) in HORIZONS.items():
                fc = forecasts.get(h)
                if fc is None:
                    continue
                future_dates = [
                    (anchor_ts + pd.offsets.BDay(step)).strftime("%Y-%m-%d")
                    for step in range(1, h + 1)
                ]
                fx_dates = [last_date] + future_dates
                horizon_data[h] = dict(
                    label=label, colour=colour, fill_colour=fill_colour,
                    fx_dates=fx_dates,
                    fx_mean=[last_price]  + fc["mean"].tolist(),
                    fx_lower=[last_price] + fc["lower"].tolist(),
                    fx_upper=[last_price] + fc["upper"].tolist(),
                )

            # Horizon selector
            horizon_labels = {h: d["label"] for h, d in horizon_data.items()}
            selected_label = st.radio(
                "Forecast horizon",
                options=list(horizon_labels.values()),
                horizontal=True,
                key=f"horizon_{ticker}",
            )
            selected_h = next(h for h, d in horizon_data.items() if d["label"] == selected_label)
            d = horizon_data[selected_h]

            # Build individual chart for the selected horizon
            fig = go.Figure()

            # Historical line
            fig.add_trace(go.Scatter(
                x=hist_dates, y=history.values.tolist(),
                mode="lines", name="Historical Price",
                line=dict(color="#1d3557", width=2),
            ))

            # Confidence band
            fig.add_trace(go.Scatter(
                x=d["fx_dates"] + d["fx_dates"][::-1],
                y=d["fx_upper"] + d["fx_lower"][::-1],
                fill="toself",
                fillcolor=d["fill_colour"],
                line=dict(color="rgba(0,0,0,0)"),
                name="95% Confidence Range",
                hoverinfo="skip",
            ))

            # Forecast line
            fig.add_trace(go.Scatter(
                x=d["fx_dates"], y=d["fx_mean"],
                mode="lines+markers",
                name=f"{d['label']} Forecast",
                line=dict(color=d["colour"], width=2.5, dash="dash"),
                marker=dict(size=7, symbol="circle", color=d["colour"],
                            line=dict(color="white", width=1.5)),
            ))

            # Vertical divider at forecast start (add_vline can't handle string x-axis)
            y_min = min(history.values.min(), min(d["fx_lower"]))
            y_max = max(history.values.max(), max(d["fx_upper"]))
            fig.add_trace(go.Scatter(
                x=[last_date, last_date],
                y=[y_min, y_max],
                mode="lines",
                line=dict(color="rgba(150,150,150,0.6)", width=1.5, dash="dot"),
                name="Today",
                hoverinfo="skip",
                showlegend=False,
            ))

            fig.update_layout(
                title=f"{ticker} — {d['label']} Price Forecast",
                xaxis_title="Date",
                yaxis_title="Price (USD)",
                legend=dict(
                    orientation="v",
                    xanchor="left", x=1.02,
                    yanchor="middle", y=0.5,
                ),
                hovermode="x unified",
                height=460,
                margin=dict(t=40, b=20, r=140),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Single-row metric strip for the selected horizon
            pred  = float(d["fx_mean"][-1])
            lo    = float(d["fx_lower"][-1])
            hi    = float(d["fx_upper"][-1])
            chg   = (pred - last_price) / last_price * 100
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Current Price",    f"${last_price:.2f}")
            c2.metric("Forecast Price",   f"${pred:.2f}", delta=f"{chg:+.2f}%")
            c3.metric("Lower Bound (95%)", f"${lo:.2f}")
            c4.metric("Upper Bound (95%)", f"${hi:.2f}")

    with st.expander("📖 How to read these forecasts"):
        st.markdown("""
### Reading the chart

**🔵 Dark blue line — what actually happened**
This is the stock's real closing price over the past 30 trading days. The shape of this
line tells you whether the stock has been rising, falling, or moving sideways recently.
This is the anchor point — all forecasts branch off from the very last price on this line.

---

**Dashed coloured lines — where the model thinks the price is heading**

The three dashed lines each represent a different time horizon:

| Colour | Horizon | What it answers |
|--------|---------|----------------|
| 🟢 Green | 1 Day | Where will this stock likely close tomorrow? |
| 🟠 Orange | 1 Week | Where might it be by end of next week? |
| 🔴 Red | 1 Month | What's a reasonable price in roughly 4 weeks? |

All three lines start at the same point — today's price — and then diverge based on
the model's estimate of where the trend is heading over each time frame.

---

**Shaded regions — the uncertainty cone**

Each dashed line has a shaded band around it. Think of this as the model saying:
*"I'm 95% confident the real price will land somewhere inside this shaded area."*

- **Narrow band** → the model is relatively confident. The stock has been behaving
  predictably and the recent trend is clear.
- **Wide band** → the model is less certain. The stock has been volatile or erratic,
  making it harder to predict where it will land.

The 1-month band is almost always wider than the 1-day band — this is normal. The
further into the future you look, the more uncertainty accumulates.

---

### Reading the summary table

| Column | Meaning |
|--------|---------|
| **Current Price** | The stock's last closing price |
| **Forecast Price** | The model's single best guess at each horizon |
| **Expected Change** | How much the price is projected to move (▲ up / ▼ down) |
| **95% Range** | The plausible window — the real price has a 95% chance of landing here |

---

> ⚠️ **Important:** These forecasts are based purely on the stock's own past price
> patterns. They cannot account for earnings announcements, news events, interest
> rate changes, or any external factor. Treat them as one directional signal among
> many — not a guarantee of future performance.
        """)

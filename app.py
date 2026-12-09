# =============================================================
#  Market Regime Dashboard  -  Shreem Patel, Capstone 2026
#  Daily decision tool: what is the market "weather" today,
#  and what should an investor hold?
#  Model = the project's final strategy (HMM + 5-day confirm + 21-day rebound),
#  learned on 2005-2018. Data = live, up to the latest trading day.
# =============================================================
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from datetime import date
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal
from scipy.optimize import minimize

st.set_page_config(page_title="Market Regime Dashboard", page_icon="🌤️", layout="centered")

# ---------------- Settings (same as the project) ----------------
ASSETS = ["SPY", "TLT", "GLD", "SHY"]          # stocks, long bonds, gold, cash-like
ASSET_LABELS = {"SPY": "US Stocks", "TLT": "Long Bonds", "GLD": "Gold", "SHY": "Cash"}
START = "2005-01-01"
MODEL_END = "2018-12-31"                       # the model only LEARNS from data up to here
CONFIRM = 5                                    # new regime must last 5 days before switching
REBOUND = 21                                   # in Crisis, if SPY rose over 21 days -> Normal portfolio
RISK_AVERSION = {"Conservative": 10, "Balanced": 4, "Aggressive": 1.5}
SIMPLE_RULE = {0: 1.0, 1: 0.5, 2: 0.0}         # share of SPY by regime, rest in cash (SHY)

NAMES  = {0: "Calm", 1: "Normal", 2: "Crisis"}
ICONS  = {0: "☀️", 1: "⛅", 2: "⛈️"}
COLORS = {0: "#2e7d32", 1: "#ef6c00", 2: "#c62828"}
MEANING = {
    0: "Markets are calm and rising steadily. Stay invested for growth.",
    1: "Markets are choppy. Hold a balanced mix of stocks, bonds and gold.",
    2: "Markets are under stress. Stay defensive and protect your money.",
}


# ---------------- Data (live, up to the latest trading day) ----------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_data():
    data = yf.download(ASSETS + ["^VIX"], start=START, auto_adjust=True, progress=False)["Close"]
    return data.rename(columns={"^VIX": "VIX"}).dropna()


# ---------------- Model functions (same as the notebook) ----------------
def hmm_realtime(model, X):
    """Day-by-day regime probabilities using ONLY past data (forward filter)."""
    fit = np.column_stack([multivariate_normal.logpdf(X, model.means_[k], model.covars_[k])
                           for k in range(model.n_components)])
    guess, out = model.startprob_, []
    for t in range(len(X)):
        p = np.log(guess + 1e-300) + fit[t]
        p = np.exp(p - p.max())
        p = p / p.sum()
        out.append(p)
        guess = p @ model.transmat_
    return np.array(out)


def best_portfolio(risk_matrix, risk_aversion, mu):
    """Maximize return - penalty for risk (no shorting, max 80% per asset)."""
    score = lambda w: -(w @ mu - risk_aversion / 2 * w @ risk_matrix @ w)
    res = minimize(score, x0=np.ones(4) / 4, bounds=[(0, 0.8)] * 4,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    w = res.x.clip(0)
    return pd.Series(w / w.sum(), index=ASSETS)


def confirm(reg, n):
    """Accept a new regime only after it appears n days in a row."""
    same = reg.rolling(n).min() == reg.rolling(n).max()
    return reg.where(same).ffill()


@st.cache_data(ttl=3600, show_spinner=False)
def run_model(data):
    prices = data[ASSETS]
    returns = prices.pct_change().dropna()

    # The 4 market-mood features (past data only)
    f = pd.DataFrame(index=data.index)
    f["ret_21"] = prices["SPY"].pct_change(21)
    f["vol_21"] = prices["SPY"].pct_change().rolling(21).std() * np.sqrt(252)
    f["drawdown"] = prices["SPY"] / prices["SPY"].cummax() - 1
    f["vix"] = data["VIX"]
    f = f.dropna()

    # Learn ONLY from 2005-2018 (same as the project's final model)
    tr = f.loc[:MODEL_END]
    sc = StandardScaler().fit(tr)
    X_tr, X_all = sc.transform(tr), sc.transform(f)
    hmm = GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42).fit(X_tr)

    # Name regimes by volatility: 0 = Calm, 2 = Crisis
    raw_tr = hmm.predict(X_tr)
    avg_vol = tr["vol_21"].groupby(raw_tr).mean().sort_values()
    hmap = {old: new for new, old in enumerate(avg_vol.index)}

    # Real-time regime every day up to today
    probs = hmm_realtime(hmm, X_all)
    hmm_reg = pd.Series(probs.argmax(axis=1), index=f.index).map(hmap)
    probs = pd.DataFrame(probs, index=f.index).rename(columns=hmap)[[0, 1, 2]]

    # Rebound rule, then the 5-day confirmation rule
    spy_up = prices["SPY"].pct_change(REBOUND).reindex(f.index) > 0
    signal = hmm_reg.copy()
    signal[(hmm_reg == 2) & spy_up] = 1
    conf = confirm(signal, CONFIRM).dropna().astype(int)

    # Portfolios: regime-specific risk, long-run average return (2005-2018)
    hind_tr = pd.Series(raw_tr, index=tr.index).map(hmap)
    tr_rets = returns.shift(-1).reindex(tr.index).dropna()
    tr_reg = hind_tr.reindex(tr_rets.index)
    mu = tr_rets.mean() * 252
    weights = {inv: pd.DataFrame({k: best_portfolio(tr_rets[tr_reg == k].cov() * 252, ra, mu) for k in NAMES}).T
               for inv, ra in RISK_AVERSION.items()}
    weights["Simple rule (stocks + cash)"] = pd.DataFrame(
        {k: pd.Series({"SPY": s, "TLT": 0.0, "GLD": 0.0, "SHY": 1 - s}) for k, s in SIMPLE_RULE.items()}).T

    return {"features": f, "conf": conf, "signal": signal, "hmm_reg": hmm_reg,
            "probs": probs, "weights": weights, "spy": prices["SPY"], "train_avg": tr.mean()}


PERIODS = {"1 year": 1, "5 years": 5, "10 years": 10, "All (since 2005)": None}


def regime_chart(spy, conf, years=1, mark_date=None):
    """SPY with the background coloured by regime, over the chosen period."""
    last = conf.index if years is None else conf.index[-252 * years:]
    s, c = spy.reindex(last), conf.reindex(last)
    fig = go.Figure()
    run_id = (c != c.shift()).cumsum()
    blocks = [block for _, block in c.groupby(run_id)]
    for j, block in enumerate(blocks):
        k = int(block.iloc[0])
        # each coloured band ends exactly where the next one starts (no white gaps over weekends)
        end = blocks[j + 1].index[0] if j + 1 < len(blocks) else block.index[-1] + pd.Timedelta(days=1)
        fig.add_vrect(x0=block.index[0], x1=end,
                      fillcolor=COLORS[k], opacity=0.18, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color="#1f2937", width=1.8),
                             name="S&P 500 (SPY)", hovertemplate="%{x|%b %d, %Y}<br>$%{y:.2f}<extra></extra>"))
    for k in NAMES:   # legend entries for the colours
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{ICONS[k]} {NAMES[k]}",
                                 marker=dict(size=12, color=COLORS[k], symbol="square", opacity=0.5)))
    if mark_date is not None and mark_date in s.index:   # highlight the looked-up date
        fig.add_vline(x=mark_date, line=dict(color="#1d4ed8", width=2, dash="dash"))
        fig.add_trace(go.Scatter(x=[mark_date], y=[s[mark_date]], mode="markers", name="Looked-up date",
                                 marker=dict(size=11, color="#1d4ed8", line=dict(color="white", width=2))))
    label = "the last 12 months" if years == 1 else ("all years since 2005" if years is None else f"the last {years} years")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10),
                      title=f"S&P 500 over {label}, coloured by market regime",
                      legend=dict(orientation="h", y=-0.15), yaxis_title="SPY price ($)",
                      plot_bgcolor="white", hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eeeeee", type="log" if (years is None or years >= 10) else "linear")
    return fig


def regime_card(k, day, days_in, run_start, crisis_prob, title, big=True):
    """Coloured box with the regime of a given day."""
    size = 42 if big else 30
    st.markdown(
        f"""
        <div style="background:{COLORS[k]};border-radius:14px;padding:{22 if big else 16}px 26px;color:white;margin:8px 0 14px 0">
          <div style="font-size:15px;opacity:.9">{title} · {day:%A, %B %d, %Y}</div>
          <div style="font-size:{size}px;font-weight:700;line-height:1.2">{ICONS[k]} {NAMES[k].upper()}</div>
          <div style="font-size:16px;margin-top:4px">{MEANING[k]}</div>
          <div style="font-size:14px;opacity:.9;margin-top:10px">
            In this regime for {days_in} trading days (since {run_start:%b %d, %Y}) ·
            Crisis probability that day: {crisis_prob:.0%}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def regime_on(conf, day):
    """Regime facts for one trading day, using only data up to that day."""
    c = conf.loc[:day]
    k = int(c.iloc[-1])
    run_start = c.index[(c != c.shift())][-1]
    changed = len(c) > 1 and c.iloc[-1] != c.iloc[-2]
    return k, run_start, len(c.loc[run_start:]), changed


def show_weights(w):
    cols = st.columns(4)
    for col, a in zip(cols, ASSETS):
        col.metric(f"{ASSET_LABELS[a]} ({a})", f"{w[a]:.0%}")


# ======================= PAGE =======================
st.title("🌤️ Market Regime Dashboard")
st.caption("What is the market's weather today, and what should I hold?")

if st.button("🔍  Check today's market", type="primary", width="stretch"):
    load_data.clear()                 # always fetch the newest prices when the button is clicked
    st.session_state.checked = True

if not st.session_state.get("checked"):
    st.info("Click the button to download the latest market data and get today's decision.")
    st.stop()

with st.spinner("Downloading the latest prices and reading the market..."):
    try:
        data = load_data()
        res = run_model(data)
    except Exception as e:
        st.error(f"Could not load market data right now. Please try again in a minute. ({e})")
        st.stop()

conf, signal, probs, f = res["conf"], res["signal"], res["probs"], res["features"]
today = conf.index[-1]
today_k, run_start, days_in, changed_today = regime_on(conf, today)

# ---------- 1) Today's regime ----------
regime_card(today_k, today, days_in, run_start, probs[2].iloc[-1], "Market regime · data as of")
if today.date() == date.today():
    st.caption("Note: today's prices may still be changing while the market is open. The cleanest reading is before the market opens.")

# ---------- 2) What to do today ----------
st.subheader("What to do today")
if changed_today:
    st.warning(f"🔁 **The regime changed today.** Rebalance to the {NAMES[today_k]} portfolio below.")
else:
    st.success(f"✅ **No change today.** Keep your current {NAMES[today_k]} portfolio. No trade needed.")

# Early warning: the model is seeing a different regime but it is not confirmed yet
pending = int(signal.iloc[-1])
if pending != today_k:
    streak = int((signal[::-1] != pending).values.argmax())
    st.info(f"👀 **Early warning:** the model has seen **{NAMES[pending]}** for {streak} of the "
            f"{CONFIRM} days needed to switch. Nothing to do yet.")
if res["hmm_reg"].iloc[-1] == 2 and today_k == 1:
    st.info("📈 **Rebound rule active:** the model sees stress, but the market has risen over the last month, "
            "so the Normal portfolio is held.")

investor = st.radio("Investor type", list(res["weights"].keys()), index=1, horizontal=True)
show_weights(res["weights"][investor].loc[today_k])

# ---------- 3) The main visual ----------
period = st.radio("Chart period", list(PERIODS.keys()), index=0, horizontal=True)
chart_slot = st.empty()        # the chart is drawn here, after the date tool below is read

# ---------- 4) Time machine: look up any past date ----------
st.subheader("🔎 Look up any past date")
st.caption("See what the dashboard would have said on any day since 2005. "
           "Try a crisis: Oct 10, 2008 · Mar 16, 2020 · Jun 16, 2022.")
first_day = conf.index[0].date()
picked = st.date_input("Choose a date", value=date(2020, 3, 16), min_value=first_day, max_value=today.date(),
                       format="YYYY-MM-DD")
looked_up = None
if picked is not None:
    day = conf.index[conf.index <= pd.Timestamp(picked)][-1]          # last trading day on or before the date
    looked_up = day
    if day.date() != picked:
        st.info(f"📅 {picked:%A, %B %d, %Y} was not a trading day (weekend or market holiday). "
                f"Showing the last market close before it: **{day:%A, %B %d, %Y}**.")
    k, rs, din, ch = regime_on(conf, day)
    regime_card(k, day, din, rs, probs[2].loc[day], "Regime on", big=False)
    if ch:
        st.warning(f"🔁 The regime changed on this day: rebalance to the {NAMES[k]} portfolio.")
    else:
        st.success(f"✅ No change on this day: keep the {NAMES[k]} portfolio.")
    st.markdown(f"**What to hold ({investor}):**")
    show_weights(res["weights"][investor].loc[k])

    # What happened next (NOT known on that day, shown only to judge the call)
    spy = res["spy"]
    after = spy.loc[day:]
    nxt = {}
    for label, n in [("1 month later", 21), ("3 months later", 63), ("1 year later", 252)]:
        nxt[label] = f"{after.iloc[n] / after.iloc[0] - 1:+.1%}" if len(after) > n else "not yet known"
    st.markdown("**What the S&P 500 did next** (not known on that day):  " +
                "  ·  ".join(f"{a}: {b}" for a, b in nxt.items()))
    if day <= pd.Timestamp(MODEL_END):
        st.caption("⚠️ Dates up to 2018 are inside the model's learning period, so they are not a fair test. "
                   "Dates from 2019 onward are true out-of-sample.")

# draw the chart now that we know the looked-up date
with chart_slot.container():
    st.plotly_chart(regime_chart(res["spy"], conf, PERIODS[period], looked_up), width="stretch")

# ---------- Details (collapsed) ----------
with st.expander("Today's market conditions"):
    t = pd.DataFrame({
        "Today": [f"{f['ret_21'].iloc[-1]:+.1%}", f"{f['vol_21'].iloc[-1]:.1%}",
                  f"{f['drawdown'].iloc[-1]:.1%}", f"{f['vix'].iloc[-1]:.1f}"],
        "Normal day (2005-2018 avg)": [f"{res['train_avg']['ret_21']:+.1%}", f"{res['train_avg']['vol_21']:.1%}",
                                       f"{res['train_avg']['drawdown']:.1%}", f"{res['train_avg']['vix']:.1f}"],
    }, index=["S&P 500 return, last month", "S&P 500 volatility, last month",
              "S&P 500 below its peak", "VIX (fear index)"])
    st.table(t)

with st.expander("How this works"):
    st.markdown(f"""
- **Regimes:** a Hidden Markov Model reads 4 signals every day (1-month return, 1-month volatility,
  distance below the peak, VIX) and labels the market **Calm**, **Normal** or **Crisis**, using only past data.
- **Rules:** a new regime must last **{CONFIRM} trading days** before the portfolio changes; in Crisis, if the
  S&P 500 has risen over the last **{REBOUND} days**, the Normal portfolio is held (to catch the rebound).
- **Portfolios:** optimized for each regime and investor type from 2005-2018 data (max 80% in any asset).
- **Tested:** on unseen data 2019-2026 after 0.10% trading costs. The aggressive strategy cut the worst loss
  from -34% to -20% versus buy-and-hold, but earned less in the strong bull market (12% vs 16% per year).
""")

st.caption("Capstone project by Shreem Patel · Data: Yahoo Finance · Educational tool, not financial advice.")

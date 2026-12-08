import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import timezone

st.set_page_config(page_title="Market Strategy Lab", page_icon="📊", layout="wide")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

MARKETS = {
    "Gold / XAUUSD": "XAUUSD", "EUR/USD": "EURUSD", "Bitcoin": "BTCUSDT",
    "Nvidia": "NVDA", "SPY": "SPY", "Nasdaq 100": "NDX", "S&P 500": "SPX"
}
TIMEFRAMES = {"5-minute":"5min", "15-minute":"15min", "30-minute":"30min",
              "1-hour":"1h", "4-hour":"4h", "Daily":"1D"}
BASE_COLUMNS = ["open","high","low","close","volume"]

st.markdown("""
<style>
.block-container {padding-top:1.2rem; padding-bottom:2rem; max-width:1400px}
[data-testid="stMetric"] {background:rgba(120,120,120,.08); padding:12px; border-radius:10px}
</style>
""", unsafe_allow_html=True)

st.title("📊 MARKET STRATEGY LAB")
st.caption("Online quantitative research workspace • Historical data • Rule-based strategy validation")

with st.sidebar:
    st.header("Research workspace")
    selected_market = st.selectbox("Market", list(MARKETS))
    symbol = MARKETS[selected_market]
    base_tf = st.selectbox("Backtest execution timeframe", list(TIMEFRAMES), index=0)
    st.divider()
    st.caption("This is a research application. It does not place live trades.")

tabs = st.tabs(["Data Centre", "Strategy Builder", "Backtest Results", "Research Notes"])

def load_csv(file):
    df = pd.read_csv(file)
    df.columns = [str(c).strip().lower() for c in df.columns]
    aliases = {"datetime":"timestamp","date":"timestamp","time":"timestamp",
               "tick_volume":"volume","vol":"volume"}
    df = df.rename(columns={k:v for k,v in aliases.items() if k in df.columns})
    needed = ["timestamp","open","high","low","close"]
    missing = [x for x in needed if x not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    if "volume" not in df: df["volume"] = np.nan
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    for c in BASE_COLUMNS: df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamp","open","high","low","close"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    return df[BASE_COLUMNS]

def load_saved(sym):
    p = DATA_DIR / f"{sym}.parquet"
    if p.exists(): return pd.read_parquet(p)
    p = DATA_DIR / f"{sym}.csv"
    if p.exists(): return load_csv(p)
    return None

def indicators(df):
    x = df.copy()
    x["sma20"] = x.close.rolling(20).mean()
    x["sma50"] = x.close.rolling(50).mean()
    x["ema20"] = x.close.ewm(span=20, adjust=False).mean()
    x["ema50"] = x.close.ewm(span=50, adjust=False).mean()
    mid = x.close.rolling(20).mean()
    sd = x.close.rolling(20).std(ddof=0)
    x["bb_mid"] = mid
    x["bb_upper"] = mid + 2*sd
    x["bb_lower"] = mid - 2*sd
    x["bb_percent"] = (x.close-x.bb_lower)/(x.bb_upper-x.bb_lower).replace(0,np.nan)
    typical = (x.high+x.low+x.close)/3
    # Session/day VWAP, reset at UTC date boundary
    pv = typical*x.volume.fillna(0)
    day = x.index.floor("D")
    x["vwap"] = pv.groupby(day).cumsum()/x.volume.fillna(0).groupby(day).cumsum().replace(0,np.nan)
    delta = x.close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    x["rsi14"] = 100 - 100/(1 + gain/loss.replace(0,np.nan))
    x["vol_sma20"] = x.volume.rolling(20).mean()
    x["volume_ratio"] = x.volume/x.vol_sma20.replace(0,np.nan)
    x["range_high20"] = x.high.shift(1).rolling(20).max()
    x["range_low20"] = x.low.shift(1).rolling(20).min()
    # Candle-direction delta proxy only. Not exchange bid/ask delta.
    x["delta_proxy"] = np.sign(x.close-x.open)*x.volume
    x["delta_proxy_sma20"] = x.delta_proxy.rolling(20).mean()
    # Pivot-style liquidity references and structure break proxies
    x["swing_high"] = x.high.shift(1).rolling(10).max()
    x["swing_low"] = x.low.shift(1).rolling(10).min()
    x["bullish_bos_proxy"] = (x.close > x.swing_high).astype(int)
    x["bearish_bos_proxy"] = (x.close < x.swing_low).astype(int)
    x["sweep_high_proxy"] = ((x.high > x.swing_high) & (x.close < x.swing_high)).astype(int)
    x["sweep_low_proxy"] = ((x.low < x.swing_low) & (x.close > x.swing_low)).astype(int)
    return x

FEATURES = ["open","high","low","close","volume","sma20","sma50","ema20","ema50",
            "bb_mid","bb_upper","bb_lower","bb_percent","vwap","rsi14","vol_sma20",
            "volume_ratio","range_high20","range_low20","delta_proxy","delta_proxy_sma20",
            "swing_high","swing_low","bullish_bos_proxy","bearish_bos_proxy",
            "sweep_high_proxy","sweep_low_proxy"]

def resample_ohlcv(df, rule):
    return df.resample(rule, label="right", closed="right").agg(
        {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
    ).dropna(subset=["open","high","low","close"])

def build_frames(raw, base_rule):
    base = indicators(resample_ohlcv(raw, base_rule))
    frames = {}
    for label, rule in TIMEFRAMES.items():
        if rule == base_rule:
            frames[label] = base
        else:
            higher = indicators(resample_ohlcv(raw, rule))
            # A higher-timeframe candle becomes available only at its closing timestamp.
            aligned = higher.reindex(base.index, method="ffill")
            frames[label] = aligned
    return base, frames

def condition_series(frames, spec, base_index):
    tf, left, op, kind, right = spec
    frame = frames[tf]
    a = frame[left].reindex(base_index, method="ffill")
    b = frame[right].reindex(base_index, method="ffill") if kind == "Indicator" else float(right)
    if op == "Greater than": out = a > b
    elif op == "Less than": out = a < b
    elif op == "Crosses above":
        prev_b = b.shift(1) if isinstance(b,pd.Series) else b
        out = (a > b) & (a.shift(1) <= prev_b)
    else:
        prev_b = b.shift(1) if isinstance(b,pd.Series) else b
        out = (a < b) & (a.shift(1) >= prev_b)
    return out.fillna(False)

def rule_editor(title, key):
    st.markdown(f"**{title}**")
    count = st.number_input(f"Number of conditions in {title.lower()}", 1, 6, 2, key=key+"_n")
    join = st.radio(f"Combine {title.lower()} conditions using", ["AND","OR"], horizontal=True, key=key+"_join")
    specs=[]
    for i in range(int(count)):
        with st.container(border=True):
            st.caption(f"Condition {i+1}")
            c = st.columns([1,1.2,1.1,1,1.2])
            tf = c[0].selectbox("Timeframe", list(TIMEFRAMES), key=f"{key}_{i}_tf")
            left = c[1].selectbox("Indicator / field", FEATURES, key=f"{key}_{i}_left")
            op = c[2].selectbox("Operator", ["Greater than","Less than","Crosses above","Crosses below"], key=f"{key}_{i}_op")
            kind = c[3].selectbox("Right side", ["Indicator","Number"], key=f"{key}_{i}_kind")
            if kind == "Indicator":
                right = c[4].selectbox("Compare with", FEATURES, key=f"{key}_{i}_right")
            else:
                right = c[4].number_input("Value", value=0.0, key=f"{key}_{i}_value")
            specs.append((tf,left,op,kind,right))
    return specs, join

def combine_rules(frames, specs, join, index):
    series=[condition_series(frames,s,index) for s in specs]
    out=series[0]
    for s in series[1:]:
        out = (out & s) if join=="AND" else (out | s)
    return out

def run_backtest(base, long_in, long_out, short_in, short_out, capital, fee, slip, rr, stop_pct):
    n=len(base)
    pos=np.zeros(n)
    entries=[]
    trade_rows=[]
    current=0
    entry_price=0.0
    stop=target=np.nan
    for i in range(1,n):
        o,h,l,c = base.iloc[i][["open","high","low","close"]]
        exit_reason=None
        if current==1:
            if l<=stop: exit_reason="Stop"
            elif h>=target: exit_reason="Target"
            elif bool(long_out.iloc[i]): exit_reason="Rule"
        elif current==-1:
            if h>=stop: exit_reason="Stop"
            elif l<=target: exit_reason="Target"
            elif bool(short_out.iloc[i]): exit_reason="Rule"
        if current!=0 and exit_reason:
            # Conservative fill: stop/target at their levels, rule exits at close.
            exit_price = stop if exit_reason=="Stop" else target if exit_reason=="Target" else c
            gross=(exit_price/entry_price-1)*current
            net=gross-2*(fee+slip)
            trade_rows.append({"Entry time":entry_time,"Exit time":base.index[i],
                "Side":"Long" if current==1 else "Short","Entry":entry_price,
                "Exit":exit_price,"Exit reason":exit_reason,"Return %":net*100})
            current=0
        if current==0:
            if bool(long_in.iloc[i]):
                current=1; entry_price=float(c); entry_time=base.index[i]
                risk=entry_price*stop_pct
                stop=entry_price-risk; target=entry_price+risk*rr
            elif bool(short_in.iloc[i]):
                current=-1; entry_price=float(c); entry_time=base.index[i]
                risk=entry_price*stop_pct
                stop=entry_price+risk; target=entry_price-risk*rr
        pos[i]=current
    if current!=0:
        c=float(base.close.iloc[-1])
        gross=(c/entry_price-1)*current
        trade_rows.append({"Entry time":entry_time,"Exit time":base.index[-1],
            "Side":"Long" if current==1 else "Short","Entry":entry_price,"Exit":c,
            "Exit reason":"End of data","Return %":(gross-2*(fee+slip))*100})
    # Position held from signal candle close; returns begin on next bar.
    position=pd.Series(pos,index=base.index).shift(1).fillna(0)
    gross_returns=base.close.pct_change().fillna(0)*position
    turnover=position.diff().abs().fillna(position.abs())
    net_returns=gross_returns-turnover*(fee+slip)
    equity=capital*(1+net_returns).cumprod()
    trades=pd.DataFrame(trade_rows)
    wins=(trades["Return %"]>0).sum() if len(trades) else 0
    gp=trades.loc[trades["Return %"]>0,"Return %"].sum() if len(trades) else 0
    gl=abs(trades.loc[trades["Return %"]<0,"Return %"].sum()) if len(trades) else 0
    dd=equity/equity.cummax()-1
    metrics={"Trades":len(trades),"Win rate %":wins/len(trades)*100 if len(trades) else 0,
        "Net return %":(equity.iloc[-1]/capital-1)*100,
        "Profit factor":gp/gl if gl else (np.inf if gp else 0),
        "Max drawdown %":abs(dd.min())*100,"Final equity":equity.iloc[-1],
        "Expectancy %":trades["Return %"].mean() if len(trades) else 0}
    return equity,trades,metrics

with tabs[0]:
    st.header("Historical Data Centre")
    st.write(f"Selected instrument: **{selected_market} ({symbol})**")
    st.info("Import your own licensed OHLCV data to begin. This package does not bundle five years of market data; those datasets are too large and may be subject to vendor licensing.")
    up=st.file_uploader("Upload CSV for selected instrument",type=["csv"],key="data_upload")
    if up:
        try:
            raw=load_csv(up)
            raw.to_csv(DATA_DIR/f"{symbol}.csv")
            st.success(f"Imported {len(raw):,} candles. {raw.index.min()} to {raw.index.max()}.")
        except Exception as e: st.error(str(e))
    raw=load_saved(symbol)
    if raw is not None:
        st.metric("Stored candles",f"{len(raw):,}")
        st.write(f"Coverage: {raw.index.min()} — {raw.index.max()}")
        st.write("Detected interval (median):", str(raw.index.to_series().diff().median()))
        st.dataframe(raw.tail(10),use_container_width=True)
        st.download_button("Download imported data CSV",raw.to_csv().encode(),f"{symbol}_historical.csv","text/csv")
    else:
        st.warning("No dataset stored for this market yet.")
    with st.expander("CSV requirements and data cautions"):
        st.markdown("""
Required headers: `timestamp, open, high, low, close`; optional `volume`.
- Use consistent timestamps and one provider/feed per instrument.
- Gold and spot-FX volume is usually tick volume, not centralized traded volume.
- Candle-direction delta is only a rough proxy; true bid/ask delta requires suitable trade or bid/ask data.
- Liquidity sweeps and BOS/CHOCH in this MVP are explicitly labelled proxies, not verified institutional order flow.
""")

with tabs[1]:
    st.header("Strategy Builder")
    raw=load_saved(symbol)
    if raw is None:
        st.warning("Import historical data in the Data Centre first.")
    else:
        base_rule=TIMEFRAMES[base_tf]
        base,frames=build_frames(raw,base_rule)
        st.caption(f"Execution candles: {len(base):,} | {base.index.min()} to {base.index.max()} | Rule conditions can reference different timeframes.")
        st.subheader("Long setup")
        li, lij=rule_editor("Long entry", "long_entry")
        lo, loj=rule_editor("Long exit", "long_exit")
        st.subheader("Short setup")
        si, sij=rule_editor("Short entry", "short_entry")
        so, soj=rule_editor("Short exit", "short_exit")
        st.subheader("Risk and execution assumptions")
        a,b,c,d=st.columns(4)
        capital=a.number_input("Starting capital",100.0,100000000.0,10000.0,step=500.0)
        fee=b.number_input("Commission per side (%)",0.0,5.0,0.02,step=0.01)/100
        slip=c.number_input("Slippage per side (%)",0.0,5.0,0.01,step=0.01)/100
        rr=d.number_input("Risk/reward target",0.25,20.0,2.0,step=0.25)
        stop_pct=st.number_input("Stop distance (% of entry price)",0.05,20.0,1.0,step=0.05)/100
        if st.button("🚀 Run strategy validation",type="primary",use_container_width=True):
            long_in=combine_rules(frames,li,lij,base.index)
            long_out=combine_rules(frames,lo,loj,base.index)
            short_in=combine_rules(frames,si,sij,base.index)
            short_out=combine_rules(frames,so,soj,base.index)
            equity,trades,metrics=run_backtest(base,long_in,long_out,short_in,short_out,capital,fee,slip,rr,stop_pct)
            st.session_state["result"]={"equity":equity,"trades":trades,"metrics":metrics,"symbol":symbol,"tf":base_tf}
            st.success("Backtest completed. Review assumptions and inspect the trade list.")
        st.caption("Rules are evaluated on completed candles. Higher-timeframe values are aligned only after their candle closes to reduce look-ahead bias.")

with tabs[2]:
    st.header("Backtest Results")
    result=st.session_state.get("result")
    if not result:
        st.info("Run a backtest in Strategy Builder to see results here.")
    else:
        m=result["metrics"]
        cards=st.columns(4)
        for col,k,fmt in zip(cards,["Trades","Win rate %","Net return %","Profit factor"],["{:,.0f}","{:.2f}%","{:.2f}%","{:.2f}"]):
            col.metric(k,fmt.format(m[k]))
        cards2=st.columns(3)
        cards2[0].metric("Maximum drawdown",f"{m['Max drawdown %']:.2f}%")
        cards2[1].metric("Final equity",f"{m['Final equity']:,.2f}")
        cards2[2].metric("Expectancy / trade",f"{m['Expectancy %']:.3f}%")
        fig,ax=plt.subplots(figsize=(11,4))
        ax.plot(result["equity"].index,result["equity"].values)
        ax.set_title("Equity curve"); ax.set_ylabel("Equity"); ax.grid(alpha=.25)
        st.pyplot(fig,use_container_width=True)
        st.dataframe(result["trades"],use_container_width=True)
        st.download_button("Download trades CSV",result["trades"].to_csv(index=False).encode(),f"{result['symbol']}_trades.csv","text/csv")
        st.download_button("Download equity CSV",result["equity"].rename("equity").to_csv().encode(),f"{result['symbol']}_equity.csv","text/csv")

with tabs[3]:
    st.header("Research Notes & Roadmap")
    st.markdown("""
### Included in this build
- Seven requested instruments in the market selector.
- CSV historical data import and persistence within the deployed app's writable storage.
- 5m, 15m, 30m, 1h, 4h and daily aggregation from imported data.
- Multi-condition rules combined with AND / OR.
- Each rule can reference its own timeframe.
- SMA, EMA, RSI, VWAP, Bollinger Bands, volume ratio, range levels, delta proxy, swing levels, BOS and liquidity-sweep proxies.
- Long and short rules, configurable commission, slippage, stop distance and risk/reward.
- Equity curve, trades, win rate, profit factor, drawdown and expectancy.

### Next engineering stages
1. Connect a licensed historical-data provider for five-year intraday history across all symbols.
2. Move datasets and strategy records into persistent cloud object storage / database (Supabase or equivalent).
3. Add true bid/ask trade delta and order-book/order-flow data where available.
4. Improve execution simulation: spread, intrabar sequencing, gaps, partial fills, financing/funding, dividends, splits and futures rolls.
5. Add walk-forward and out-of-sample testing, parameter sweeps, Monte Carlo, multi-market ranking and side-by-side comparisons.

### Important limitations
This is an early research MVP, not a broker execution system. Candle-based delta is only a proxy. BOS/CHOCH and liquidity sweeps are rule-based approximations. The backtester uses simplified fills and does not yet support arbitrary Python strategies or full institutional order-flow reconstruction. Verify results independently before risking capital.
""")

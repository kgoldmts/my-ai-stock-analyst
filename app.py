
import datetime
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ULTIMATE AI Stock Analyst",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background-color: #0B0E14;
    color: #E8EDF5;
}
[data-testid="stSidebar"] {
    background-color: #111722;
}
[data-testid="stMetric"] {
    background-color: #151C28;
    border: 1px solid #273347;
    padding: 14px;
    border-radius: 10px;
}
[data-testid="stMetricValue"] {
    color: #00D4AA;
}
.stButton button {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 ULTIMATE AI STOCK ANALYST")
st.caption("Professional Stock Research & Portfolio Dashboard")


# ==================================================
# 2. DATA LOADING
# ==================================================

@st.cache_data(ttl=900)
def load_history(ticker):
    df = yf.Ticker(ticker).history(period="10y")
    if df.empty:
        raise ValueError("No stock data available")
    return df


@st.cache_data(ttl=3600)
def load_info(ticker):
    return yf.Ticker(ticker).info or {}


@st.cache_data(ttl=900)
def load_news(ticker):
    return yf.Ticker(ticker).news or []


@st.cache_data(ttl=3600)
def load_financials(ticker):
    return yf.Ticker(ticker).financials


@st.cache_data(ttl=3600)
def load_balance(ticker):
    return yf.Ticker(ticker).balance_sheet


@st.cache_data(ttl=3600)
def load_cashflow(ticker):
    return yf.Ticker(ticker).cashflow


@st.cache_data(ttl=3600)
def load_dividends(ticker):
    return yf.Ticker(ticker).dividends


def safe(func, *args, default=None):
    try:
        result = func(*args)
        return default if result is None else result
    except Exception:
        return default


# ==================================================
# 3. COMMON FUNCTIONS
# ==================================================

def fmt(value, scale=1, suffix=""):
    try:
        if value is None or not np.isfinite(float(value)):
            return "N/A"
        return f"{float(value) * scale:,.2f}{suffix}"
    except (ValueError, TypeError):
        return "N/A"


def trim(df, period):
    offsets = {
        "3mo": {"months": 3},
        "6mo": {"months": 6},
        "1y": {"years": 1},
        "2y": {"years": 2},
        "5y": {"years": 5},
        "10y": {"years": 10}
    }

    if df.empty or period == "MAX":
        return df

    return df[
        df.index >= df.index[-1] -
        pd.DateOffset(**offsets[period])
    ]


# ==================================================
# 4. TECHNICAL INDICATORS
# ==================================================

def add_indicators(df):
    df = df.copy()

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # Moving Averages
    for n in [10, 20, 50, 60, 100, 200]:
        df[f"MA{n}"] = close.rolling(n).mean()

    # Exponential Moving Averages
    for n in [9, 12, 21, 26, 50]:
        df[f"EMA{n}"] = close.ewm(
            span=n,
            adjust=False
        ).mean()

    # Bollinger Bands
    std = close.rolling(20).std()

    df["BB_MID"] = df["MA20"]
    df["BB_UP"] = df["MA20"] + 2 * std
    df["BB_LOW"] = df["MA20"] - 2 * std

    # RSI - Wilder Method
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - 100 / (1 + rs)

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "RSI"
    ] = 50

    # MACD
    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["MACD_HIST"] = (
        df["MACD"] - df["MACD_SIGNAL"]
    )

    # ATR
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    # ADX
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0
        ),
        index=df.index
    )

    atr = df["ATR"].replace(0, np.nan)

    df["PLUS_DI"] = (
        100 * plus_dm.ewm(
            alpha=1 / 14,
            adjust=False
        ).mean() / atr
    )

    df["MINUS_DI"] = (
        100 * minus_dm.ewm(
            alpha=1 / 14,
            adjust=False
        ).mean() / atr
    )

    dx = (
        100 * (df["PLUS_DI"] - df["MINUS_DI"]).abs()
        / (
            df["PLUS_DI"] + df["MINUS_DI"]
        ).replace(0, np.nan)
    )

    df["ADX"] = dx.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    # Stochastic
    lowest = low.rolling(14).min()
    highest = high.rolling(14).max()

    denominator = (highest - lowest).replace(
        0, np.nan
    )

    df["STOCH_K"] = (
        100 * (close - lowest) / denominator
    )

    df["STOCH_D"] = df["STOCH_K"].rolling(3).mean()

    # 20-day VWAP approximation
    typical = (high + low + close) / 3

    df["VWAP20"] = (
        (typical * volume).rolling(20).sum()
        / volume.rolling(20).sum().replace(0, np.nan)
    )

    # Volume indicators
    df["VOL_MA20"] = volume.rolling(20).mean()

    df["REL_VOLUME"] = (
        volume / df["VOL_MA20"].replace(0, np.nan)
    )

    df["RETURN"] = close.pct_change()

    # Golden Cross / Death Cross
    df["GOLDEN_CROSS"] = (
        (df["MA50"] > df["MA200"]) &
        (df["MA50"].shift(1) <= df["MA200"].shift(1))
    )

    df["DEATH_CROSS"] = (
        (df["MA50"] < df["MA200"]) &
        (df["MA50"].shift(1) >= df["MA200"].shift(1))
    )

    return df


# ==================================================
# 5. SUPPORT & RESISTANCE
# ==================================================

def get_support_resistance(df):
    recent = df.tail(20)

    if recent.empty:
        return None, None

    support = float(recent["Low"].min())
    resistance = float(recent["High"].max())

    return support, resistance


# ==================================================
# 6. BACKTESTING PERFORMANCE
# ==================================================

def performance_stats(returns):
    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if returns.empty:
        return {}

    equity = (1 + returns).cumprod()

    total = equity.iloc[-1] - 1

    years = len(returns) / 252

    cagr = (
        equity.iloc[-1] ** (1 / years) - 1
        if years > 0 and equity.iloc[-1] > 0
        else -1
    )

    drawdown = equity / equity.cummax() - 1

    mdd = drawdown.min()

    volatility = returns.std() * np.sqrt(252)

    sharpe = (
        returns.mean() / returns.std() * np.sqrt(252)
        if returns.std() > 0
        else 0
    )

    return {
        "equity": equity,
        "total": total,
        "cagr": cagr,
        "mdd": mdd,
        "volatility": volatility,
        "sharpe": sharpe
    }

# ==================================================
# 7. SIDEBAR & ANALYSIS SETTINGS
# ==================================================

st.sidebar.title("⚙️ ANALYSIS CONTROL")

st.session_state.setdefault("ticker", "AAPL")


def pick(symbol):
    st.session_state.ticker = symbol


quick = st.sidebar.columns(3)

for i, symbol in enumerate([
    "AAPL", "MSFT", "NVDA",
    "GOOGL", "AMZN", "TSLA"
]):
    quick[i % 3].button(
        symbol,
        on_click=pick,
        args=(symbol,),
        use_container_width=True
    )

ticker = st.sidebar.text_input(
    "Stock Ticker",
    key="ticker"
).upper().strip()

period = st.sidebar.selectbox(
    "Analysis Period",
    ["3mo", "6mo", "1y", "2y", "5y", "10y", "MAX"],
    index=2
)

if st.sidebar.button("🔄 Refresh Market Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.divider()

st.sidebar.caption("ULTIMATE STOCK ANALYST")
st.sidebar.caption("Yahoo Finance Data")


# ==================================================
# 8. LOAD MARKET DATA
# ==================================================

if not ticker:
    st.warning("Please enter a stock ticker.")
    st.stop()

with st.spinner(f"Loading {ticker} market data..."):

    full = safe(
        load_history,
        ticker,
        default=pd.DataFrame()
    )

    info = safe(
        load_info,
        ticker,
        default={}
    )

if full.empty:
    st.error(
        "Stock data unavailable. "
        "Please check the ticker symbol."
    )
    st.stop()

full = add_indicators(full)

hist = trim(full, period)

if hist.empty:
    st.error("Not enough historical data.")
    st.stop()

last = full.iloc[-1]

price = float(last["Close"])

previous = (
    float(full["Close"].iloc[-2])
    if len(full) > 1
    else price
)

change = (
    (price / previous - 1) * 100
    if previous != 0
    else 0
)

currency = info.get("currency", "USD")
company = info.get("shortName", ticker)


# ==================================================
# 9. MAIN NAVIGATION
# ==================================================

tabs = st.tabs([
    "🏠 Dashboard",
    "📊 Technical Analysis",
    "🤖 AI Analysis",
    "🔍 Stock Screener",
    "💼 Portfolio",
    "🧪 Backtesting",
    "💰 Financials",
    "📰 News & Events"
])


# ==================================================
# TAB 1 - DASHBOARD
# ==================================================

with tabs[0]:

    st.header(f"🏢 {company} ({ticker})")

    st.caption(
        f"Market overview | {period} | {currency}"
    )

    m = st.columns(5)

    m[0].metric(
        "Latest Price",
        f"{currency} {price:,.2f}",
        f"{change:+.2f}%"
    )

    market_cap = info.get("marketCap")

    m[1].metric(
        "Market Cap",
        (
            f"{market_cap / 1e9:,.2f} B"
            if market_cap else "N/A"
        )
    )

    m[2].metric(
        "PER",
        fmt(info.get("trailingPE"))
    )

    m[3].metric(
        "PBR",
        fmt(info.get("priceToBook"))
    )

    m[4].metric(
        "ROE",
        fmt(
            info.get("returnOnEquity"),
            100,
            "%"
        )
    )

    year = trim(full, "1y")

    low = year["Low"].min()
    high = year["High"].max()

    position = (
        (price - low) / (high - low) * 100
        if high > low
        else None
    )

    c = st.columns(4)

    c[0].metric("52W High", fmt(high))
    c[1].metric("52W Low", fmt(low))

    c[2].metric(
        "52W Position",
        fmt(position, suffix="%")
    )

    c[3].metric(
        "Dividend Yield",
        fmt(
            info.get("dividendYield"),
            100,
            "%"
        )
    )

    st.divider()

    st.subheader("📈 Stock Price Overview")

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=hist.index,
            open=hist["Open"],
            high=hist["High"],
            low=hist["Low"],
            close=hist["Close"],
            name="Price"
        )
    )

    for col, color in [
        ("MA20", "#00D4AA"),
        ("MA50", "#F5B942"),
        ("MA200", "#E76F51")
    ]:

        fig.add_trace(
            go.Scatter(
                x=hist.index,
                y=hist[col],
                name=col,
                line=dict(
                    color=color,
                    width=1.5
                )
            )
        )

    fig.update_layout(
        template="plotly_dark",
        height=600,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=30, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("📊 Technical Snapshot")

    c = st.columns(4)

    c[0].metric("RSI (14)", fmt(last["RSI"]))
    c[1].metric("ADX (14)", fmt(last["ADX"]))
    c[2].metric("ATR (14)", fmt(last["ATR"]))

    c[3].metric(
        "Relative Volume",
        fmt(last["REL_VOLUME"], suffix="x")
    )

    support, resistance = get_support_resistance(hist)

    st.subheader("Support & Resistance")

    c = st.columns(3)

    c[0].metric("Support", fmt(support))
    c[1].metric("Current Price", fmt(price))
    c[2].metric("Resistance", fmt(resistance))

    st.caption(
        "Support and resistance are based on recent "
        "20-trading-day highs and lows."
    )

    st.subheader("🏢 Company Information")

    c = st.columns(3)

    c[0].write(
        f"**Sector:** {info.get('sector', 'N/A')}"
    )

    c[1].write(
        f"**Industry:** {info.get('industry', 'N/A')}"
    )

    c[2].write(
        f"**Country:** {info.get('country', 'N/A')}"
    )

    with st.expander("Company Description"):

        st.write(
            info.get(
                "longBusinessSummary",
                "Company description unavailable."
            )
        )


# ==================================================
# TAB 2 - TECHNICAL ANALYSIS
# ==================================================

with tabs[1]:

    st.header("📊 Advanced Technical Analysis")

    selected = st.multiselect(
        "Select Indicators",
        [
            "MA20",
            "MA50",
            "MA200",
            "EMA21",
            "Bollinger Bands",
            "VWAP20"
        ],
        default=[
            "MA20",
            "MA50",
            "Bollinger Bands"
        ]
    )

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[
            0.52,
            0.16,
            0.16,
            0.16
        ],
        subplot_titles=[
            "Price & Moving Averages",
            "Volume",
            "RSI & Stochastic",
            "MACD"
        ]
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=hist.index,
            open=hist["Open"],
            high=hist["High"],
            low=hist["Low"],
            close=hist["Close"],
            name="Price"
        ),
        row=1,
        col=1
    )

    # Moving averages
    colors = {
        "MA20": "#00D4AA",
        "MA50": "#F5B942",
        "MA200": "#E76F51",
        "EMA21": "#A78BFA",
        "VWAP20": "#38BDF8"
    }

    for name in [
        "MA20",
        "MA50",
        "MA200",
        "EMA21",
        "VWAP20"
    ]:

        if name in selected:

            fig.add_trace(
                go.Scatter(
                    x=hist.index,
                    y=hist[name],
                    name=name,
                    line=dict(
                        color=colors[name],
                        width=1.5
                    )
                ),
                row=1,
                col=1
            )

    # Bollinger Bands
    if "Bollinger Bands" in selected:

        for col in ["BB_UP", "BB_LOW"]:

            fig.add_trace(
                go.Scatter(
                    x=hist.index,
                    y=hist[col],
                    name=col,
                    line=dict(
                        dash="dot",
                        color="#A78BFA"
                    )
                ),
                row=1,
                col=1
            )

    # Volume
    fig.add_trace(
        go.Bar(
            x=hist.index,
            y=hist["Volume"],
            name="Volume",
            marker_color="#64748B"
        ),
        row=2,
        col=1
    )

    # RSI
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["RSI"],
            name="RSI",
            line=dict(color="#00D4AA")
        ),
        row=3,
        col=1
    )

    # Stochastic
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["STOCH_K"],
            name="Stochastic",
            line=dict(color="#F5B942")
        ),
        row=3,
        col=1
    )

    fig.add_hline(
        y=70,
        line_dash="dash",
        line_color="red",
        row=3,
        col=1
    )

    fig.add_hline(
        y=30,
        line_dash="dash",
        line_color="green",
        row=3,
        col=1
    )

    # MACD
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["MACD"],
            name="MACD",
            line=dict(color="#38BDF8")
        ),
        row=4,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["MACD_SIGNAL"],
            name="Signal",
            line=dict(color="#F5B942")
        ),
        row=4,
        col=1
    )

    fig.add_trace(
        go.Bar(
            x=hist.index,
            y=hist["MACD_HIST"],
            name="MACD Histogram",
            marker_color="#64748B"
        ),
        row=4,
        col=1
    )

    fig.update_layout(
        template="plotly_dark",
        height=1000,
        xaxis_rangeslider_visible=False,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Technical signal table
    st.subheader("Technical Signals")

    rsi_value = last["RSI"]
    adx_value = last["ADX"]

    technical_data = [
        {
            "Indicator": "RSI",
            "Value": fmt(rsi_value),
            "Status": (
                "Overbought" if rsi_value >= 70
                else "Oversold" if rsi_value <= 30
                else "Neutral"
            ) if pd.notna(rsi_value) else "N/A"
        },
        {
            "Indicator": "ADX",
            "Value": fmt(adx_value),
            "Status": (
                "Strong Trend" if adx_value >= 25
                else "Weak Trend"
            ) if pd.notna(adx_value) else "N/A"
        },
        {
            "Indicator": "MACD",
            "Value": fmt(last["MACD"]),
            "Status": (
                "Bullish" if last["MACD"] > last["MACD_SIGNAL"]
                else "Bearish"
            )
        },
        {
            "Indicator": "Moving Average",
            "Value": fmt(last["MA50"]),
            "Status": (
                "Above MA200"
                if last["MA50"] > last["MA200"]
                else "Below MA200"
            ) if pd.notna(last["MA200"]) else "N/A"
        }
    ]

    st.dataframe(
        pd.DataFrame(technical_data),
        use_container_width=True,
        hide_index=True
    )

    # Crossover events
    st.subheader("Golden Cross / Death Cross")

    events = full[
        full["GOLDEN_CROSS"] |
        full["DEATH_CROSS"]
    ].tail(10)

    if not events.empty:

        st.dataframe(
            events[[
                "Close",
                "MA50",
                "MA200",
                "GOLDEN_CROSS",
                "DEATH_CROSS"
            ]],
            use_container_width=True
        )

    else:
        st.info("No crossover events found.")


# ==================================================
# TAB 3 - AI ANALYSIS PROMPT
# ==================================================

with tabs[2]:

    st.header("🤖 AI Research Assistant")

    st.caption(
        "Generate a research prompt for ChatGPT or another AI assistant."
    )

    st.info(
        "AI: PROMPT MODE — No API key is required. "
        "The application creates a prompt using available market data."
    )

    analysis_type = st.selectbox(
        "Analysis Style",
        [
            "Comprehensive Research",
            "Beginner Explanation",
            "Value Investing",
            "Growth Investing",
            "Technical Analysis",
            "Risk Analysis"
        ]
    )

    news_items = safe(
        load_news,
        ticker,
        default=[]
    )

    headlines = []

    for item in news_items[:10]:

        content = item.get("content") or item

        if isinstance(content, dict):

            headlines.append(
                content.get("title", "No title")
            )

    news_text = (
        "\n".join(
            f"- {title}"
            for title in headlines
        )
        if headlines
        else "- No news available"
    )

    prompt = f"""
당신은 객관적인 금융 리서치 분석 보조자입니다.

아래 기업에 대한 종합 분석을 작성하세요.

[기업 정보]

기업명: {company}
티커: {ticker}
업종: {info.get('sector', 'N/A')}
산업: {info.get('industry', 'N/A')}
국가: {info.get('country', 'N/A')}
통화: {currency}

분석 스타일: {analysis_type}

[주가 정보]

최근 주가: {price}
일간 변동률: {change:.2f}%

[재무 정보]

시가총액: {info.get('marketCap')}
PER: {info.get('trailingPE')}
Forward PER: {info.get('forwardPE')}
PBR: {info.get('priceToBook')}
ROE: {info.get('returnOnEquity')}
매출 성장률: {info.get('revenueGrowth')}
순이익 성장률: {info.get('earningsGrowth')}
영업이익률: {info.get('operatingMargins')}
순이익률: {info.get('profitMargins')}
부채비율: {info.get('debtToEquity')}

[기술적 지표]

RSI: {last['RSI']}
MACD: {last['MACD']}
MACD Signal: {last['MACD_SIGNAL']}
ADX: {last['ADX']}
ATR: {last['ATR']}
MA20: {last['MA20']}
MA50: {last['MA50']}
MA200: {last['MA200']}
Stochastic: {last['STOCH_K']}

[최근 뉴스 제목]

{news_text}

[분석 요청]

1. 기업의 사업 구조와 경쟁력
2. 매출 및 순이익 성장성
3. 재무 건전성과 현금흐름
4. 현재 밸류에이션
5. 기술적 추세와 주요 지표
6. 뉴스의 긍정적 및 부정적 요인
7. 주요 투자 위험 5가지
8. 긍정적인 미래 시나리오
9. 부정적인 미래 시나리오
10. 추가로 확인해야 할 데이터
11. 종합적인 기업 평가

[분석 원칙]

- 확정적인 매수 또는 매도 추천을 하지 마세요.
- 데이터가 부족하면 추측하지 마세요.
- 업종별 특성을 고려하세요.
- 지표의 한계도 설명하세요.
- 과거 수익률이 미래 수익률을 보장하지 않는다고 설명하세요.
- 긍정적인 논리뿐 아니라 반대 논리도 제시하세요.
- 투자 판단에 필요한 근거를 구분해서 설명하세요.
"""

    st.subheader("Generated AI Prompt")

    st.code(
        prompt,
        language="text"
    )

    st.download_button(
        label="📥 Download AI Prompt",
        data=prompt,
        file_name=f"{ticker}_AI_Analysis.txt",
        mime="text/plain",
        use_container_width=True
    )

    st.caption(
        "Copy the prompt and paste it into ChatGPT "
        "to receive a detailed analysis."
    )

# ==================================================
# TAB 4 - STOCK SCREENER
# ==================================================

with tabs[3]:

    st.header("🔍 Ultimate Stock Screener")

    st.caption(
        "Compare multiple stocks using financial "
        "and technical indicators."
    )

    raw = st.text_input(
        "Stock Tickers (comma separated)",
        "AAPL,MSFT,NVDA,GOOGL,AMZN,META,TSLA"
    )

    if st.button(
        "🔍 Run Screening",
        use_container_width=True
    ):

        symbols = list(dict.fromkeys(
            x.strip().upper()
            for x in raw.split(",")
            if x.strip()
        ))

        if not symbols:

            st.warning("Enter at least one ticker.")

        elif len(symbols) > 30:

            st.warning("Maximum 30 tickers allowed.")

        else:

            results = []

            progress = st.progress(0)

            status = st.empty()

            for i, symbol in enumerate(symbols):

                status.write(
                    f"Analyzing {symbol}..."
                )

                data = safe(
                    load_history,
                    symbol,
                    default=pd.DataFrame()
                )

                details = safe(
                    load_info,
                    symbol,
                    default={}
                )

                if not data.empty:

                    data = add_indicators(data)

                    current = data.iloc[-1]

                    roe = details.get(
                        "returnOnEquity"
                    )

                    results.append({

                        "Ticker": symbol,

                        "Company": details.get(
                            "shortName",
                            symbol
                        ),

                        "Price": current["Close"],

                        "Market Cap": details.get(
                            "marketCap"
                        ),

                        "PER": details.get(
                            "trailingPE"
                        ),

                        "Forward PER": details.get(
                            "forwardPE"
                        ),

                        "PBR": details.get(
                            "priceToBook"
                        ),

                        "ROE (%)": (
                            roe * 100
                            if roe is not None
                            else None
                        ),

                        "RSI": current["RSI"],

                        "ADX": current["ADX"],

                        "MACD": current["MACD"],

                        "Revenue Growth (%)": (
                            details.get("revenueGrowth", 0) * 100
                            if details.get("revenueGrowth") is not None
                            else None
                        )

                    })

                progress.progress(
                    (i + 1) / len(symbols)
                )

            status.empty()

            if results:

                result_df = pd.DataFrame(results)

                st.subheader(
                    "📊 Screening Results"
                )

                st.dataframe(
                    result_df.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                # Download CSV

                st.download_button(

                    "📥 Download Screener CSV",

                    result_df.to_csv(
                        index=False
                    ).encode("utf-8-sig"),

                    "stock_screener.csv",

                    "text/csv",

                    use_container_width=True
                )

                # Comparison chart

                st.subheader(
                    "📈 Stock Price Comparison"
                )

                chart_data = {}

                for symbol in result_df["Ticker"]:

                    stock = safe(
                        load_history,
                        symbol,
                        default=pd.DataFrame()
                    )

                    if not stock.empty:

                        close = trim(
                            stock,
                            period
                        )["Close"]

                        if len(close) > 1:

                            normalized = (
                                close / close.iloc[0] * 100
                            )

                            chart_data[symbol] = normalized

                if chart_data:

                    comparison = pd.DataFrame(
                        chart_data
                    )

                    st.line_chart(
                        comparison
                    )

            else:

                st.warning(
                    "No stock data available."
                )


# ==================================================
# TAB 5 - PORTFOLIO MANAGER
# ==================================================

with tabs[4]:

    st.header("💼 Portfolio Manager")

    st.caption(
        "Track holdings, market value and investment performance."
    )

    st.info(
        "Enter each holding using this format:"
        " TICKER:SHARES:AVERAGE_COST"
    )

    holdings_input = st.text_area(

        "Portfolio Holdings",

        "AAPL:10:180\nMSFT:5:400\nNVDA:5:120",

        height=150

    )

    if st.button(

        "💼 Calculate Portfolio",

        use_container_width=True

    ):

        holdings = []

        for line in holdings_input.splitlines():

            if not line.strip():
                continue

            try:

                symbol, shares, cost = (
                    line.split(":")
                )

                symbol = symbol.strip().upper()

                shares = float(shares)

                cost = float(cost)

                if not symbol:
                    raise ValueError()

                if shares <= 0 or cost <= 0:
                    raise ValueError()

                holdings.append({

                    "Ticker": symbol,

                    "Shares": shares,

                    "Average Cost": cost

                })

            except Exception:

                st.warning(
                    f"Invalid holding: {line}"
                )

        rows = []

        for holding in holdings:

            symbol = holding["Ticker"]

            shares = holding["Shares"]

            cost = holding["Average Cost"]

            data = safe(

                load_history,

                symbol,

                default=pd.DataFrame()

            )

            if data.empty:

                st.warning(
                    f"{symbol}: Price data unavailable."
                )

                continue

            current = float(
                data["Close"].iloc[-1]
            )

            market_value = (
                shares * current
            )

            invested = (
                shares * cost
            )

            pnl = (
                market_value - invested
            )

            return_pct = (
                pnl / invested * 100
                if invested > 0
                else 0
            )

            rows.append({

                "Ticker": symbol,

                "Shares": shares,

                "Average Cost": cost,

                "Current Price": current,

                "Invested": invested,

                "Market Value": market_value,

                "P/L": pnl,

                "Return (%)": return_pct

            })

        if rows:

            pf = pd.DataFrame(rows)

            total_value = (
                pf["Market Value"].sum()
            )

            total_cost = (
                pf["Invested"].sum()
            )

            total_pnl = (
                total_value - total_cost
            )

            total_return = (
                total_pnl / total_cost
                if total_cost > 0
                else 0
            )

            # Portfolio summary

            st.subheader(
                "📊 Portfolio Overview"
            )

            c = st.columns(4)

            c[0].metric(

                "Portfolio Value",

                f"${total_value:,.2f}"

            )

            c[1].metric(

                "Invested Capital",

                f"${total_cost:,.2f}"

            )

            c[2].metric(

                "Total P/L",

                f"${total_pnl:,.2f}",

                f"{total_return:.2%}"

            )

            c[3].metric(

                "Total Return",

                f"{total_return:.2%}"

            )

            # Holdings table

            st.subheader(
                "📋 Portfolio Holdings"
            )

            pf["Weight (%)"] = (
                pf["Market Value"]
                / total_value * 100
                if total_value > 0
                else 0
            )

            st.dataframe(

                pf.round(2),

                use_container_width=True,

                hide_index=True

            )

            # Allocation chart

            st.subheader(
                "🥧 Portfolio Allocation"
            )

            fig = go.Figure(

                go.Pie(

                    labels=pf["Ticker"],

                    values=pf["Market Value"],

                    hole=0.55,

                    textinfo="label+percent"

                )

            )

            fig.update_layout(

                template="plotly_dark",

                height=450,

                title="Portfolio Allocation"

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )

            # Profit and loss chart

            st.subheader(
                "💰 Profit & Loss by Stock"
            )

            fig = go.Figure(

                go.Bar(

                    x=pf["Ticker"],

                    y=pf["P/L"],

                    marker_color=[
                        "#00D4AA" if x >= 0
                        else "#FF5C5C"
                        for x in pf["P/L"]
                    ]

                )

            )

            fig.update_layout(

                template="plotly_dark",

                height=400,

                yaxis_title="Profit / Loss"

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )

            # Export

            st.download_button(

                "📥 Download Portfolio CSV",

                pf.to_csv(
                    index=False
                ).encode("utf-8-sig"),

                "portfolio.csv",

                "text/csv",

                use_container_width=True

            )

        else:

            st.warning(
                "No valid portfolio holdings."
            )


# ==================================================
# END OF PART 4
# ==================================================

# ==================================================
# TAB 6 - BACKTESTING
# ==================================================

with tabs[5]:

    st.header("🧪 Ultimate Strategy Backtesting")

    st.caption(
        "Historical strategy simulation for educational purposes."
    )

    c1, c2, c3 = st.columns(3)

    strategy = c1.selectbox(
        "Trading Strategy",
        [
            "Moving Average Crossover",
            "RSI Mean Reversion",
            "MACD Crossover"
        ]
    )

    cost = c2.number_input(
        "Trading Cost (%)",
        min_value=0.0,
        max_value=2.0,
        value=0.1,
        step=0.05
    ) / 100

    slippage = c3.number_input(
        "Slippage (%)",
        min_value=0.0,
        max_value=2.0,
        value=0.05,
        step=0.05
    ) / 100

    close = full["Close"]

    # Strategy 1: Moving Average Crossover

    if strategy == "Moving Average Crossover":

        c1, c2 = st.columns(2)

        short = c1.number_input(
            "Short Moving Average",
            5,
            100,
            20
        )

        long = c2.number_input(
            "Long Moving Average",
            20,
            250,
            60
        )

        if short >= long:

            st.error(
                "Short moving average must be smaller than long."
            )

            st.stop()

        fast_ma = close.rolling(short).mean()

        slow_ma = close.rolling(long).mean()

        signal = (
            fast_ma > slow_ma
        ).astype(float)

        signal[
            fast_ma.isna() | slow_ma.isna()
        ] = np.nan

        signal = signal.ffill().fillna(0)

    # Strategy 2: RSI Mean Reversion

    elif strategy == "RSI Mean Reversion":

        c1, c2 = st.columns(2)

        buy = c1.slider(
            "RSI Entry Threshold",
            10,
            45,
            30
        )

        sell = c2.slider(
            "RSI Exit Threshold",
            55,
            90,
            70
        )

        if buy >= sell:

            st.error(
                "Entry threshold must be below exit threshold."
            )

            st.stop()

        signal = pd.Series(
            np.nan,
            index=full.index
        )

        signal[full["RSI"] <= buy] = 1.0

        signal[full["RSI"] >= sell] = 0.0

        signal = signal.ffill().fillna(0)

    # Strategy 3: MACD Crossover

    else:

        signal = (
            full["MACD"] > full["MACD_SIGNAL"]
        ).astype(float)

        signal[
            full["MACD"].isna() |
            full["MACD_SIGNAL"].isna()
        ] = np.nan

        signal = signal.ffill().fillna(0)

    # Execute signals on the next trading bar

    position = signal.shift(1).fillna(0)

    bt = pd.DataFrame({

        "Return": close.pct_change(),

        "Position": position

    }).loc[hist.index].dropna()

    if bt.empty:

        st.warning(
            "Insufficient historical data."
        )

        st.stop()

    # Trading costs

    turnover = bt["Position"].diff().abs()

    turnover.iloc[0] = abs(
        bt["Position"].iloc[0]
    )

    bt["Strategy Return"] = (

        bt["Return"] * bt["Position"]

        - turnover * (cost + slippage)

    )

    bt["Buy & Hold Return"] = bt["Return"]

    # Calculate performance

    strategy_stats = performance_stats(
        bt["Strategy Return"]
    )

    hold_stats = performance_stats(
        bt["Buy & Hold Return"]
    )

    if not strategy_stats or not hold_stats:

        st.warning(
            "Unable to calculate performance."
        )

        st.stop()

    # Performance comparison

    st.subheader(
        "📊 Performance Comparison"
    )

    comparison = pd.DataFrame({

        "Metric": [

            "Total Return",

            "CAGR",

            "Maximum Drawdown",

            "Annual Volatility",

            "Sharpe Ratio"

        ],

        "Strategy": [

            strategy_stats["total"],

            strategy_stats["cagr"],

            strategy_stats["mdd"],

            strategy_stats["volatility"],

            strategy_stats["sharpe"]

        ],

        "Buy & Hold": [

            hold_stats["total"],

            hold_stats["cagr"],

            hold_stats["mdd"],

            hold_stats["volatility"],

            hold_stats["sharpe"]

        ]

    })

    st.dataframe(

        comparison.round(4),

        use_container_width=True,

        hide_index=True

    )

    # Equity Curve

    st.subheader(
        "📈 Equity Curve"
    )

    equity = pd.DataFrame({

        "Strategy": strategy_stats["equity"],

        "Buy & Hold": hold_stats["equity"]

    })

    st.line_chart(equity)

    # Drawdown

    st.subheader(
        "📉 Drawdown Analysis"
    )

    drawdown = (
        equity / equity.cummax() - 1
    )

    st.area_chart(drawdown)

    # Trading statistics

    st.subheader(
        "Trading Statistics"
    )

    trades_count = int(
        (turnover > 0).sum()
    )

    market_exposure = (
        bt["Position"].mean()
    )

    c = st.columns(3)

    c[0].metric(
        "Position Changes",
        f"{trades_count}"
    )

    c[1].metric(
        "Market Exposure",
        f"{market_exposure:.1%}"
    )

    c[2].metric(
        "Strategy CAGR",
        f"{strategy_stats['cagr']:.2%}"
    )

    # Export

    st.download_button(

        "📥 Download Backtest CSV",

        bt.to_csv().encode("utf-8-sig"),

        "backtest_results.csv",

        "text/csv",

        use_container_width=True

    )


# ==================================================
# TAB 7 - FINANCIAL STATEMENTS
# ==================================================

with tabs[6]:

    st.header("💰 Ultimate Financial Analysis")

    st.caption(
        f"Annual Financial Statements | {ticker}"
    )

    # Load statements

    fin = safe(
        load_financials,
        ticker,
        default=pd.DataFrame()
    )

    balance = safe(
        load_balance,
        ticker,
        default=pd.DataFrame()
    )

    cashflow = safe(
        load_cashflow,
        ticker,
        default=pd.DataFrame()
    )

    # Revenue and profit

    if not fin.empty:

        wanted = [

            "Total Revenue",

            "Gross Profit",

            "Operating Income",

            "Net Income",

            "EBITDA",

            "Basic EPS",

            "Diluted EPS"

        ]

        available = [

            row for row in wanted

            if row in fin.index

        ]

        if available:

            df = fin.loc[
                available
            ].T.sort_index()

            st.subheader(
                "📊 Revenue & Profit"
            )

            chart_columns = [

                col for col in [

                    "Total Revenue",

                    "Operating Income",

                    "Net Income"

                ]

                if col in df.columns

            ]

            if chart_columns:

                chart = (
                    df[chart_columns] / 1e9
                )

                chart.index = (
                    chart.index.strftime("%Y")
                )

                st.bar_chart(chart)

            # Net Margin

            if (

                "Total Revenue" in df.columns

                and "Net Income" in df.columns

            ):

                df["Net Margin (%)"] = (

                    df["Net Income"]

                    / df["Total Revenue"].replace(
                        0,
                        np.nan
                    )

                    * 100

                )

            st.subheader(
                "📋 Annual Financial Data"
            )

            display_df = df.copy()

            display_df.index = (
                display_df.index.strftime("%Y")
            )

            st.dataframe(

                display_df.round(2),

                use_container_width=True

            )

        else:

            st.info(
                "Financial statement items unavailable."
            )

    else:

        st.info(
            "Annual financial data unavailable."
        )

    # Balance Sheet

    st.divider()

    st.subheader(
        "🏦 Balance Sheet"
    )

    if not balance.empty:

        balance_display = (
            balance.T.sort_index()
        )

        balance_display.index = (
            balance_display.index.strftime("%Y")
        )

        st.dataframe(

            balance_display,

            use_container_width=True

        )

    else:

        st.info(
            "Balance sheet unavailable."
        )

    # Cash Flow

    st.divider()

    st.subheader(
        "💵 Cash Flow Statement"
    )

    if not cashflow.empty:

        cashflow_display = (
            cashflow.T.sort_index()
        )

        cashflow_display.index = (
            cashflow_display.index.strftime("%Y")
        )

        st.dataframe(

            cashflow_display,

            use_container_width=True

        )

    else:

        st.info(
            "Cash flow statement unavailable."
        )


# ==================================================
# TAB 8 - NEWS & DIVIDENDS
# ==================================================

with tabs[7]:

    st.header("📰 News & Market Events")

    news = safe(

        load_news,

        ticker,

        default=[]

    )

    if news:

        for item in news[:20]:

            content = (
                item.get("content") or item
            )

            if not isinstance(content, dict):

                continue

            title = content.get(

                "title",

                "No title"

            )

            canonical = (
                content.get("canonicalUrl") or {}
            )

            link = (

                canonical.get("url")

                if isinstance(canonical, dict)

                else None

            )

            link = link or item.get("link")

            if link:

                st.markdown(
                    f"### [{title}]({link})"
                )

            else:

                st.markdown(
                    f"### {title}"
                )

            provider = (
                content.get("provider") or {}
            )

            if isinstance(provider, dict):

                publisher = provider.get(

                    "displayName",

                    "Unknown source"

                )

            else:

                publisher = str(provider)

            st.caption(
                f"Source: {publisher}"
            )

            st.divider()

    else:

        st.info(
            "No news available."
        )

    # Dividend History

    st.subheader(
        "💵 Dividend History"
    )

    dividends = safe(

        load_dividends,

        ticker,

        default=pd.Series(dtype=float)

    )

    if (
        dividends is not None
        and not dividends.empty
    ):

        st.line_chart(
            dividends.tail(30)
        )

        st.dataframe(

            dividends.tail(30).to_frame(
                "Dividend"
            ),

            use_container_width=True

        )

    else:

        st.info(
            "No dividend history available."
        )

    # Earnings Information

    st.subheader(
        "📅 Earnings Information"
    )

    earnings = info.get(
        "earningsTimestamp"
    )

    if earnings:

        try:

            date = datetime.datetime.fromtimestamp(

                earnings,

                tz=datetime.timezone.utc

            )

            st.write(
                date.strftime("%Y-%m-%d %H:%M UTC")
            )

        except Exception:

            st.info(
                "Earnings information unavailable."
            )

    else:

        st.info(
            "No earnings timestamp available."
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#00D4AA;
    padding:20px;
">
    <h3>ULTIMATE AI STOCK ANALYST</h3>
    <p>Professional Stock Research Platform</p>
    <p>
        Technical Analysis |
        AI Prompts |
        Portfolio |
        Backtesting
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Data source: Yahoo Finance. "
    "Market data may be delayed or incomplete."
)

st.caption(
    "Educational research platform only. "
    "Not investment advice."
)

# ==================================================
# END OF ULTIMATE PROJECT
# ==================================================

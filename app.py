import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

st.set_page_config(page_title="My AI Stock Analyst", layout="wide")
st.title("My AI Stock Analyst 대시보드")


# ---------- 데이터 (캐시: 야후 호출 제한 방지) ----------
# 실패 시 예외를 그대로 내보내야 빈 결과가 캐시에 남지 않습니다.
@st.cache_data(ttl=900)
def load_history(ticker):
    df = yf.Ticker(ticker).history(period="10y")
    if df.empty:
        raise ValueError("no data")
    return df


@st.cache_data(ttl=900)
def load_info(ticker):
    return yf.Ticker(ticker).info


@st.cache_data(ttl=900)
def load_news(ticker):
    return yf.Ticker(ticker).news


@st.cache_data(ttl=3600)
def load_financials(ticker):
    return yf.Ticker(ticker).financials


def safe(func, ticker, default):
    try:
        result = func(ticker)
        return default if result is None else result
    except Exception:
        return default


# ---------- 지표 ----------
def add_indicators(df):
    df = df.copy()
    close = df["Close"]
    for n in (20, 60):
        df[f"MA{n}"] = close.rolling(n).mean()
    std = close.rolling(20).std()
    df["BB_up"], df["BB_low"] = df["MA20"] + 2 * std, df["MA20"] - 2 * std
    # RSI: Wilder 방식 (대부분의 증권사 차트와 같은 계열)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss)
    df["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["MACD_sig"] = df["MACD"].ewm(span=9, adjust=False).mean()
    return df


def trim(df, period):
    offsets = {"6mo": {"months": 6}, "1y": {"years": 1}, "2y": {"years": 2}, "5y": {"years": 5}}
    return df[df.index >= df.index[-1] - pd.DateOffset(**offsets[period])]


def stats(returns):
    equity = (1 + returns).cumprod()
    total = equity.iloc[-1] - 1
    mdd = (equity / equity.cummax().clip(lower=1) - 1).min()
    sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
    return equity, total, mdd, sharpe


def fmt(value, scale=1, suffix=""):
    return "N/A" if value is None else f"{value * scale:,.2f}{suffix}"


# ---------- 사이드바 ----------
st.sidebar.header("분석 설정")
st.session_state.setdefault("ticker", "AAPL")


def pick(symbol):
    st.session_state.ticker = symbol


cols = st.sidebar.columns(3)
for i, sym in enumerate(["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "AMZN"]):
    cols[i % 3].button(sym, on_click=pick, args=(sym,), width="stretch")

ticker = st.sidebar.text_input("티커 직접 입력", key="ticker").upper().strip()
period = st.sidebar.selectbox("조회 기간", ["6mo", "1y", "2y", "5y"], index=1)
if st.sidebar.button("데이터 새로고침", width="stretch"):
    st.cache_data.clear()

full = safe(load_history, ticker, pd.DataFrame())
if full.empty:
    st.error("주가 데이터를 가져오지 못했습니다. 티커 철자를 확인하거나 잠시 후 새로고침해 주세요.")
    st.stop()

full = add_indicators(full)  # 전체 기간으로 계산 후 잘라야 이동평균선이 처음부터 보임
hist = trim(full, period)
info = safe(load_info, ticker, {})

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["차트 & 지표", "기업 비교", "뉴스 & AI 프롬프트", "전략 백테스팅", "매출·순이익"])

# ---------- 탭 1: 차트 ----------
with tab1:
    price = full["Close"].iloc[-1]
    change = (price / full["Close"].iloc[-2] - 1) * 100 if len(full) > 1 else 0
    m = st.columns(5)
    m[0].metric("최근 주가", f"${price:,.2f}", f"{change:+.2f}%")
    m[1].metric("PER", fmt(info.get("trailingPE")))
    m[2].metric("PBR", fmt(info.get("priceToBook")))
    m[3].metric("ROE", fmt(info.get("returnOnEquity"), 100, "%"))
    year = trim(full, "1y")
    low, high = year["Low"].min(), year["High"].max()
    m[4].metric("52주 범위 내 위치", f"{(price - low) / (high - low) * 100:.0f}%" if high > low else "N/A")

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.55, 0.13, 0.16, 0.16],
                        subplot_titles=("주가 · 이동평균 · 볼린저밴드", "거래량", "RSI(14)", "MACD"))
    x = hist.index
    fig.add_trace(go.Candlestick(x=x, open=hist["Open"], high=hist["High"],
                                 low=hist["Low"], close=hist["Close"], name="주가"), 1, 1)
    for col in ["MA20", "MA60", "BB_up", "BB_low"]:
        dash = "dot" if col.startswith("BB") else "solid"
        fig.add_trace(go.Scatter(x=x, y=hist[col], name=col, line=dict(width=1, dash=dash)), 1, 1)
    fig.add_trace(go.Bar(x=x, y=hist["Volume"], name="거래량"), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=hist["RSI"], name="RSI"), 3, 1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    fig.add_trace(go.Scatter(x=x, y=hist["MACD"], name="MACD"), 4, 1)
    fig.add_trace(go.Scatter(x=x, y=hist["MACD_sig"], name="Signal"), 4, 1)
    fig.update_layout(height=850, xaxis_rangeslider_visible=False, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

# ---------- 탭 2: 비교 ----------
with tab2:
    raw = st.text_input("비교할 티커 (쉼표로 구분)", "AAPL, MSFT, NVDA, GOOGL")
    if st.toggle("비교 보기"):
        rows, prices = [], {}
        for t in dict.fromkeys(s.strip().upper() for s in raw.split(",") if s.strip()):
            data = safe(load_history, t, pd.DataFrame())
            if data.empty:
                st.warning(f"{t}: 데이터를 가져오지 못해 제외했습니다.")
                continue
            d = safe(load_info, t, {})
            close = trim(data, period)["Close"]
            close.index = close.index.date  # 거래소 시간대가 달라도 날짜로 맞춤
            prices[t] = close
            cap, roe = d.get("marketCap"), d.get("returnOnEquity")
            rows.append({"Ticker": t, "Name": d.get("shortName"),
                         "Market Cap (B)": cap / 1e9 if cap else None,
                         "PER": d.get("trailingPE"), "PBR": d.get("priceToBook"),
                         "ROE (%)": roe * 100 if roe is not None else None,
                         "기간 수익률 (%)": (close.iloc[-1] / close.iloc[0] - 1) * 100})
        if rows:
            table = pd.DataFrame(rows).round(2)
            st.dataframe(table, width="stretch", hide_index=True)
            st.download_button("CSV 다운로드", table.to_csv(index=False).encode("utf-8-sig"),
                               f"stock_comparison_{datetime.date.today()}.csv", "text/csv")
            # 모두 데이터가 있는 첫 날 = 100
            norm = pd.DataFrame(prices).sort_index().ffill().dropna()
            if not norm.empty:
                st.subheader("상대 성과 (시작일 = 100)")
                st.line_chart(norm / norm.iloc[0] * 100)

# ---------- 탭 3: 뉴스 & 프롬프트 ----------
with tab3:
    st.subheader(f"{ticker} 최신 뉴스")
    titles = []
    for item in safe(load_news, ticker, [])[:5]:
        content = item.get("content") or item
        title = content.get("title", "제목 없음")
        link = (content.get("canonicalUrl") or {}).get("url") or item.get("link")
        titles.append(title)
        st.markdown(f"- [{title}]({link})" if link else f"- {title}")
    if not titles:
        st.info("가져올 수 있는 뉴스가 없습니다.")

    last = hist.iloc[-1]
    headlines = "\n".join(f"- {t}" for t in titles) or "- 수집된 뉴스 없음"
    prompt = f"""아래는 {datetime.date.today()} 조회한 {ticker} ({info.get('shortName', 'N/A')}) 데이터야.
확정적인 매수/매도 추천 없이 초보 투자자가 이해하게 설명해 줘.
1. 재무지표로 본 기업 특징 (업종 특성 고려)
2. 기술적 지표가 말해주는 것과 그 한계
3. 뉴스 제목별 긍정/부정/중립 포인트
4. 가장 강한 반대 논리(리스크)와 추가 확인할 것 2가지

[데이터]
- 업종: {info.get('sector', 'N/A')}
- 최근 주가: ${price:.2f}
- PER: {fmt(info.get('trailingPE'))} / PBR: {fmt(info.get('priceToBook'))} / ROE: {fmt(info.get('returnOnEquity'), 100, '%')}
- RSI: {last['RSI']:.1f} / MA20: {last['MA20']:.2f} / MA60: {last['MA60']:.2f}
- MACD: {last['MACD']:.2f} (Signal {last['MACD_sig']:.2f})

[뉴스 제목]
{headlines}"""
    st.subheader("AI 분석용 프롬프트")
    st.code(prompt, language="text")

# ---------- 탭 4: 백테스팅 ----------
with tab4:
    st.caption("신호 다음 날부터 수익률 반영. 세금·환율 미반영, 현금 이자 0%인 학습용입니다.")
    c1, c2, c3 = st.columns(3)
    strategy = c1.selectbox("전략", ["이동평균 교차", "RSI 역추세", "MACD 교차"])
    cost = c2.number_input("매매 1회 비용 (%)", 0.0, 2.0, 0.1, 0.05) / 100

    close = full["Close"]
    if strategy == "이동평균 교차":
        short = c3.number_input("단기 (일)", 5, 50, 20)
        long = c3.number_input("장기 (일)", 20, 200, 60)
        if short >= long:
            st.warning("단기는 장기보다 작아야 합니다.")
        signal = (close.rolling(short).mean() > close.rolling(long).mean()).astype(float)
    elif strategy == "RSI 역추세":
        buy = c3.number_input("매수: RSI 이하", 10, 45, 30)
        sell = c3.number_input("매도: RSI 이상", 55, 90, 70)
        signal = pd.Series(np.nan, index=full.index)
        signal[full["RSI"] <= buy] = 1.0
        signal[full["RSI"] >= sell] = 0.0
        signal = signal.ffill().fillna(0)
    else:
        signal = (full["MACD"] > full["MACD_sig"]).astype(float)

    position = signal.shift(1).fillna(0)
    bt = pd.DataFrame({"ret": close.pct_change(), "pos": position}).loc[hist.index[1:]]
    trades = bt["pos"].diff()
    trades.iloc[0] = bt["pos"].iloc[0]  # 시작부터 보유하면 첫 매수 비용 반영
    trades = trades.abs()

    results = {"단순 보유": stats(bt["ret"]),
               strategy: stats(bt["ret"] * bt["pos"] - trades * cost)}
    for col, (name, (_, total, mdd, sharpe)) in zip(st.columns(2), results.items()):
        col.subheader(name)
        col.metric("누적 수익률", f"{total:.2%}")
        col.metric("최대 낙폭 (MDD)", f"{mdd:.2%}")
        col.metric("샤프지수 (무위험 0%)", f"{sharpe:.2f}")
    st.write(f"매매 횟수: {int(trades.sum())}회 · 시장 참여 비중: {bt['pos'].mean():.0%}")
    st.line_chart(pd.DataFrame({name: r[0] for name, r in results.items()}))

# ---------- 탭 5: 재무 추이 ----------
with tab5:
    fin = safe(load_financials, ticker, pd.DataFrame())
    wanted = [r for r in ["Total Revenue", "Net Income"] if r in fin.index]
    if not wanted:
        st.info("연간 재무 데이터를 가져오지 못했습니다.")
    else:
        df = fin.loc[wanted].T.astype(float).sort_index().dropna(how="all") / 1e9
        df.index = df.index.strftime("%Y")
        currency = info.get("financialCurrency", "보고 통화")
        st.subheader(f"{ticker} 연간 매출 & 순이익 (10억, {currency})")
        st.bar_chart(df, stack=False)
        if len(wanted) == 2:
            df["순이익률 (%)"] = df["Net Income"] / df["Total Revenue"] * 100
        st.dataframe(df.round(2), width="stretch")

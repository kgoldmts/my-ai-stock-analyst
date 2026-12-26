import datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import yfinance as yf

# 1. 웹페이지 기본 설정
st.set_page_config(page_title="My AI Stock Analyst", layout="wide")
st.markdown("""<style>
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: #D6D6D6 !important; opacity: 1 !important;
}
</style>""", unsafe_allow_html=True)
plt.style.use("dark_background")

st.title("My AI Stock Analyst 대시보드")
st.write("미국 주식의 차트, 재무지표, AI 프롬프트, 전략 백테스팅을 한곳에서 관리합니다.")


# 데이터 불러오기 (10분 캐시)
@st.cache_data(ttl=600, show_spinner=False)
def load_history(ticker):
    return yf.Ticker(ticker).history(period="max")


@st.cache_data(ttl=600, show_spinner=False)
def load_info(ticker):
    return dict(yf.Ticker(ticker).info)


def fmt(value, scale=1, suffix=""):
    return "N/A" if value is None else f"{value * scale:.2f}{suffix}"


def daily_close(ticker):
    """거래소 시간대가 달라도 겹쳐 볼 수 있게 날짜만 남긴 종가"""
    close = load_history(ticker)["Close"].dropna()
    close.index = pd.to_datetime(close.index.date)
    return close


def line_chart(series, title):
    """series: (데이터, 라벨, 색상, 선 모양) 목록"""
    fig, ax = plt.subplots(figsize=(10, 4))
    for data, label, color, style in series:
        ax.plot(data.index, data, label=label, color=color, linestyle=style)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


# 2. 사이드바
st.sidebar.header("분석 설정")
ticker = st.sidebar.text_input("단일 종목 티커 입력", value="AAPL").upper().strip()
period = st.sidebar.selectbox("조회 기간 선택", ["6mo", "1y", "2y", "5y"], index=1)

if not ticker:
    st.info("왼쪽에 티커를 입력해 주세요.")
    st.stop()

try:
    full = load_history(ticker)
except Exception as e:
    st.error(f"주가 데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요. ({e})")
    st.stop()

if full.empty:
    st.error("데이터를 찾을 수 없습니다. 티커 철자(예: AAPL, NVDA)를 확인해 주세요.")
    st.stop()

try:
    info = load_info(ticker)
except Exception:
    info = {}
    st.warning("재무지표를 불러오지 못했습니다. 차트와 백테스팅은 사용할 수 있습니다.")

offsets = {
    "6mo": pd.DateOffset(months=6), "1y": pd.DateOffset(years=1),
    "2y": pd.DateOffset(years=2), "5y": pd.DateOffset(years=5),
}
start = full.index[-1] - offsets[period]

tab1, tab2, tab3, tab4, tab5 = st.tabs(["차트 & 지표", "기업 비교 표", "최신 뉴스 & AI 프롬프트", "전략 백테스팅", "시장 현황"])

# ---------- 탭 1: 차트 & 지표 ----------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    price = info.get("currentPrice")
    c1.metric("현재 주가", "N/A" if price is None else f"${price:,.2f}")
    c2.metric("PER", fmt(info.get("trailingPE")))
    c3.metric("PBR", fmt(info.get("priceToBook")))
    c4.metric("ROE", fmt(info.get("returnOnEquity"), 100, "%"))

    # 전체 데이터로 이동평균을 구한 뒤 기간을 자름
    close = full["Close"]
    st.subheader(f"{ticker} 주가 차트")
    line_chart([
        (close[start:], "Close", "white", "-"),
        (close.rolling(20).mean()[start:], "MA20", "deepskyblue", "--"),
        (close.rolling(60).mean()[start:], "MA60", "tomato", "--"),
    ], f"{ticker} Price & Moving Averages ({period})")

    # 거래량
    st.subheader("거래량")
    st.bar_chart(full["Volume"][start:], height=220)

    # RSI (14일, Wilder 방식)
    st.subheader("RSI (14일)")
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rsi = (100 - 100 / (1 + gain / loss))[start:]
    line_chart([
        (rsi, "RSI", "violet", "-"),
        (pd.Series(70, index=rsi.index), "70", "tomato", "--"),
        (pd.Series(30, index=rsi.index), "30", "lime", "--"),
    ], f"{ticker} RSI")
    st.caption("보통 70 이상은 과매수, 30 이하는 과매도로 해석하지만 매매 신호를 보장하지는 않습니다.")

    # S&P 500 대비 상대 성과
    st.subheader("S&P 500 대비 상대 성과 (시작 = 100)")
    try:
        both = pd.concat([daily_close(ticker), daily_close("^GSPC")], axis=1, join="inner").dropna()
        both.columns = ["stock", "index"]
        both = both[both.index >= pd.Timestamp(start.date())]
        both = both / both.iloc[0] * 100
        line_chart([
            (both["stock"], ticker, "white", "-"),
            (both["index"], "S&P 500", "orange", "-"),
        ], f"{ticker} vs S&P 500")
        gap = both["stock"].iloc[-1] - both["index"].iloc[-1]
        st.metric("S&P 500 대비 수익률 차이", f"{gap:+.2f}%p")
    except Exception:
        st.warning("S&P 500 비교 데이터를 불러오지 못했습니다.")

# ---------- 탭 2: 기업 비교 ----------
with tab2:
    st.subheader("주요 기업 핵심 지표 비교")
    compare_input = st.text_input("비교할 티커를 쉼표(,)로 구분해 입력", "AAPL, MSFT, NVDA, GOOGL")

    if st.button("비교 표 생성"):
        rows, failed = [], []
        names = dict.fromkeys(t.strip().upper() for t in compare_input.split(",") if t.strip())
        for t in names:
            try:
                d = load_info(t)
                if not d.get("shortName"):
                    failed.append(t)
                    continue
                cap, roe = d.get("marketCap"), d.get("returnOnEquity")
                rows.append({
                    "Ticker": t,
                    "Name": d["shortName"],
                    "Price ($)": d.get("currentPrice"),
                    "Market Cap ($B)": None if cap is None else round(cap / 1e9, 1),
                    "PER": d.get("trailingPE"),
                    "PBR": d.get("priceToBook"),
                    "ROE (%)": None if roe is None else round(roe * 100, 2),
                })
            except Exception:
                failed.append(t)
        df = pd.DataFrame(rows)
        if rows:
            df = df.sort_values("Market Cap ($B)", ascending=False)
        st.session_state["compare"] = (df, failed)

    if "compare" in st.session_state:
        df, failed = st.session_state["compare"]
        if failed:
            st.warning(f"불러오지 못한 티커: {', '.join(failed)}")
        if not df.empty:
            st.dataframe(df.round(2), width="stretch", hide_index=True)
            st.download_button(
                "비교 표 CSV 다운로드", df.to_csv(index=False).encode("utf-8-sig"),
                f"stock_comparison_{datetime.date.today()}.csv", "text/csv",
            )

# ---------- 탭 3: 뉴스 & AI 프롬프트 ----------
with tab3:
    st.subheader(f"{ticker} 최신 뉴스")
    try:
        news_list = yf.Ticker(ticker).news or []
    except Exception:
        news_list = []

    titles = []
    for item in news_list[:5]:
        content = item.get("content") or item
        title = content.get("title", "제목 없음")
        url_info = content.get("canonicalUrl")
        link = url_info.get("url", "") if isinstance(url_info, dict) else item.get("link", "")
        titles.append(title)
        st.markdown(f"- [{title}]({link})" if link else f"- {title}")
    if not titles:
        st.info("가져올 수 있는 최신 뉴스가 없습니다.")

    st.divider()
    st.subheader("무료 AI(ChatGPT / Gemini) 분석용 프롬프트")
    headlines = "\n".join(f"- {t}" for t in titles) or "- 수집된 뉴스 없음"
    st.code(f"""아래는 {datetime.date.today()} 기준 {ticker} ({info.get('shortName', 'N/A')})의 데이터와 최신 뉴스 제목이야.
초보 투자자가 이해할 수 있도록 다음 3가지를 정리해 줘.
(주의: 확정적인 매수/매도 추천은 하지 말고, 객관적인 지표와 뉴스 해석 위주로 설명해 줘.)

1. 현재 재무지표(PER, PBR, ROE)를 바탕으로 본 기업 특징 요약
2. 아래 최신 뉴스 제목들이 주가에 긍정적/부정적/중립적으로 작용할 수 있는 포인트
3. 투자 판단 전에 추가로 확인해야 할 핵심 체크포인트 2가지

[재무 데이터]
- 현재 주가(USD): {fmt(info.get('currentPrice'))}
- PER: {fmt(info.get('trailingPE'))}
- PBR: {fmt(info.get('priceToBook'))}
- ROE: {fmt(info.get('returnOnEquity'), 100, '%')}

[최신 뉴스 제목]
{headlines}""", language="text")

# ---------- 탭 4: 백테스팅 ----------
with tab4:
    st.subheader(f"{ticker} 이동평균선 전략 백테스팅 ({period})")
    st.caption("규칙: 단기선 > 장기선이면 보유, 아니면 현금. 세금·환율·배당 재투자 세부사항은 단순화한 학습용입니다.")

    c1, c2, c3 = st.columns(3)
    short_win = c1.number_input("단기 이동평균선(일)", 5, 50, 20)
    long_win = c2.number_input("장기 이동평균선(일)", 20, 200, 60)
    fee = c3.number_input("편도 거래비용(%)", 0.0, 2.0, 0.1, 0.05) / 100

    if short_win >= long_win:
        st.warning("단기선은 장기선보다 짧아야 합니다.")
    elif len(full) <= long_win:
        st.warning("상장 기간이 짧아 이 장기선으로는 계산할 수 없습니다.")
    else:
        bt = full[["Close"]].copy()
        signal = bt["Close"].rolling(short_win).mean() > bt["Close"].rolling(long_win).mean()
        bt["Return"] = bt["Close"].pct_change()
        bt["Held"] = signal.astype(int).shift(1)  # 미래 참조 방지
        bt = bt[bt.index >= start].copy()
        # 조회 첫날 종가를 시작점으로 설정
        bt.iloc[0, bt.columns.get_loc("Return")] = 0
        bt.iloc[0, bt.columns.get_loc("Held")] = 0
        bt = bt.fillna(0)

        trades = bt["Held"].diff().abs().fillna(0)
        strategy_ret = (1 + bt["Return"] * bt["Held"]) * (1 - trades * fee) - 1
        hold_ret = bt["Return"].copy()
        hold_ret.iloc[0] = -fee  # 최초 매수 비용

        results = {}
        for name, ret in [("단순 보유", hold_ret), (f"전략 {short_win}/{long_win}", strategy_ret)]:
            curve = (1 + ret).cumprod()
            peak = curve.cummax().clip(lower=1)
            std = ret.iloc[1:].std()
            results[name] = {
                "curve": curve,
                "total": (curve.iloc[-1] - 1) * 100,
                "mdd": (curve / peak - 1).min() * 100,
                "sharpe": ret.iloc[1:].mean() / std * 252 ** 0.5 if std > 0 else None,
            }

        for col, (name, r) in zip(st.columns(2), results.items()):
            col.markdown(f"**{name}**")
            col.metric("누적 수익률", f"{r['total']:.2f}%")
            col.metric("최대 낙폭 (MDD)", f"{r['mdd']:.2f}%")
            col.metric("샤프 비율", fmt(r["sharpe"]))
        st.metric("전략 매매 횟수 (매수+매도)", int(trades.sum()))
        st.caption("샤프 비율은 연 252거래일, 무위험수익률 0% 기준입니다.")

        hold, strat = (r["curve"] for r in results.values())
        line_chart([
            (hold, "Buy & Hold", "silver", "-"),
            (strat, f"MA Strategy ({short_win}/{long_win})", "lime", "-"),
        ], f"{ticker} Cumulative Return (Start = 1.0)")

# ---------- 탭 5: 시장 현황 ----------
with tab5:
    st.subheader("주요 지수 및 시장 지표")
    st.caption("가장 최근 값과 직전 거래일 대비 변화입니다. 실시간과 차이가 있을 수 있습니다.")
    markets = {
        "S&P 500": "^GSPC", "나스닥": "^IXIC", "다우존스": "^DJI", "러셀 2000": "^RUT",
        "VIX (변동성)": "^VIX", "미 10년물 금리": "^TNX", "USD/CAD": "CAD=X",
    }
    cols = st.columns(4)
    curves = []
    for i, (name, symbol) in enumerate(markets.items()):
        try:
            c = daily_close(symbol)
            last, prev = c.iloc[-1], c.iloc[-2]
            if symbol == "^TNX":
                value, delta = f"{last:.2f}%", f"{last - prev:+.2f}%p"
            else:
                value = f"{last:,.4f}" if symbol == "CAD=X" else f"{last:,.2f}"
                delta = f"{(last / prev - 1) * 100:+.2f}%"
            cols[i % 4].metric(name, value, delta, delta_color="inverse" if symbol == "^VIX" else "normal")
            if i < 4:
                curves.append((symbol, c[c.index >= pd.Timestamp(start.date())]))
        except Exception:
            cols[i % 4].metric(name, "N/A")

    if curves:
        both = pd.concat(dict(curves), axis=1).dropna()
        both = both / both.iloc[0] * 100
        colors = {"^GSPC": "orange", "^IXIC": "deepskyblue", "^DJI": "white", "^RUT": "lime"}
        line_chart([(both[k], k, colors[k], "-") for k in both.columns],
                   f"Major Indices ({period}, Start = 100)")

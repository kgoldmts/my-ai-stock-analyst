import datetime
import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# 1. 웹페이지 기본 설정
st.set_page_config(page_title="My AI Stock Analyst", layout="wide")
st.title("My AI Stock Analyst 대시보드")
st.write("미국 주식의 차트, RSI·거래량, 재무지표, 매출 추이, AI 프롬프트, 전략 백테스팅을 한곳에서 관리합니다.")

# 2. 왼쪽 사이드바 설정 & 관심종목 빠른 선택
st.sidebar.header("분석 설정")

# 세션 상태로 현재 선택된 티커 기억 (버튼 클릭과 직접 입력 모두 지원)
if "selected_ticker" not in st.session_state:
    st.session_state.selected_ticker = "AAPL"

st.sidebar.caption("관심종목 빠른 선택")
watchlist = ["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "AMZN"]
w_cols = st.sidebar.columns(3)
for i, sym in enumerate(watchlist):
    if w_cols[i % 3].button(sym, use_container_width=True):
        st.session_state.selected_ticker = sym

ticker_input = st.sidebar.text_input(
    "단일 종목 티커 직접 입력",
    value=st.session_state.selected_ticker
).upper().strip()
st.session_state.selected_ticker = ticker_input

period = st.sidebar.selectbox("조회 기간 선택", ["6mo", "1y", "2y", "5y"], index=1)

# 3. 탭 5개 만들기
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "차트 & 지표",
    "기업 비교 표",
    "최신 뉴스 & AI 프롬프트",
    "전략 백테스팅",
    "매출·순이익 추이"
])

# 공통 데이터 불러오기 (오류 방어)
stock = yf.Ticker(ticker_input)
hist = pd.DataFrame()
info = {}
try:
    hist = stock.history(period=period)
except Exception:
    pass
try:
    info = stock.info or {}
except Exception:
    pass

# RSI(14일) 계산 함수
def calculate_rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))

# ---------- [탭 1] 단일 종목 차트, 거래량 & RSI ----------
with tab1:
    if not hist.empty:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("현재 주가", f"${info.get('currentPrice', 'N/A')}")
        col2.metric("PER", round(info["trailingPE"], 2) if info.get("trailingPE") else "N/A")
        col3.metric("PBR", round(info["priceToBook"], 2) if info.get("priceToBook") else "N/A")
        roe = info.get("returnOnEquity")
        col4.metric("ROE", f"{roe * 100:.2f}%" if roe is not None else "N/A")

        hist["MA20"] = hist["Close"].rolling(window=20).mean()
        hist["MA60"] = hist["Close"].rolling(window=60).mean()
        hist["RSI14"] = calculate_rsi(hist["Close"], window=14)

        # 주가 + 거래량 + RSI 3단 차트
        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(10, 8), sharex=True,
            gridspec_kw={"height_ratios": [3, 1, 1]}
        )

        # 1) 주가 및 이동평균선
        ax1.plot(hist.index, hist["Close"], label="Close", color="black")
        ax1.plot(hist.index, hist["MA20"], label="MA20", color="blue", linestyle="--")
        ax1.plot(hist.index, hist["MA60"], label="MA60", color="red", linestyle="--")
        ax1.set_title(f"{ticker_input} Price, Volume & RSI ({period})")
        ax1.legend()
        ax1.grid(True)

        # 2) 거래량
        ax2.bar(hist.index, hist["Volume"], color="steelblue", alpha=0.6)
        ax2.set_ylabel("Volume")
        ax2.grid(True)

        # 3) RSI (14일)
        ax3.plot(hist.index, hist["RSI14"], label="RSI(14)", color="purple")
        ax3.axhline(70, color="red", linestyle="--", linewidth=0.8, label="Overbought (70)")
        ax3.axhline(30, color="green", linestyle="--", linewidth=0.8, label="Oversold (30)")
        ax3.set_ylim(0, 100)
        ax3.set_ylabel("RSI")
        ax3.legend(loc="upper left", fontsize="small")
        ax3.grid(True)

        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.error("데이터를 찾을 수 없습니다. 티커 철자(예: AAPL, NVDA)를 확인해 주세요.")

# ---------- [탭 2] 여러 기업 비교 표 ----------
with tab2:
    st.subheader("주요 기업 핵심 지표 비교")
    compare_input = st.text_input("비교할 티커를 쉼표(,)로 구분해 입력", "AAPL, MSFT, NVDA, GOOGL")

    if st.button("비교 표 생성"):
        tickers = [t.strip().upper() for t in compare_input.split(",") if t.strip()]
        results = []
        for t in tickers:
            try:
                t_info = yf.Ticker(t).info or {}
            except Exception:
                t_info = {}
            results.append({
                "Ticker": t,
                "Name": t_info.get("shortName", "N/A"),
                "Price ($)": t_info.get("currentPrice"),
                "Market Cap ($B)": round(t_info.get("marketCap", 0) / 1_000_000_000, 1) if t_info.get("marketCap") else None,
                "PER": round(t_info.get("trailingPE"), 2) if t_info.get("trailingPE") else None,
                "PBR": round(t_info.get("priceToBook"), 2) if t_info.get("priceToBook") else None,
                "ROE (%)": round(t_info.get("returnOnEquity") * 100, 2) if t_info.get("returnOnEquity") is not None else None,
            })
        df = pd.DataFrame(results).sort_values(by="Market Cap ($B)", ascending=False, na_position="last")
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("비교 표 CSV 다운로드", csv, f"stock_comparison_{datetime.date.today()}.csv", "text/csv")

# ---------- [탭 3] 최신 뉴스 & AI 분석 프롬프트 ----------
with tab3:
    st.subheader(f"{ticker_input} 최신 뉴스")
    news_list = []
    try:
        news_list = stock.news or []
    except Exception:
        st.warning("현재 야후 파이낸스 뉴스 서버에 연결할 수 없어 뉴스는 생략하고 진행합니다.")

    news_titles = []
    if news_list:
        for item in news_list[:5]:
            content = item.get("content", item)
            title = content.get("title", "제목 없음")
            url_info = content.get("canonicalUrl")
            link = url_info.get("url", "") if isinstance(url_info, dict) else item.get("link", "")

            news_titles.append(title)
            if link:
                st.markdown(f"- [{title}]({link})")
            else:
                st.markdown(f"- {title}")
    else:
        st.info("가져올 수 있는 최신 뉴스가 없습니다.")

    st.divider()
    st.subheader("무료 AI(ChatGPT / Gemini) 분석용 프롬프트")
    today = datetime.date.today().strftime("%Y-%m-%d")
    headlines_text = "\n".join([f"- {t}" for t in news_titles]) if news_titles else "- 수집된 뉴스 없음"

    ai_prompt = f"""아래는 {today} 기준 {ticker_input} ({info.get('shortName', 'N/A')})의 실제 데이터와 최신 뉴스 제목이야.
초보 투자자가 이해할 수 있도록 다음 3가지를 정리해 줘.
(주의: 확정적인 매수/매도 추천은 하지 말고, 객관적인 지표와 뉴스 해석 위주로 설명해 줘.)

1. 현재 재무지표(PER, PBR, ROE)를 바탕으로 본 기업 특징 요약
2. 아래 최신 뉴스 제목들이 주가에 긍정적/부정적/중립적으로 작용할 수 있는 포인트
3. 투자 판단 전에 추가로 확인해야 할 핵심 체크포인트 2가지

[실제 재무 데이터]
- 현재 주가: ${info.get('currentPrice', 'N/A')}
- PER: {info.get('trailingPE', 'N/A')}
- PBR: {info.get('priceToBook', 'N/A')}
- ROE: {f"{info['returnOnEquity'] * 100:.2f}%" if info.get('returnOnEquity') is not None else 'N/A'}

[최신 뉴스 제목]
{headlines_text}"""

    st.code(ai_prompt, language="text")

# ---------- [탭 4] 이동평균선 전략 백테스팅 ----------
with tab4:
    st.subheader(f"{ticker_input} 이동평균선 전략 백테스팅 ({period})")
    st.caption("규칙: 단기선 > 장기선이면 보유(1), 아니면 현금 대기(0). 수수료·세금 미반영 단순 학습용입니다.")

    c1, c2 = st.columns(2)
    short_win = c1.number_input("단기 이동평균선(일)", min_value=5, max_value=50, value=20)
    long_win = c2.number_input("장기 이동평균선(일)", min_value=20, max_value=200, value=60)

    if not hist.empty and len(hist) > long_win:
        bt = hist[["Close"]].copy()
        bt["MA_Short"] = bt["Close"].rolling(window=short_win).mean()
        bt["MA_Long"] = bt["Close"].rolling(window=long_win).mean()
        bt["Daily_Return"] = bt["Close"].pct_change()
        bt["Signal"] = (bt["MA_Short"] > bt["MA_Long"]).astype(int)
        bt["Strategy_Return"] = bt["Daily_Return"] * bt["Signal"].shift(1)

        bt["Buy_Hold"] = (1 + bt["Daily_Return"].fillna(0)).cumprod()
        bt["Strategy"] = (1 + bt["Strategy_Return"].fillna(0)).cumprod()

        bh_pct = (bt["Buy_Hold"].iloc[-1] - 1) * 100
        st_pct = (bt["Strategy"].iloc[-1] - 1) * 100

        m1, m2 = st.columns(2)
        m1.metric("단순 보유 (Buy & Hold)", f"{bh_pct:.2f}%")
        m2.metric(f"이동평균선 전략 ({short_win}/{long_win}일)", f"{st_pct:.2f}%")

        fig_bt, ax_bt = plt.subplots(figsize=(10, 4))
        ax_bt.plot(bt.index, bt["Buy_Hold"], label="Buy & Hold", color="gray")
        ax_bt.plot(bt.index, bt["Strategy"], label=f"MA Strategy ({short_win}/{long_win})", color="green")
        ax_bt.set_title(f"{ticker_input} Cumulative Return (Start = 1.0)")
        ax_bt.legend()
        ax_bt.grid(True)
        st.pyplot(fig_bt)
    else:
        st.warning("선택한 조회 기간이 장기 이동평균선보다 짧습니다. 왼쪽 사이드바에서 기간을 늘려 주세요 (예: 1y, 2y, 5y).")

# ---------- [탭 5] 매출·순이익 추이 ----------
with tab5:
    st.subheader(f"{ticker_input} 연간 매출 & 순이익 추이")
    st.caption("단위: 10억 달러 ($B)")

    try:
        fin = stock.financials
    except Exception:
        fin = pd.DataFrame()

    if fin is not None and not fin.empty:
        rev_row = fin.loc["Total Revenue"] if "Total Revenue" in fin.index else None
        ni_row = fin.loc["Net Income"] if "Net Income" in fin.index else None

        if rev_row is not None or ni_row is not None:
            fin_df = pd.DataFrame()
            if rev_row is not None:
                fin_df["Revenue ($B)"] = rev_row / 1_000_000_000
            if ni_row is not None:
                fin_df["Net Income ($B)"] = ni_row / 1_000_000_000

            # 오래된 연도 -> 최신 연도 순으로 정렬
            fin_df = fin_df.sort_index()
            fin_df.index = fin_df.index.strftime("%Y")

            fig_fin, ax_fin = plt.subplots(figsize=(10, 4))
            fin_df.plot(kind="bar", ax=ax_fin, color=["steelblue", "seagreen"])
            ax_fin.set_title(f"{ticker_input} Annual Revenue & Net Income ($B)")
            ax_fin.set_ylabel("Billion USD ($B)")
            ax_fin.set_xlabel("Fiscal Year")
            ax_fin.grid(axis="y")
            plt.xticks(rotation=0)
            st.pyplot(fig_fin)

            st.dataframe(fin_df.round(2), use_container_width=True)
        else:
            st.info("이 종목의 매출/순이익 항목을 찾을 수 없습니다.")
    else:
        st.info("현재 야후 파이낸스에서 연간 재무제표 데이터를 가져오지 못했습니다.")

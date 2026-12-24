import datetime
import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# 1. 웹페이지 기본 설정
st.set_page_config(page_title="My AI Stock Analyst", layout="wide")
st.title("My AI Stock Analyst 대시보드")
st.write("미국 주식의 차트, 재무지표, AI 프롬프트, 전략 백테스팅을 한곳에서 관리합니다.")

# 2. 왼쪽 사이드바 설정
st.sidebar.header("분석 설정")
ticker_input = st.sidebar.text_input("단일 종목 티커 입력", value="AAPL").upper().strip()
period = st.sidebar.selectbox("조회 기간 선택", ["6mo", "1y", "2y", "5y"], index=1)

# 3. 탭 4개 만들기
tab1, tab2, tab3, tab4 = st.tabs(["차트 & 지표", "기업 비교 표", "최신 뉴스 & AI 프롬프트", "전략 백테스팅"])

# 공통 데이터 불러오기
stock = yf.Ticker(ticker_input)
hist = stock.history(period=period)
info = stock.info

# ---------- [탭 1] 단일 종목 차트 & 지표 ----------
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

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(hist.index, hist["Close"], label="Close", color="black")
        ax.plot(hist.index, hist["MA20"], label="MA20", color="blue", linestyle="--")
        ax.plot(hist.index, hist["MA60"], label="MA60", color="red", linestyle="--")
        ax.set_title(f"{ticker_input} Price & Moving Averages ({period})")
        ax.legend()
        ax.grid(True)

        st.subheader(f"{ticker_input} 주가 차트")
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
            t_info = yf.Ticker(t).info
            results.append({
                "Ticker": t,
                "Name": t_info.get("shortName", "N/A"),
                "Price ($)": t_info.get("currentPrice"),
                "Market Cap ($B)": round(t_info.get("marketCap", 0) / 1_000_000_000, 1),
                "PER": round(t_info.get("trailingPE"), 2) if t_info.get("trailingPE") else None,
                "PBR": round(t_info.get("priceToBook"), 2) if t_info.get("priceToBook") else None,
                "ROE (%)": round(t_info.get("returnOnEquity") * 100, 2) if t_info.get("returnOnEquity") else None,
            })
        df = pd.DataFrame(results).sort_values(by="Market Cap ($B)", ascending=False)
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

        # 1) 일간 수익률 계산
        bt["Daily_Return"] = bt["Close"].pct_change()

        # 2) 신호 생성 (단기선 > 장기선이면 1, 아니면 0)
        bt["Signal"] = (bt["MA_Short"] > bt["MA_Long"]).astype(int)

        # 3) 하루 뒤 수익률에 신호 적용 (shift(1)로 미래 참조 방지)
        bt["Strategy_Return"] = bt["Daily_Return"] * bt["Signal"].shift(1)

        # 4) 누적 수익률 계산 (초기 자산 1.0 기준)
        bt["Buy_Hold"] = (1 + bt["Daily_Return"].fillna(0)).cumprod()
        bt["Strategy"] = (1 + bt["Strategy_Return"].fillna(0)).cumprod()

        # 최종 수익률(%) 카드 출력
        bh_pct = (bt["Buy_Hold"].iloc[-1] - 1) * 100
        st_pct = (bt["Strategy"].iloc[-1] - 1) * 100

        m1, m2 = st.columns(2)
        m1.metric("단순 보유 (Buy & Hold)", f"{bh_pct:.2f}%")
        m2.metric(f"이동평균선 전략 ({short_win}/{long_win}일)", f"{st_pct:.2f}%")

        # 누적 자산 곡선 차트
        fig_bt, ax_bt = plt.subplots(figsize=(10, 4))
        ax_bt.plot(bt.index, bt["Buy_Hold"], label="Buy & Hold", color="gray")
        ax_bt.plot(bt.index, bt["Strategy"], label=f"MA Strategy ({short_win}/{long_win})", color="green")
        ax_bt.set_title(f"{ticker_input} Cumulative Return (Start = 1.0)")
        ax_bt.legend()
        ax_bt.grid(True)
        st.pyplot(fig_bt)
    else:
        st.warning("선택한 조회 기간이 장기 이동평균선보다 짧습니다. 왼쪽 사이드바에서 기간을 늘려 주세요 (예: 1y, 2y, 5y).")

"""
SK하이닉스 데이터 정제 및 피처 생성
- 뉴스 CSV에서 주 단위 키워드 카운트 피처 생성
- 주가 CSV를 주 단위로 집계
- 둘을 병합하여 머신러닝용 최종 데이터셋 만들기
"""

import pandas as pd


# ===== 1. 키워드 사전 =====
keywords = {
    # 카테고리 1: 제품/기술
    "product": ["HBM", "D램", "DRAM", "낸드", "NAND",
                "메모리", "반도체", "SSD", "MCP", "칩"],
    # 카테고리 2: AI 수요
    "ai_demand": ["AI", "엔비디아", "GPU", "데이터센터",
                  "챗GPT", "추론", "젠슨"],
    # 카테고리 3: 실적/재무
    "earnings": ["영업이익", "매출", "실적", "어닝",
                 "성과급", "흑자", "적자", "분기", "배당", "투자"],
    # 카테고리 4: 지정학/규제
    "geopolitics": ["미중", "관세", "수출규제", "중국",
                    "트럼프", "제재", "보조금", "유출", "환율","미국"],
    # 카테고리 5: 경쟁사
    "competition": ["삼성전자", "마이크론", "TSMC", "파운드리", "삼성", "삼전"],
    # 카테고리 6: 시장 상태 (중립)
    "market_state": ["코스피", "코스닥", "증시", "외국인",
                     "기관", "개인", "시가총액", "거래일", "외인"],
    # 카테고리 7: 상승 심리
    "sentiment_up": ["상승", "급등", "돌파", "강세", "회복",
                     "최고치", "랠리", "신고가", "강보합", "연속", "사상"],
    # 카테고리 8: 하락 심리
    "sentiment_down": ["하락", "급락", "약세", "약보합",
                       "폭락", "붕괴", "후퇴", "팔자"],
}


def count_keywords_in_text(text, word_list):
    """텍스트에서 키워드 등장 횟수 카운트"""
    if pd.isna(text):
        return 0
    return sum(text.count(w) for w in word_list)


def build_news_features(news_csv_path):
    """
    뉴스 CSV → 주 단위 키워드 카운트 피처
    """
    print("=" * 60)
    print("1단계: 뉴스 데이터 정제 및 피처 생성")
    print("=" * 60)

    news = pd.read_csv(news_csv_path, encoding="utf-8-sig")
    print(f"원본 뉴스 개수: {len(news)}")

    # 필요한 컬럼만 남기기 (relative_date, press는 품질 문제로 제외)
    news = news[["period_start", "title", "description"]].copy()

    # 중복 제목 제거
    news = news.drop_duplicates(subset=["title"])
    print(f"중복 제거 후: {len(news)}")

    # 결측치 제거 (제목 없는 기사)
    news = news.dropna(subset=["title"])
    print(f"결측치 제거 후: {len(news)}")

    # 날짜 변환
    news["week_start"] = pd.to_datetime(news["period_start"], format="%Y.%m.%d")

    # 주 시작일을 월요일로 통일 (주가와 맞추기 위해)
    news["week_start"] = news["week_start"] - pd.to_timedelta(
        news["week_start"].dt.dayofweek, unit="D"
    )

    # 검색 대상 텍스트: 제목 + 본문 요약
    news["text"] = news["title"].fillna("") + " " + news["description"].fillna("")

    # 주 단위로 그룹핑하여 키워드 카운트
    weekly_features = []
    for week, group in news.groupby("week_start"):
        all_text = " ".join(group["text"].tolist())
        row = {
            "week_start": week,
            "news_count": len(group)
        }
        for category, word_list in keywords.items():
            row[f"kw_{category}"] = count_keywords_in_text(all_text, word_list)
        weekly_features.append(row)

    features_df = pd.DataFrame(weekly_features).sort_values("week_start").reset_index(drop=True)
    print(f"\n주 단위 피처: {len(features_df)}주")
    print(f"피처 컬럼: {list(features_df.columns)}")

    return features_df


def build_weekly_price(price_csv_path):
    """
    일 단위 주가 CSV → 주 단위 집계
    """
    print("\n" + "=" * 60)
    print("2단계: 주가 데이터 주 단위 집계")
    print("=" * 60)

    price = pd.read_csv(price_csv_path)
    price["date"] = pd.to_datetime(price["date"])
    print(f"원본 주가 일수: {len(price)}")

    # 주 시작일(월요일) 계산
    price["week_start"] = price["date"] - pd.to_timedelta(
        price["date"].dt.dayofweek, unit="D"
    )

    # 주 단위 집계: 시가=월요일 시가, 종가=금요일 종가, 고가=주간 최고, 저가=주간 최저
    weekly_price = price.groupby("week_start").agg(
        open=("open", "first"),
        close=("close", "last"),
        high=("high", "max"),
        low=("low", "min"),
        volume=("volume", "sum")
    ).reset_index()

    # 주간 수익률과 예측 타겟
    weekly_price["weekly_return"] = weekly_price["close"].pct_change()
    weekly_price["next_week_close"] = weekly_price["close"].shift(-1)
    weekly_price["direction"] = (
        weekly_price["next_week_close"] > weekly_price["close"]
    ).astype(int)

    print(f"주 단위 주가: {len(weekly_price)}주")
    return weekly_price


def merge_and_save(news_features, weekly_price, output_path):
    """
    뉴스 피처 + 주가 데이터 병합
    """
    print("\n" + "=" * 60)
    print("3단계: 병합 및 저장")
    print("=" * 60)

    # inner join: 양쪽 모두 있는 주만 사용
    merged = pd.merge(weekly_price, news_features, on="week_start", how="inner")

    # 시계열 피처 추가 (lag, rolling)
    # 중요: shift(1)로 과거 값만 사용 → 미래 정보 누수 방지
    for col in ["kw_product", "kw_ai_demand", "kw_earnings", "kw_geopolitics",
                "kw_competition", "kw_market_state", "kw_sentiment_up", "kw_sentiment_down"]:
        merged[f"{col}_lag1"] = merged[col].shift(1)
        merged[f"{col}_ma2"] = merged[col].shift(1).rolling(2).mean()   #2주평균
        merged[f"{col}_ma3"] = merged[col].shift(1).rolling(3).mean()   #3주평균

    merged["close_lag1"] = merged["close"].shift(1)
    merged["return_lag1"] = merged["weekly_return"].shift(1)
    merged["volume_lag1"] = merged["volume"].shift(1)

    # 결측치 제거 (lag 때문에 앞쪽 몇 주는 NaN)
    before = len(merged)
    merged = merged.dropna()
    print(f"결측치 제거: {before} → {len(merged)}주")

    # 저장
    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n최종 데이터셋 저장: {output_path}")
    print(f"총 {len(merged)}주 × {len(merged.columns)}컬럼")

    # 샘플 출력
    print("\n=== 샘플 (앞 3줄) ===")
    print(merged.head(3).to_string())

    print("\n=== 가격 변동 요약 ===")
    print(f"첫 주 종가: {merged['close'].iloc[0]:,.0f}원")
    print(f"마지막 주 종가: {merged['close'].iloc[-1]:,.0f}원")
    print(f"전체 상승률: {(merged['close'].iloc[-1] / merged['close'].iloc[0] - 1) * 100:.1f}%")

    # 상승/하락 주의 비율
    up_ratio = merged["direction"].mean() * 100
    print(f"\n다음 주 상승 비율: {up_ratio:.1f}% (baseline = 예측이 의미 있으려면 여기를 이겨야 함)")

    return merged


def main():
    # 파일 경로 (본인 환경에 맞게)
    NEWS_CSV = "sk_hynix_news.csv"          # 크롤링 결과
    PRICE_CSV = "sk_hynix_price.csv"        # yfinance 결과
    OUTPUT_CSV = "sk_hynix_dataset.csv"     # 최종 학습용

    # 1. 뉴스 피처 생성
    news_features = build_news_features(NEWS_CSV)

    # 2. 주가 주 단위 집계
    weekly_price = build_weekly_price(PRICE_CSV)

    # 3. 병합 + 시계열 피처 + 저장
    merged = merge_and_save(news_features, weekly_price, OUTPUT_CSV)

    print("\n" + "=" * 60)
    print("완료! 다음 단계: 모델 학습")
    print("=" * 60)


if __name__ == "__main__":
    main()
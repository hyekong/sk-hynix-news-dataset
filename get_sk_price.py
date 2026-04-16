"""
SK하이닉스 주가 데이터 다운로드
yfinance 라이브러리 사용 - 야후 파이낸스에서 무료로 받음
"""

import yfinance as yf
import pandas as pd

# SK하이닉스 종목코드: 000660.KS (한국 거래소는 .KS 붙임)
ticker = "000660.KS"

# 2년치 다운로드
sk = yf.download(ticker, start="2024-04-14", end="2026-04-14")

# 컬럼 정리 - 우리가 쓸 것만
sk = sk.reset_index()  # Date 인덱스를 일반 컬럼으로
sk.columns = [c if isinstance(c, str) else c[0] for c in sk.columns]  # 멀티인덱스 평탄화

# 핵심 컬럼만 추출
sk_clean = sk[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()

# 한국식 컬럼명 (선택사항, 발표자료 만들 때 보기 좋음)
sk_clean.columns = ["date", "open", "high", "low", "close", "volume"]

# 추가 피처: 일별 수익률, 다음날 가격(예측 타겟)
sk_clean["return"] = sk_clean["close"].pct_change()  # 전일 대비 변화율
sk_clean["next_close"] = sk_clean["close"].shift(-1)  # 다음날 종가 (예측 대상)
sk_clean["direction"] = (sk_clean["return"] > 0).astype(int)  # 1=오름, 0=내림

# 저장
sk_clean.to_csv("sk_hynix_price.csv", index=False, encoding="utf-8-sig")

# 확인
print("===== SK하이닉스 주가 데이터 =====")
print(f"기간: {sk_clean['date'].min()} ~ {sk_clean['date'].max()}")
print(f"총 {len(sk_clean)}일치 데이터")
print(f"\n첫 5줄:")
print(sk_clean.head())
print(f"\n마지막 5줄:")
print(sk_clean.tail())
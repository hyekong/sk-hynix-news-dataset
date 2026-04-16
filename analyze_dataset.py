"""
SK하이닉스 뉴스 데이터셋 분석 및 시각화
- 데이터셋에서 인사이트 추출 (상관관계, 분위기, 사례 분석)
- 발표용 차트 4장 생성:
    chart1_correlation.png   : 키워드별 상관관계
    chart2_price_keywords.png: 주가 + 상승/하락 심리 시계열
    chart3_quartile.png      : 뉴스 분위기별 다음 주 수익률
    chart9_best_week.png     : 폭등 1위 주 키워드 분포
    chart_worst_week.png     : 폭락 1위 주 키워드 분포
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# 한글 폰트 (Windows)
mpl.rcParams["font.family"] = "Malgun Gothic"
mpl.rcParams["axes.unicode_minus"] = False


# ==================== 1. 데이터 로드 ====================

df = pd.read_csv("sk_hynix_dataset.csv")
df["week_start"] = pd.to_datetime(df["week_start"])
df["next_return"] = (df["next_week_close"] - df["close"]) / df["close"]

# 뉴스 개수가 너무 적은 주(수집 불완전)는 분석에서 제외
df = df[df["news_count"] >= 50].copy()

print("=" * 60)
print("SK하이닉스 뉴스 데이터셋 분석")
print("=" * 60)
print(f"분석 대상: {len(df)}주 "
      f"({df['week_start'].min().date()} ~ {df['week_start'].max().date()})")

# 키워드 컬럼 정의
kw_cols = ["kw_product", "kw_ai_demand", "kw_earnings", "kw_geopolitics",
           "kw_competition", "kw_market_state", "kw_sentiment_up", "kw_sentiment_down"]
kw_labels_kr = {
    "kw_product": "제품/HBM",
    "kw_ai_demand": "AI 수요",
    "kw_earnings": "실적/재무",
    "kw_geopolitics": "지정학",
    "kw_competition": "경쟁사",
    "kw_market_state": "시장 상태",
    "kw_sentiment_up": "상승 심리",
    "kw_sentiment_down": "하락 심리",
}


# ==================== 2. 인사이트 1: 키워드 상관관계 ====================

correlations = {col: df[col].corr(df["next_return"]) for col in kw_cols}
sorted_corr = sorted(correlations.items(), key=lambda x: x[1])

print("\n[인사이트 1] 키워드와 다음 주 수익률의 상관관계:")
for col, corr in sorted_corr:
    print(f"  {kw_labels_kr[col]:8s}  {corr:+.3f}")


# ==================== 3. 인사이트 2: 뉴스 분위기별 수익률 ====================

df["sentiment_ratio"] = df["kw_sentiment_up"] / (
    df["kw_sentiment_up"] + df["kw_sentiment_down"] + 1
)
df["ratio_bin"] = pd.cut(df["sentiment_ratio"], bins=4,
                         labels=["매우 부정", "부정", "긍정", "매우 긍정"])
quartile_returns = df.groupby("ratio_bin", observed=True)["next_return"].mean() * 100

print("\n[인사이트 2] 뉴스 분위기별 다음 주 평균 수익률:")
for label, ret in quartile_returns.items():
    print(f"  {label}: {ret:+.2f}%")


# ==================== 4. 인사이트 3: 폭등/폭락 사례 ====================

best = df.loc[df["weekly_return"].idxmax()]
worst = df.loc[df["weekly_return"].idxmin()]

print(f"\n[인사이트 3] 폭등 1위 주: {best['week_start'].date()} "
      f"({best['weekly_return']*100:+.2f}%)")
print(f"              폭락 1위 주: {worst['week_start'].date()} "
      f"({worst['weekly_return']*100:+.2f}%)")


# ==================== 5. 시각화 ====================

# 색상
COLOR_POS = "#0F6E56"      # 양의 상관 (녹색)
COLOR_NEG = "#B23A48"      # 음의 상관 (붉은색)
COLOR_NEUTRAL = "#888780"  # 중립
COLOR_UP = "#0F6E56"
COLOR_DOWN = "#B23A48"


# ---------- Chart 1: 키워드 상관관계 ----------

fig, ax = plt.subplots(figsize=(10, 6))
labels = [kw_labels_kr[c] for c, _ in sorted_corr]
values = [v for _, v in sorted_corr]
colors = [COLOR_POS if v > 0.15 else COLOR_NEG if v < -0.15 else COLOR_NEUTRAL
          for v in values]

ax.barh(labels, values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("다음 주 수익률과의 상관계수")
ax.set_title("키워드 카테고리별 주가 영향력", fontsize=14, fontweight="bold")
ax.set_xlim(-0.6, 0.6)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("chart1_correlation.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n✅ chart1_correlation.png")


# ---------- Chart 2: 주가 + 상승/하락 심리 시계열 ----------

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

ax1.plot(df["week_start"], df["close"] / 10000, color="#1A5490", linewidth=2)
ax1.fill_between(df["week_start"], df["close"] / 10000, alpha=0.2, color="#1A5490")
ax1.set_ylabel("종가 (만원)")
ax1.set_title(f"SK하이닉스 주가 추이 "
              f"({df['week_start'].min().strftime('%Y.%m')} ~ "
              f"{df['week_start'].max().strftime('%Y.%m')})",
              fontsize=14, fontweight="bold")
ax1.grid(alpha=0.3)

ax2.fill_between(df["week_start"], df["kw_sentiment_up"], alpha=0.5,
                 color=COLOR_UP, label="상승 심리 단어")
ax2.fill_between(df["week_start"], df["kw_sentiment_down"], alpha=0.5,
                 color=COLOR_DOWN, label="하락 심리 단어")
ax2.set_ylabel("주간 단어 등장 횟수")
ax2.set_xlabel("날짜")
ax2.legend(loc="upper left")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("chart2_price_keywords.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ chart2_price_keywords.png")


# ---------- Chart 3: 뉴스 분위기별 수익률 ----------

fig, ax = plt.subplots(figsize=(9, 6))
bin_colors = ["#B23A48", "#E67E51", "#5FAE91", "#0F6E56"]
bars = ax.bar(quartile_returns.index.astype(str), quartile_returns.values,
              color=bin_colors, width=0.6)

for bar, val in zip(bars, quartile_returns.values):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2,
            h + (0.3 if h >= 0 else -0.6),
            f"{val:+.2f}%",
            ha="center", fontsize=12, fontweight="bold")

ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("다음 주 평균 수익률 (%)")
ax.set_title("뉴스 분위기 → 다음 주 수익률", fontsize=14, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("chart3_quartile.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ chart3_quartile.png")


# ---------- Chart 4: 폭등 1위 주 키워드 분포 ----------

mean_all = df[kw_cols].mean()

fig, ax = plt.subplots(figsize=(10, 6))
labels = [kw_labels_kr[c] for c in kw_cols]
best_values = best[kw_cols].values
avg_values = mean_all.values

x = np.arange(len(kw_cols))
ax.bar(x - 0.2, avg_values, 0.4, label="전체 평균", color=COLOR_NEUTRAL)
ax.bar(x + 0.2, best_values, 0.4,
       label=f"폭등 주 ({best['week_start'].date()})", color=COLOR_POS)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("주간 단어 등장 횟수")
ax.set_title(f"폭등 1위 주 키워드 분포 ({best['weekly_return']*100:+.2f}%)",
             fontsize=14, fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("chart9_best_week.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ chart9_best_week.png (폭등 사례)")


# ---------- Chart 5: 폭락 1위 주 키워드 분포 ----------

fig, ax = plt.subplots(figsize=(10, 6))
worst_values = worst[kw_cols].values

ax.bar(x - 0.2, avg_values, 0.4, label="전체 평균", color=COLOR_NEUTRAL)
ax.bar(x + 0.2, worst_values, 0.4,
       label=f"폭락 주 ({worst['week_start'].date()})", color=COLOR_NEG)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("주간 단어 등장 횟수")
ax.set_title(f"폭락 1위 주 키워드 분포 ({worst['weekly_return']*100:+.2f}%)",
             fontsize=14, fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("chart_worst_week.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ chart_worst_week.png (폭락 사례)")


print("\n" + "=" * 60)
print("완료: 5장의 차트 생성됨")
print("=" * 60)

# -*- coding: utf-8 -*-
"""
03_탐색시각화.py
요약 통계량과 그래프로 '수출 중심 → 내수 중심' 변화가 보이는지 탐색한다.
  그림1 선그래프   : 주요 5개국의 수출비중·민간소비비중·순수출비중 추이
  그림2 선그래프+띠: 전체 국가 중앙값과 사분위 범위 추이 (세계 전체 흐름)
  그림3 상자그림   : 기간별 수출비중 분포
  그림4 산점도     : 국가별 수출비중 변화 vs 민간소비비중 변화
  그림5 히트맵     : 지표 간 상관계수
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from 공통설정 import DATA_DIR, FOCUS, PERIODS, save_fig

panel = pd.read_csv(DATA_DIR / "clean_패널.csv")
summary = pd.read_csv(DATA_DIR / "clean_국가요약.csv")
KEY = ["수출비중", "수입비중", "민간소비비중", "투자비중"]

# ── 요약 통계량 ────────────────────────────────────────
print("[요약 통계량] 전체 국가·연도 (단위: GDP 대비 %)")
stats = panel[KEY + ["순수출비중", "무역의존도"]].describe().round(1)
print(stats)
stats.to_csv(DATA_DIR / "요약통계량.csv", encoding="utf-8-sig")

print("\n[기간별 중앙값] (특잇값 국가 포함)")
print(panel.groupby("기간")[KEY + ["순수출비중"]].median().round(1))

# ── 그림1: 주요국 추이 ─────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), sharex=True)
focus = panel[panel["iso3"].isin(FOCUS)]
COLS1 = [("수출비중", "주요국 수출비중 추이 (외수)"),
         ("민간소비비중", "주요국 민간소비비중 추이 (내수)"),
         ("순수출비중", "주요국 순수출비중 추이 (수출-수입)")]
for iso, name in FOCUS.items():
    d = focus[focus["iso3"] == iso]
    for ax, (col, _) in zip(axes, COLS1):
        ax.plot(d["연도"], d[col], marker="o", ms=3, label=name)
for ax, (_, title) in zip(axes, COLS1):
    ax.set_title(title)
    ax.set_xlabel("연도")
    ax.set_ylabel("GDP 대비 비중 (%)")
    ax.axvspan(2008, 2009, color="gray", alpha=0.15)   # 금융위기
    ax.axvspan(2020, 2021, color="gray", alpha=0.15)   # 팬데믹
    ax.grid(alpha=0.3)
axes[2].axhline(0, color="k", lw=0.8)                  # 0 위 = 무역흑자
axes[2].legend(loc="upper left", bbox_to_anchor=(1, 1))
save_fig(fig, "그림1_주요국_추이.png")

# ── 그림2: 전체 국가 중앙값 + 사분위 범위 ────────────────
normal = panel[~panel["iso3"].isin(summary.loc[summary["특잇값"], "iso3"])]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, col in zip(axes, ["수출비중", "민간소비비중"]):
    q = normal.groupby("연도")[col].quantile([0.25, 0.5, 0.75]).unstack()
    ax.fill_between(q.index, q[0.25], q[0.75], alpha=0.25, label="사분위 범위(25~75%)")
    ax.plot(q.index, q[0.5], lw=2, label="중앙값")
    ax.set_title(f"전체 {normal['iso3'].nunique()}개국 {col} 분포 추이")
    ax.set_xlabel("연도")
    ax.set_ylabel("GDP 대비 비중 (%)")
    ax.grid(alpha=0.3)
    ax.legend()
save_fig(fig, "그림2_전체국가_추이.png")

# ── 그림3: 기간별 수출비중 상자그림 ─────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))
country_period = normal.groupby(["iso3", "기간"])["수출비중"].mean().reset_index()
sns.boxplot(data=country_period, x="기간", y="수출비중", order=list(PERIODS), ax=ax)
ax.set_title("기간별 국가 평균 수출비중 분포 (특잇값 국가 제외)")
ax.set_xlabel("")
ax.set_ylabel("GDP 대비 수출 (%)")
save_fig(fig, "그림3_기간별_상자그림.png")

# ── 그림4: 변화량 산점도 ───────────────────────────────
s = summary[~summary["특잇값"]]
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=s, x="수출비중_변화", y="민간소비비중_변화", hue="소득그룹", alpha=0.7, ax=ax)
ax.axhline(0, color="k", lw=0.8)
ax.axvline(0, color="k", lw=0.8)
for iso, name in FOCUS.items():
    r = s[s["iso3"] == iso]
    if len(r):
        ax.annotate(name, (r["수출비중_변화"].iloc[0], r["민간소비비중_변화"].iloc[0]),
                    fontsize=10, fontweight="bold", xytext=(4, 4), textcoords="offset points")
ax.text(0.02, 0.97, "왼쪽 위 = 수출↓·소비↑ (내수 전환형)", transform=ax.transAxes, va="top", fontsize=9)
ax.set_title("1기 → 3기 변화량: 수출비중 vs 민간소비비중")
ax.set_xlabel("수출비중 변화 (%p)")
ax.set_ylabel("민간소비비중 변화 (%p)")
ax.legend(title="소득그룹", fontsize=8)
save_fig(fig, "그림4_변화량_산점도.png")

# ── 그림5: 상관 히트맵 ─────────────────────────────────
# 순수출비중은 수출-수입으로 만든 값이라 상관 분석에서는 제외(중복)
fig, ax = plt.subplots(figsize=(6.5, 5))
corr = normal[KEY + ["무역의존도"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("지표 간 상관계수 (국가·연도 전체)")
save_fig(fig, "그림5_상관히트맵.png")
print("\n완료")

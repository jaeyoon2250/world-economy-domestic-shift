# -*- coding: utf-8 -*-
"""
05_추가분석.py
04단계 결과를 해석하기 위한 추가 분석 네 가지
  (A) 자원 수출국 가설: 수출이 줄고 소비가 는 나라들은 원자재 수출국인가? (독립표본 t-검정)
  (B) 경제 규모 가중: 나라 수가 아니라 GDP 규모로 보면 결과가 달라지는가?
  (C) 소득그룹 차이: 고소득국과 그 외 국가의 변화 방향이 다른가? (독립표본 t-검정)
  (D) 중국 전환점: 중국의 수출·소비 추세는 언제 꺾였는가? (구간별 선형 회귀)
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from 공통설정 import DATA_DIR, FOCUS, PERIODS, save_fig

panel = pd.read_csv(DATA_DIR / "clean_패널.csv")
summary = pd.read_csv(DATA_DIR / "clean_국가요약.csv")
world = pd.read_csv(DATA_DIR / "clean_세계집계.csv", index_col="연도")
outliers = summary.loc[summary["특잇값"], "iso3"]
s = summary[~summary["특잇값"]].copy()               # 특잇값 국가 제외 (04단계와 동일)
ALPHA = 0.05


def welch_test(a, b, name_a, name_b, col):
    """두 집단 평균 비교. 분산이 같다는 가정이 없는 Welch t-검정을 사용"""
    t, p = stats.ttest_ind(a, b, equal_var=False)
    u_p = stats.mannwhitneyu(a, b).pvalue          # 정규성 가정 없는 검정으로 교차 확인
    verdict = "차이 있음" if p < ALPHA else "차이 없음"
    print(f"  {col}: {name_a} {a.mean():+.2f}%p (n={len(a)}) vs {name_b} {b.mean():+.2f}%p (n={len(b)})"
          f" → t={t:.2f}, p={p:.4f} {verdict} (맨-휘트니 p={u_p:.4f})")
    return [col, name_a, round(a.mean(), 2), len(a), name_b, round(b.mean(), 2), len(b),
            round(t, 3), round(p, 4), round(u_p, 4), verdict]


rows = []

# ── (A) 자원 수출국 가설 ──────────────────────────────
# 판단 근거: 상품수출의 절반 이상이 연료·광물이면 국가 경제가 원자재 가격에 크게 좌우된다고 보고 '자원국'으로 분류
RES_TH = 50
r = s.dropna(subset=["자원수출비중_평균"]).copy()
r["유형"] = np.where(r["자원수출비중_평균"] >= RES_TH, "자원국", "비자원국")
print(f"[A] 자원국 기준: 상품수출 중 연료+광물 ≥ {RES_TH}%  →  자원국 {(r['유형'] == '자원국').sum()}개,"
      f" 비자원국 {(r['유형'] == '비자원국').sum()}개 (자원 비중 자료 없는 {len(s) - len(r)}개국 제외)")
print("  ※ 2기(2008-15)에는 원자재 고가 시기(~2014)가, 3기에는 하락 이후가 들어 있어 2기→3기가 핵심 비교")
res, non = r[r["유형"] == "자원국"], r[r["유형"] == "비자원국"]
for col in ["수출비중_변화23", "민간소비비중_변화23", "수출비중_변화"]:
    rows.append(["A"] + welch_test(res[col], non[col], "자원국", "비자원국", col))

# 04단계 군집과 교차표: '수출↓·소비↑' 군집에 자원국이 몰려 있는가?
try:
    cl = pd.read_csv(DATA_DIR / "결과_군집.csv")[["iso3", "군집명"]]
    ct = pd.crosstab(cl.merge(r[["iso3", "유형"]], on="iso3")["군집명"],
                     cl.merge(r[["iso3", "유형"]], on="iso3")["유형"], margins=True, margins_name="합계")
    ct["자원국 비율(%)"] = (ct["자원국"] / ct["합계"] * 100).round(1)
    print("\n  [군집별 자원국 비율]")
    print(ct.to_string())
    ct.to_csv(DATA_DIR / "결과_군집별_자원국.csv", encoding="utf-8-sig")
except FileNotFoundError:
    print("  (04_심화분석.py를 먼저 실행하면 군집별 자원국 비율도 출력됩니다)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, col, title in zip(axes, ["수출비중_변화23", "민간소비비중_변화23"],
                          ["수출비중 변화 (2기→3기)", "민간소비비중 변화 (2기→3기)"]):
    sns.boxplot(data=r, x="유형", y=col, order=["자원국", "비자원국"], ax=ax)
    sns.stripplot(data=r, x="유형", y=col, order=["자원국", "비자원국"], color="k", size=3, alpha=0.4, ax=ax)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("변화량 (%p)")
fig.suptitle(f"자원국(연료·광물 수출 ≥ {RES_TH}%) vs 비자원국")
save_fig(fig, "그림9_자원국_비교.png")

# ── (B) 경제 규모(GDP) 가중 ───────────────────────────
# 단순 평균은 투발루와 중국을 같은 1표로 센다 → GDP로 가중하면 '세계 경제' 전체의 비중이 된다
print("\n[B] 단순 평균 vs GDP 가중 평균 (특잇값 제외 국가, 단위: GDP 대비 %)")
p_ = panel[~panel["iso3"].isin(outliers)]
def yearly(d, col):
    g = d.groupby("연도")
    return pd.DataFrame({
        "단순평균": g[col].mean(),
        "중앙값": g[col].median(),
        "GDP가중": g.apply(lambda x: np.average(x[col], weights=x["GDP"])),
        "GDP가중(중국 제외)": d[d["iso3"] != "CHN"].groupby("연도").apply(
            lambda x: np.average(x[col], weights=x["GDP"])),
    })
ys = {col: yearly(p_.dropna(subset=["GDP"]), col) for col in ["수출비중", "민간소비비중"]}
ys["수출비중"]["세계집계(WB)"] = world.get("수출비중")
ys["민간소비비중"]["세계집계(WB)"] = world.get("민간소비비중")

for col, y in ys.items():
    per = pd.DataFrame({name: y.loc[a:b].mean() for name, (a, b) in PERIODS.items()}).T.round(1)
    per.loc["변화(1기→3기)"] = (per.iloc[2] - per.iloc[0]).round(1)
    per.loc["변화(2기→3기)"] = (per.iloc[2] - per.iloc[1]).round(1)
    print(f"\n  <{col}>")
    print(per.to_string())
    per.to_csv(DATA_DIR / f"결과_가중비교_{col}.csv", encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
styles = {"단순평균": "-", "중앙값": ":", "GDP가중": "-", "GDP가중(중국 제외)": "--", "세계집계(WB)": "-."}
for ax, (col, y) in zip(axes, ys.items()):
    for name, ls in styles.items():
        if name in y and y[name].notna().any():
            ax.plot(y.index, y[name], ls, lw=2 if name == "GDP가중" else 1.4, label=name)
    ax.set_title(f"{col}: 나라 수 기준 vs 경제 규모 기준")
    ax.set_xlabel("연도")
    ax.set_ylabel("GDP 대비 비중 (%)")
    ax.grid(alpha=0.3)
axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
save_fig(fig, "그림10_GDP가중_비교.png")

# ── (C) 소득그룹 차이 ─────────────────────────────────
print("\n[C] 고소득국 vs 그 외 국가 (독립표본 t-검정)")
hi = s[s["소득그룹"] == "High income"]
lo = s[s["소득그룹"] != "High income"]
for col in ["수출비중_변화", "민간소비비중_변화", "수출비중_변화23", "민간소비비중_변화23"]:
    rows.append(["C"] + welch_test(hi[col], lo[col], "고소득국", "그 외", col))

order = ["High income", "Upper middle income", "Lower middle income", "Low income"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col, title in zip(axes, ["수출비중_변화", "민간소비비중_변화"],
                          ["수출비중 변화 (1기→3기)", "민간소비비중 변화 (1기→3기)"]):
    sns.boxplot(data=s, x="소득그룹", y=col, order=order, ax=ax)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("변화량 (%p)")
    ax.set_xticks(range(4), ["고소득", "중상위", "중하위", "저소득"])
save_fig(fig, "그림11_소득그룹_비교.png")

pd.DataFrame(rows, columns=["분석", "지표", "집단1", "평균1", "n1", "집단2", "평균2", "n2",
                            "t", "p", "맨휘트니p", "결론"]) \
  .to_csv(DATA_DIR / "결과_추가검정.csv", index=False, encoding="utf-8-sig")

# ── (D) 중국 전환점: 구간별 선형 회귀 ──────────────────
# 방법: 전환 연도 후보마다 [시작~전환 전], [전환~끝] 두 구간에 각각 직선을 맞추고
#       오차제곱합(SSE)이 가장 작은 연도를 전환점으로 본다. 각 구간은 최소 5년
def find_break(years, y, min_len=5):
    best = None
    for bp in years[min_len:-min_len + 1]:
        a, b = years < bp, years >= bp
        fa, fb = np.polyfit(years[a], y[a], 1), np.polyfit(years[b], y[b], 1)
        sse = ((np.polyval(fa, years[a]) - y[a]) ** 2).sum() + ((np.polyval(fb, years[b]) - y[b]) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, bp, fa, fb)
    return best

print("\n[D] 전환점 탐색 (구간별 선형 회귀, 기울기 단위: %p/년)")
targets = [("CHN", "민간소비비중"), ("CHN", "수출비중"), ("KOR", "민간소비비중"), ("KOR", "수출비중")]
breaks = {}
for iso, col in targets:
    d = panel[panel["iso3"] == iso].sort_values("연도")
    years, y = d["연도"].to_numpy(), d[col].to_numpy()
    sse, bp, fa, fb = find_break(years, y)
    whole = np.polyfit(years, y, 1)
    sse_one = ((np.polyval(whole, years) - y) ** 2).sum()
    breaks[(iso, col)] = (years, y, bp, fa, fb)
    print(f"  {FOCUS[iso]} {col}: 전환점 {bp}년 | 이전 기울기 {fa[0]:+.2f}, 이후 기울기 {fb[0]:+.2f}"
          f" | 오차 감소 {(1 - sse / sse_one) * 100:.0f}% (직선 하나 대비)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, col in zip(axes, ["민간소비비중", "수출비중"]):
    for iso, color in [("CHN", "tab:orange"), ("KOR", "tab:blue")]:
        years, y, bp, fa, fb = breaks[(iso, col)]
        ax.plot(years, y, "o", ms=4, color=color, alpha=0.6, label=f"{FOCUS[iso]} 실제값")
        a, b = years < bp, years >= bp
        ax.plot(years[a], np.polyval(fa, years[a]), "-", color=color, lw=2)
        ax.plot(years[b], np.polyval(fb, years[b]), "-", color=color, lw=2,
                label=f"{FOCUS[iso]} 추세 (전환 {bp}년)")
        ax.axvline(bp, color=color, ls=":", lw=1)
    ax.set_title(f"{col}의 추세 전환점")
    ax.set_xlabel("연도")
    ax.set_ylabel("GDP 대비 비중 (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
save_fig(fig, "그림12_전환점_회귀.png")
print("\n완료")

# -*- coding: utf-8 -*-
"""
04_심화분석.py
심화 기법 두 가지로 질문에 답한다.
  (1) 가설 검정: 3기(2016-23)에 수출·순수출비중은 줄고 민간소비비중은 늘었는가?
                 장기(1기→3기)·금융위기 이후(2기→3기) 두 비교, 대응표본 t-검정
  (2) 머신러닝 : 변화 양상이 비슷한 나라끼리 k-평균 군집화 → 지도에 표시
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import folium
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from 공통설정 import DATA_DIR, FIG_DIR, FOCUS, save_fig

summary = pd.read_csv(DATA_DIR / "clean_국가요약.csv")
s = summary[~summary["특잇값"]].copy()      # 02단계에서 표시한 특잇값 국가 제외
print(f"분석 대상: {len(s)}개국 (특잇값 {summary['특잇값'].sum()}개국 제외)\n")

# ── (1) 대응표본 t-검정 ────────────────────────────────
# 같은 나라의 두 기간 값을 짝지어 비교하므로 대응표본 검정을 사용
# 비교는 두 가지: 장기(1기→3기)와 금융위기 이후(2기→3기)
ALPHA = 0.05
COMPARES = [("1기→3기", "1기"), ("2기→3기", "2기")]
tests = [
    ("수출비중", "less",      "3기 수출비중 < 이전 기간"),        # 외수 의존이 줄었는가
    ("민간소비비중", "greater", "3기 민간소비비중 > 이전 기간"),    # 내수가 커졌는가
    ("순수출비중", "less",    "3기 순수출비중 < 이전 기간"),      # 밖에서 버는 몫이 줄었는가
    ("수입비중", "two-sided", "3기 수입비중 ≠ 이전 기간"),        # 참고: 수입 변화
]
results = []
for label, base in COMPARES:
    print(f"\n[대응표본 t-검정: {label}] 유의수준 0.05")
    for col, alt, h1 in tests:
        a, b = s[f"{col}_3기"], s[f"{col}_{base}"]
        t, p = stats.ttest_rel(a, b, alternative=alt)
        w_p = stats.wilcoxon(a, b, alternative=alt).pvalue   # 정규성 가정 없는 검정으로 교차 확인
        diff = (a - b).mean()
        verdict = "귀무가설 기각" if p < ALPHA else "귀무가설 채택"
        print(f"  H1: {h1}\n    평균 변화 {diff:+.2f}%p, t={t:.2f}, p={p:.4f} → {verdict}"
              f" (윌콕슨 p={w_p:.4f})")
        results.append([label, col, h1, round(diff, 2), round(t, 3), round(p, 4), round(w_p, 4), verdict])

# 소득그룹별로 나눠 보면 방향이 다른가?
print("\n[소득그룹별 평균 변화 (%p), 1기→3기]")
by_income = s.groupby("소득그룹")[["수출비중_변화", "민간소비비중_변화", "순수출비중_변화"]].agg(["mean", "count"]).round(2)
print(by_income)
pd.DataFrame(results, columns=["비교", "지표", "대립가설", "평균변화", "t", "p", "윌콕슨p", "결론"]) \
  .to_csv(DATA_DIR / "결과_가설검정.csv", index=False, encoding="utf-8-sig")

# ── (2) k-평균 군집화 ──────────────────────────────────
# 특징: 출발점(1기 수출비중)과 변화 방향(수출·소비 변화량)
FEATS = ["수출비중_1기", "수출비중_변화", "민간소비비중_변화"]
X = StandardScaler().fit_transform(s[FEATS])   # 단위가 달라 표준화 후 거리 계산

# 군집 수 k 정하기: 엘보(관성)와 실루엣 계수를 함께 확인
ks = range(2, 8)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(ks, inertia, "o-", label="관성(엘보)")
ax1.set_xlabel("군집 수 k")
ax1.set_ylabel("관성")
ax2 = ax1.twinx()
ax2.plot(ks, sil, "s--", color="tab:orange", label="실루엣 계수")
ax2.set_ylabel("실루엣 계수")
ax1.set_title("적절한 군집 수 탐색")
fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
save_fig(fig, "그림6_군집수_탐색.png")

K = 4   # 해석이 쉬운 4개(수출·소비 증감 조합)를 기본으로 사용. 그림6을 보고 바꿀 수 있음
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
s["군집"] = km.labels_
print(f"\n[k-평균] k={K}, 실루엣 계수 {silhouette_score(X, km.labels_):.3f}")

# 군집 중심값으로 이름 자동 부여 (예: '고수출·수출↓·소비↑')
# 판단 근거: 변화량이 ±3%p 이내면 해마다의 등락 수준이라 '유지'로 본다
TH = 3.0
def trend(v, label):
    if v > TH:
        return f"{label}↑"
    if v < -TH:
        return f"{label}↓"
    return f"{label}유지"
center = s.groupby("군집")[FEATS].mean()
def name_cluster(r):
    start = "고수출" if r["수출비중_1기"] > s["수출비중_1기"].median() else "저수출"
    return f"{start}·{trend(r['수출비중_변화'], '수출')}·{trend(r['민간소비비중_변화'], '소비')}"
names = center.apply(name_cluster, axis=1)
# 그래도 이름이 겹치면 번호를 붙여 구분
names = names.where(~names.duplicated(keep=False), names + " (" + names.index.astype(str) + ")")
s["군집명"] = s["군집"].map(names)
table = s.groupby("군집명")[FEATS + ["투자비중_변화", "순수출비중_변화"]].mean().round(1)  # 투자·수입은 해석용
table["국가 수"] = s["군집명"].value_counts()
print(table)
print("\n[군집별 소속 국가]")
for nm, d in s.groupby("군집명"):
    print(f"  {nm} ({len(d)}): {', '.join(d['국가명'])}")
print("\n[주요국 소속 군집]")
for iso, nm in FOCUS.items():
    r = s[s["iso3"] == iso]
    if len(r):
        print(f"  {nm}: {r['군집명'].iloc[0]}")
s.to_csv(DATA_DIR / "결과_군집.csv", index=False, encoding="utf-8-sig")

# 군집 산점도
fig, ax = plt.subplots(figsize=(8, 6))
for nm, d in s.groupby("군집명"):
    ax.scatter(d["수출비중_변화"], d["민간소비비중_변화"], label=f"{nm} ({len(d)})", alpha=0.7)
for iso, nm in FOCUS.items():
    r = s[s["iso3"] == iso]
    if len(r):
        ax.annotate(nm, (r["수출비중_변화"].iloc[0], r["민간소비비중_변화"].iloc[0]),
                    fontweight="bold", xytext=(4, 4), textcoords="offset points")
ax.axhline(0, color="k", lw=0.8)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("수출비중 변화 (%p)")
ax.set_ylabel("민간소비비중 변화 (%p)")
ax.set_title("k-평균 군집 결과")
ax.legend(fontsize=8)
save_fig(fig, "그림7_군집_산점도.png")

# ── 지도: 수도 위치에 군집 색으로 표시 ─────────────────
COLORS = ["#2a78b5", "#e8833a", "#3a9d5d", "#9fb0c4", "#8a63b8", "#8c6d4f", "#d36bb0"]
# 배경 지도: OpenStreetMap 기본 타일은 내 PC에서 HTML 파일을 직접 열면(file://) 403으로 차단되므로
#           파일로 열어도 표시되는 Esri 회색 지도를 사용
m = folium.Map(
    location=[20, 10], zoom_start=2,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
)
color_of = {nm: COLORS[i % len(COLORS)] for i, nm in enumerate(sorted(s["군집명"].unique()))}
for _, r in s.dropna(subset=["위도", "경도"]).iterrows():
    folium.CircleMarker(
        location=[r["위도"], r["경도"]], radius=6, color=color_of[r["군집명"]],
        fill=True, fill_opacity=0.8,
        popup=folium.Popup(f"<b>{r['국가명']}</b><br>{r['군집명']}<br>"
                           f"수출비중 변화 {r['수출비중_변화']:+.1f}%p<br>"
                           f"민간소비 변화 {r['민간소비비중_변화']:+.1f}%p", max_width=220),
    ).add_to(m)
legend = "".join(f"<div><span style='color:{c}'>●</span> {n}</div>" for n, c in color_of.items())
m.get_root().html.add_child(folium.Element(
    f"<div style='position:fixed;bottom:30px;left:30px;z-index:999;background:white;"
    f"padding:8px 12px;border:1px solid #ccc;font-size:13px'><b>군집</b>{legend}</div>"))
m.save(FIG_DIR / "그림8_군집_지도.html")
print("  지도 저장: 그림8_군집_지도.html")
print("\n완료")

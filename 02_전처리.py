# -*- coding: utf-8 -*-
"""
02_전처리.py
원본(raw_worldbank.csv)을 분석용 데이터로 정제한다.
  1) 지역 묶음(세계, OECD 등 Aggregates) 제거 → 개별 국가만 남김
  2) 긴 형식 → 넓은 형식(국가·연도 × 지표)으로 변환
  3) 결측값: 국가별 결측 비율 확인 → 기준 미달 국가 제외 → 중간 결측은 선형 보간
  4) 특잇값: 국가 평균 수출비중을 IQR 기준으로 판별해 표시(삭제하지 않고 플래그)
  5) 기간별 평균과 변화량을 계산한 국가 요약표 생성
"""
import pandas as pd
from 공통설정 import DATA_DIR, PERIODS

raw = pd.read_csv(DATA_DIR / "raw_worldbank.csv")
meta = pd.read_csv(DATA_DIR / "raw_국가정보.csv")
print(f"원본: {len(raw):,}행, 국가·지역 {raw['iso3'].nunique()}개")

# 세계 전체 집계값(WLD)은 비교 기준선으로 따로 저장 (World Bank가 GDP 규모로 합산한 값)
world = raw[raw["iso3"] == "WLD"].pivot_table(index="연도", columns="지표", values="값")
world.to_csv(DATA_DIR / "clean_세계집계.csv", encoding="utf-8-sig")

# ── 1) 개별 국가만 남기기 ───────────────────────────────
# World Bank 국가 목록에서 지역이 'Aggregates'인 항목은 '세계', '고소득국' 같은 묶음이다.
countries = meta[meta["지역"].notna() & (meta["지역"].str.strip() != "Aggregates")]
raw = raw[raw["iso3"].isin(countries["iso3"])]
print(f"묶음 제거 후: 국가 {raw['iso3'].nunique()}개")

# ── 2) 넓은 형식으로 변환 ───────────────────────────────
panel = raw.pivot_table(index=["iso3", "연도"], columns="지표", values="값").reset_index()
panel.columns.name = None
# pivot_table은 값이 전부 비어 있는 행을 빼므로, 모든 국가×연도 조합을 다시 만들어 결측을 드러낸다
full = pd.MultiIndex.from_product([panel["iso3"].unique(), range(2000, 2024)],
                                  names=["iso3", "연도"]).to_frame(index=False)
panel = full.merge(panel, on=["iso3", "연도"], how="left")

KEY = ["수출비중", "수입비중", "민간소비비중", "투자비중"]

# ── 3) 결측값 처리 ─────────────────────────────────────
miss = panel.groupby("iso3")[KEY].apply(lambda d: d.isna().mean())
print("\n[결측 비율 요약] (국가별, 0=결측 없음)")
print(miss.describe().round(2))
miss.to_csv(DATA_DIR / "결측현황_국가별.csv", encoding="utf-8-sig")

# 판단 근거: 24년 중 20% 넘게 비어 있으면 추세를 믿기 어렵다 → 핵심 지표 중 하나라도 해당하면 제외
keep = miss[(miss <= 0.2).all(axis=1)].index
dropped = sorted(set(panel["iso3"]) - set(keep))
print(f"\n결측 20% 초과로 제외: {len(dropped)}개국")
panel = panel[panel["iso3"].isin(keep)].copy()

# 판단 근거: 경제 비중 지표는 해마다 급변하지 않으므로 중간 결측은 앞뒤 연도의 선형 보간으로 채움.
#           양 끝 결측은 가장 가까운 연도 값으로 최대 2년까지만 채움
before = panel[KEY].isna().sum().sum()
panel = panel.sort_values(["iso3", "연도"])
for col in KEY + ["1인당GDP", "GDP"]:
    g = panel.groupby("iso3")[col]
    panel[col] = g.transform(lambda s: s.interpolate(limit_area="inside").ffill(limit=2).bfill(limit=2))
after = panel[KEY].isna().sum().sum()
print(f"보간으로 채운 결측: {before - after}칸, 남은 결측: {after}칸")
# 그래도 남은 결측이 있는 국가는 제외
still = panel.groupby("iso3")[KEY].apply(lambda d: d.isna().any().any())
panel = panel[~panel["iso3"].isin(still[still].index)]

panel["무역의존도"] = panel["수출비중"] + panel["수입비중"]   # 개방도
panel["순수출비중"] = panel["수출비중"] - panel["수입비중"]   # 대외 균형 (+면 흑자)
panel = panel.merge(countries[["iso3", "국가명", "지역", "소득그룹", "위도", "경도"]], on="iso3")

# 기간 이름 붙이기
def period_of(y):
    for name, (a, b) in PERIODS.items():
        if a <= y <= b:
            return name
panel["기간"] = panel["연도"].map(period_of)

# ── 4) 국가 요약표 + 특잇값 판별 ────────────────────────
# 변화 비교 두 가지: 장기(1기→3기)와 금융위기 이후(2기→3기)
p1, p2, p3 = list(PERIODS)
SUM_COLS = KEY + ["순수출비중"]
avg = panel.pivot_table(index="iso3", columns="기간", values=SUM_COLS)
summary = pd.DataFrame(index=avg.index)
for col in SUM_COLS:
    summary[f"{col}_1기"] = avg[(col, p1)]
    summary[f"{col}_2기"] = avg[(col, p2)]
    summary[f"{col}_3기"] = avg[(col, p3)]
    summary[f"{col}_변화"] = summary[f"{col}_3기"] - summary[f"{col}_1기"]      # 1기→3기
    summary[f"{col}_변화23"] = summary[f"{col}_3기"] - summary[f"{col}_2기"]    # 2기→3기
summary["수출비중_평균"] = panel.groupby("iso3")["수출비중"].mean()

# 자원수출비중 = 상품수출 중 연료 + 광석·금속 비중 (연도별 결측이 많아 있는 해의 평균 사용)
panel["자원수출비중"] = panel[["연료수출비중", "광물수출비중"]].sum(axis=1, min_count=2)
summary["자원수출비중_평균"] = panel.groupby("iso3")["자원수출비중"].mean()
# 경제 규모 가중치: 3기 평균 GDP (US$)
summary["GDP_3기"] = panel[panel["기간"] == p3].groupby("iso3")["GDP"].mean()

# IQR 규칙: Q3 + 1.5×IQR 보다 크면 특잇값
q1, q3 = summary["수출비중_평균"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
summary["특잇값"] = summary["수출비중_평균"] > upper
# 판단 근거: 싱가포르·룩셈부르크 등은 중계무역·다국적 기업 회계 때문에 수출이 GDP의 100%를 넘는다.
#           실제 값이라 삭제하지 않고, 평균·검정·군집이 이들에 끌려가지 않도록 04단계에서 제외한다.
print(f"\n[특잇값] 수출비중 평균 > {upper:.1f}% 인 국가 {summary['특잇값'].sum()}개:")
print(summary.loc[summary["특잇값"], "수출비중_평균"].sort_values(ascending=False).round(1).to_string())

summary = summary.reset_index().merge(
    countries[["iso3", "국가명", "지역", "소득그룹", "위도", "경도"]], on="iso3")

panel.to_csv(DATA_DIR / "clean_패널.csv", index=False, encoding="utf-8-sig")
summary.to_csv(DATA_DIR / "clean_국가요약.csv", index=False, encoding="utf-8-sig")
print(f"\n완료: 분석 대상 {panel['iso3'].nunique()}개국 × {panel['연도'].nunique()}년"
      f" → clean_패널.csv, clean_국가요약.csv")

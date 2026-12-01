# -*- coding: utf-8 -*-
"""
01_데이터수집.py
World Bank 공개 API에서 국가별 거시경제 지표를 내려받아 원본 csv로 저장한다.
- 출처: World Bank, World Development Indicators (https://data.worldbank.org)
- API : https://api.worldbank.org/v2/
VS Code 실행 버튼으로 바로 실행할 수 있다. (인터넷 연결 필요, 추가 라이브러리 불필요)
"""
import csv
import json
import time
import urllib.request
from datetime import date
from pathlib import Path

# ── 설정 ─────────────────────────────────────────────
BASE = Path(__file__).resolve().parent      # 이 파일이 있는 폴더 기준
DATA_DIR = BASE / "data"
DATA_DIR.mkdir(exist_ok=True)

START_YEAR, END_YEAR = 2000, 2023            # 분석 기간

# 수집할 지표 (코드: 한글 이름)
INDICATORS = {
    "NE.EXP.GNFS.ZS": "수출비중",        # 재화·서비스 수출 (% of GDP)
    "NE.IMP.GNFS.ZS": "수입비중",        # 재화·서비스 수입 (% of GDP)
    "NE.CON.PRVT.ZS": "민간소비비중",    # 가계 최종소비지출 (% of GDP)
    "NE.GDI.TOTL.ZS": "투자비중",        # 총자본형성 (% of GDP)
    "NY.GDP.PCAP.CD": "1인당GDP",        # 1인당 GDP (현재 US$)
    "NY.GDP.MKTP.CD": "GDP",             # GDP 총액 (현재 US$) → 경제 규모 가중치
    "TX.VAL.FUEL.ZS.UN": "연료수출비중",  # 상품수출 중 연료 비중 (%)
    "TX.VAL.MMTL.ZS.UN": "광물수출비중",  # 상품수출 중 광석·금속 비중 (%)
}
API = "https://api.worldbank.org/v2"


def get_json(url, retry=3):
    """URL에서 JSON을 받아온다. 일시적 오류에 대비해 최대 3번 재시도."""
    for i in range(retry):
        try:
            with urllib.request.urlopen(url, timeout=60) as res:
                return json.loads(res.read().decode("utf-8"))
        except Exception as e:
            print(f"  요청 실패({i + 1}/{retry}): {e}")
            time.sleep(2)
    raise RuntimeError(f"데이터를 받지 못했습니다: {url}")


# ── 1) 국가 메타데이터 (지역, 소득 그룹, 수도 좌표) ──────────
print("국가 목록 수집 중...")
meta = get_json(f"{API}/country?format=json&per_page=400")[1]
with open(DATA_DIR / "raw_국가정보.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["iso3", "국가명", "지역", "소득그룹", "수도", "위도", "경도"])
    for c in meta:
        w.writerow([c["id"], c["name"], c["region"]["value"], c["incomeLevel"]["value"],
                    c["capitalCity"], c["latitude"], c["longitude"]])
print(f"  {len(meta)}개 국가·지역 저장")

# ── 2) 지표 값 (모든 국가, 연도별) ─────────────────────────
rows = []
for code, name in INDICATORS.items():
    print(f"{name}({code}) 수집 중...")
    url = (f"{API}/country/all/indicator/{code}"
           f"?format=json&date={START_YEAR}:{END_YEAR}&per_page=20000")
    data = get_json(url)[1] or []
    for r in data:
        rows.append([r["countryiso3code"], r["country"]["value"], code, name,
                     int(r["date"]), r["value"]])       # value가 없으면 None → 빈칸
    print(f"  {len(data)}건")

with open(DATA_DIR / "raw_worldbank.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["iso3", "국가명", "지표코드", "지표", "연도", "값"])
    w.writerows(rows)

# ── 3) 수집 정보 기록 (보고서에 출처·수집일로 사용) ─────────
with open(DATA_DIR / "수집정보.txt", "w", encoding="utf-8") as f:
    f.write(f"수집일: {date.today()}\n")
    f.write("출처: World Bank, World Development Indicators\n")
    f.write(f"API: {API}/country/all/indicator/<지표코드>?date={START_YEAR}:{END_YEAR}\n")
    for code, name in INDICATORS.items():
        f.write(f"  - {code}: {name}\n")

print(f"\n완료: 총 {len(rows)}행 → {DATA_DIR / 'raw_worldbank.csv'}")

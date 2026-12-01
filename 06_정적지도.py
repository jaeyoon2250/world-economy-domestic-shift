# -*- coding: utf-8 -*-
"""
06_정적지도.py
04단계의 k-평균 군집 결과를 나라 모양이 그려진 세계 지도(PNG)로 저장한다.
그림8_군집_지도.html(folium)은 브라우저에서 확대·클릭하는 용도이고,
이 그림은 보고서·발표자료에 넣는 용도다.
- 나라 경계: Natural Earth 1:110m 국가 경계 (공개 데이터, 처음 실행할 때 한 번 내려받아 data/에 저장)
  https://github.com/nvkelso/natural-earth-vector
- 추가 라이브러리 없이 matplotlib으로 다각형을 직접 그린다. (04_심화분석.py를 먼저 실행해야 함)
"""
import json
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
from matplotlib.collections import PatchCollection
from 공통설정 import DATA_DIR, save_fig

GEO_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
           "geojson/ne_110m_admin_0_countries.geojson")
GEO_FILE = DATA_DIR / "ne_110m_countries.geojson"
if not GEO_FILE.exists():
    print("국가 경계 데이터 내려받는 중...")
    urllib.request.urlretrieve(GEO_URL, GEO_FILE)
geo = json.loads(GEO_FILE.read_text(encoding="utf-8"))

cl = pd.read_csv(DATA_DIR / "결과_군집.csv")
names = sorted(cl["군집명"].unique())
# 04_심화분석.py의 folium 지도와 같은 색 순서
COLORS = ["#2a78b5", "#e8833a", "#3a9d5d", "#9fb0c4", "#8a63b8", "#8c6d4f", "#d36bb0"]
color_of = {n: COLORS[i % len(COLORS)] for i, n in enumerate(names)}
group = dict(zip(cl["iso3"], cl["군집명"]))

fig, ax = plt.subplots(figsize=(14, 7))
for feat in geo["features"]:
    p = feat["properties"]
    iso = p.get("ISO_A3_EH") if p.get("ISO_A3_EH") not in (None, "-99") else p.get("ADM0_A3")
    if iso == "ATA":                     # 남극은 그리지 않음
        continue
    g = feat["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    face = color_of.get(group.get(iso), "#E9E9E9")   # 분석에서 빠진 나라는 회색
    patches = [Polygon(ring[0], closed=True) for ring in polys]
    ax.add_collection(PatchCollection(patches, facecolor=face, edgecolor="white", linewidth=0.4))

ax.set_xlim(-170, 190)
ax.set_ylim(-58, 85)
ax.set_aspect("equal")
ax.axis("off")
handles = [Patch(color=color_of[n], label=f"{n} ({(cl['군집명'] == n).sum()}개국)") for n in names]
handles.append(Patch(color="#E9E9E9", label="분석 제외 (결측·특잇값)"))
ax.legend(handles=handles, loc="lower left", fontsize=10, frameon=True)
ax.set_title("k-평균 군집 결과: 2000~07년 대비 2016~23년 수출·소비 비중 변화 유형", fontsize=14)
save_fig(fig, "그림8_군집_지도.png")
print("완료")

# -*- coding: utf-8 -*-
"""02~05 스크립트가 함께 쓰는 경로·그래프 설정"""
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "그림"
FIG_DIR.mkdir(exist_ok=True)

# 비교 대상 주요국 (iso3: 한글 이름)
FOCUS = {"KOR": "한국", "CHN": "중국", "DEU": "독일", "JPN": "일본", "USA": "미국"}

# 기간 구분 (판단 근거는 보고서에 서술)
PERIODS = {
    "1기 세계화 확장(2000-07)": (2000, 2007),
    "2기 금융위기 이후(2008-15)": (2008, 2015),
    "3기 보호무역·팬데믹(2016-23)": (2016, 2023),
}

# 한글 글꼴: 윈도우(맑은 고딕) → 맥 → 리눅스 순서로 있는 것을 사용
_installed = {f.name for f in font_manager.fontManager.ttflist}
for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
    if name in _installed:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False   # 마이너스 기호 깨짐 방지
plt.rcParams["figure.dpi"] = 110


def save_fig(fig, filename):
    """그림을 그림 폴더에 저장하고 경로를 출력"""
    path = FIG_DIR / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  그림 저장: {path.name}")

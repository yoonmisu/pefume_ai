"""[설정 파일] 프로젝트 전체에서 같이 쓰는 숫자와 경로를 한 곳에 모아 둔 파일.

왜 따로 두나?
    "Train은 2017년까지", "히트는 상위 20%" 같은 값이 여러 파일에 흩어져 있으면
    하나를 바꿀 때 다른 곳을 깜빡하기 쉽다. 여기 한 곳만 고치면 전부 같이 바뀐다.
다른 파일에서는 `from src import config` 한 뒤 `config.HIT_RATE`처럼 꺼내 쓴다.
"""
from pathlib import Path

# ── 파일 위치 ──────────────────────────────────────────────
# ROOT = 프로젝트 맨 위 폴더 (이 파일이 src/ 안에 있으니 한 단계 위)
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "parfumo_data_clean.csv"   # 원본 데이터 (절대 수정하지 않음)
PROCESSED_DIR = ROOT / "data" / "processed"                    # 가공한 결과를 저장하는 곳
FIGURES_DIR = ROOT / "reports" / "figures"                     # 그래프 그림 저장 위치
MODELS_DIR = ROOT / "models"                                   # 학습한 모델 저장 위치

# ── 사용 범위: 어느 해에 나온 향수를 쓸지 (양 끝 포함) ──────────
YEAR_MIN = 1990
YEAR_MAX = 2023   # 2024년은 데이터를 모은 시점에 일부만 들어 있어서 뺐다

# ── 시간 기준으로 나누기 (양 끝 포함) ─────────────────────────
# 과거로 공부(Train) → 그다음 시기로 점검(Valid) → 가장 최근으로 최종 시험(Test)
TRAIN_YEARS = (YEAR_MIN, 2017)
VALID_YEARS = (2018, 2020)
TEST_YEARS = (2021, YEAR_MAX)

# ── 정답과 평가 기준 ──────────────────────────────────────
HIT_RATE = 0.2   # 같은 해 안에서 평가 수(Rating_Count) 상위 20%를 "히트"로 본다
K_RATE = 0.1     # Precision@10%: 점수 상위 10%만 골랐을 때 그중 진짜 히트 비율

RANDOM_STATE = 42   # 랜덤 요소를 고정하는 번호. 같은 번호면 몇 번을 돌려도 결과가 똑같다

# ── 자주 쓰는 열(컬럼) 이름 ────────────────────────────────
YEAR_COL = "Release_Year"     # 출시 연도
COUNT_COL = "Rating_Count"    # 평가 수 (정답을 만들 때만 씀. 모델 입력에는 절대 안 넣음)
LABEL_COL = "is_hit"          # 정답 열: 히트면 1, 아니면 0
NOTE_POSITION_COLS = ["Top_Notes", "Middle_Notes", "Base_Notes"]   # 탑·미들·베이스 노트
ACCORD_COL = "Main_Accords"   # 주요 어코드 (향의 큰 분위기: woody, sweet 등)
NOTE_COLS = NOTE_POSITION_COLS + [ACCORD_COL]

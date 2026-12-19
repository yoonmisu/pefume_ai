"""프로젝트 전체에서 쓰는 경로와 고정값."""
from pathlib import Path

# 경로
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "parfumo_data_clean.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"

# 사용 범위 (출시 연도, 양 끝 포함)
YEAR_MIN = 1990
YEAR_MAX = 2023

# 시간 기준 분할 (양 끝 포함)
TRAIN_YEARS = (YEAR_MIN, 2017)
VALID_YEARS = (2018, 2020)
TEST_YEARS = (2021, YEAR_MAX)

# 정답·평가
HIT_RATE = 0.2   # 같은 연도 안에서 Rating_Count 상위 20%를 히트로 본다
K_RATE = 0.1     # Precision@10%

RANDOM_STATE = 42

# 열 이름
YEAR_COL = "Release_Year"
COUNT_COL = "Rating_Count"
LABEL_COL = "is_hit"
NOTE_POSITION_COLS = ["Top_Notes", "Middle_Notes", "Base_Notes"]
ACCORD_COL = "Main_Accords"
NOTE_COLS = NOTE_POSITION_COLS + [ACCORD_COL]

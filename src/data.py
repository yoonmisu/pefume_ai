"""[데이터 준비] 원본 CSV를 읽어서 모델이 공부할 수 있는 상태로 만드는 파일.

순서 (build_dataset 함수가 이 순서대로 한 번에 실행한다)
    1. load_raw      : 원본 CSV 파일 읽기
    2. apply_scope   : 쓸 향수만 남기기 (1990~2023년, 평가 수·어코드·노트가 있는 것)
    3. add_is_hit    : 정답 열(is_hit) 만들기 → 같은 해에서 평가 수 상위 20%면 1
    4. split_by_year : 출시 연도로 Train / Valid / Test 세 덩어리로 나누기
"""
import pandas as pd

from src import config


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    """원본 CSV를 표(DataFrame)로 읽는다. 읽기만 하고 원본 파일은 건드리지 않는다."""
    return pd.read_csv(path)


def apply_scope(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """조건 4개를 차례로 걸러서 쓸 향수만 남긴다. 조건마다 몇 개가 빠졌는지 출력한다.

    steps는 (조건 이름, 조건) 짝을 4개 담은 목록이다.
    조건 부분의 `lambda d: ...`는 "표 d를 받으면 행마다 남길지(True)/뺄지(False)를 돌려주는 작은 함수"다.
    아래 for 문이 이 조건들을 하나씩 꺼내 적용한다.
    """
    steps = [
        # 1) 출시 연도가 1990~2023 사이인가
        (f"출시 연도 {config.YEAR_MIN}~{config.YEAR_MAX}",
         lambda d: d[config.YEAR_COL].between(config.YEAR_MIN, config.YEAR_MAX)),
        # 2) 평가 수가 비어 있지 않은가 (비어 있으면 0으로 채우지 않고 뺀다)
        ("Rating_Count 있음",
         lambda d: d[config.COUNT_COL].notna()),
        # 3) 어코드가 있는가
        # v2: MD 기획안은 어코드 방향이 항상 정해져 있으므로 어코드가 없는 행은 뺀다
        ("Main_Accords 있음",
         lambda d: d[config.ACCORD_COL].notna()),
        # 4) 탑·미들·베이스 중 하나라도 노트가 있는가 (any = 하나라도 True면 True)
        ("탑·미들·베이스 노트 중 하나 이상 있음",
         lambda d: d[config.NOTE_POSITION_COLS].notna().any(axis=1)),
    ]
    out = df
    for name, cond in steps:
        before = len(out)          # 거르기 전 행 수
        out = out[cond(out)]       # 조건이 True인 행만 남긴다
        if verbose:
            print(f"[{name}] {before} → {len(out)} (제거 {before - len(out)})")

    out = out.copy()
    out[config.YEAR_COL] = out[config.YEAR_COL].astype(int)   # 연도를 2019.0 → 2019 같은 정수로
    return out.reset_index(drop=True)                          # 행 번호를 0부터 다시 매김


def add_is_hit(df: pd.DataFrame, hit_rate: float = config.HIT_RATE) -> pd.DataFrame:
    """정답 열 is_hit를 만든다: 같은 출시 연도 안에서 평가 수 상위 20%면 1, 아니면 0.

    왜 "같은 해 안에서"인가?
        오래된 향수와 최근 향수는 평가가 쌓인 기간이 달라서 평가 수를 그대로 비교하면 불공평하다.
        그래서 해마다 따로 줄을 세운다.

    동점 처리 (method="min")
        평가 수가 같은 향수는 같은 등수를 준다. 예: 공동 3등이 두 개면 둘 다 3등.
        그래서 평가 수가 같은데 하나는 히트, 하나는 아닌 일이 생기지 않는다.
        대신 경계에 동점이 많으면 히트 비율이 20%보다 조금 높아질 수 있다.
    """
    out = df.copy()
    grp = out.groupby(config.YEAR_COL)[config.COUNT_COL]          # 연도별로 묶기
    rank = grp.rank(method="min", ascending=False)                # 연도 안에서 평가 수 등수 (많을수록 1등)
    n = grp.transform("size")                                     # 그해 향수가 모두 몇 개인지
    out[config.LABEL_COL] = (rank <= n * hit_rate).astype(int)    # 등수가 상위 20% 안이면 1
    return out


def split_by_year(df: pd.DataFrame):
    """출시 연도로 Train(1990~2017) / Valid(2018~2020) / Test(2021~2023)를 나눈다.

    무작위로 섞지 않고 연도로 나누는 이유:
        실제로는 과거 향수만 보고 앞으로 나올 향수를 판단해야 한다.
        섞어 버리면 미래 정보가 공부 자료에 들어가서 성적이 실제보다 좋게 나온다(누수).
    """
    def pick(years):
        lo, hi = years
        return df[df[config.YEAR_COL].between(lo, hi)].reset_index(drop=True)

    return pick(config.TRAIN_YEARS), pick(config.VALID_YEARS), pick(config.TEST_YEARS)


def build_dataset(verbose: bool = True):
    """위의 1~4단계를 한 번에 실행해서 (train, valid, test) 세 표를 돌려준다. 노트북에서 이것만 부르면 된다."""
    df = load_raw()
    df = apply_scope(df, verbose=verbose)
    df = add_is_hit(df)
    return split_by_year(df)

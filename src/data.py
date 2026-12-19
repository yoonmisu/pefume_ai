"""불러오기 → 사용 범위 자르기 → 정답(is_hit) 만들기 → 연도로 나누기."""
import pandas as pd

from src import config


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    """원본 CSV를 읽는다. 원본 파일은 수정하지 않는다."""
    return pd.read_csv(path)


def apply_scope(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """CLAUDE.md '사용 범위' 조건을 순서대로 적용하고, 단계마다 전후 행 수를 출력한다."""
    steps = [
        (f"출시 연도 {config.YEAR_MIN}~{config.YEAR_MAX}",
         lambda d: d[config.YEAR_COL].between(config.YEAR_MIN, config.YEAR_MAX)),
        ("Rating_Count 있음",
         lambda d: d[config.COUNT_COL].notna()),
        # v2: MD 기획안은 어코드 방향이 항상 정해져 있으므로 어코드가 없는 행은 뺀다
        ("Main_Accords 있음",
         lambda d: d[config.ACCORD_COL].notna()),
        ("탑·미들·베이스 노트 중 하나 이상 있음",
         lambda d: d[config.NOTE_POSITION_COLS].notna().any(axis=1)),
    ]
    out = df
    for name, cond in steps:
        before = len(out)
        out = out[cond(out)]
        if verbose:
            print(f"[{name}] {before} → {len(out)} (제거 {before - len(out)})")

    out = out.copy()
    out[config.YEAR_COL] = out[config.YEAR_COL].astype(int)
    return out.reset_index(drop=True)


def add_is_hit(df: pd.DataFrame, hit_rate: float = config.HIT_RATE) -> pd.DataFrame:
    """같은 Release_Year 안에서 Rating_Count 상위 hit_rate 비율이면 is_hit=1.

    순위는 내림차순 method="min"으로 매긴다. 경계에서 동점인 행은 모두 히트로 들어가므로
    동점이 많은 연도는 히트 비율이 hit_rate보다 높아질 수 있다.
    """
    out = df.copy()
    grp = out.groupby(config.YEAR_COL)[config.COUNT_COL]
    rank = grp.rank(method="min", ascending=False)
    n = grp.transform("size")
    out[config.LABEL_COL] = (rank <= n * hit_rate).astype(int)
    return out


def split_by_year(df: pd.DataFrame):
    """Train / Valid / Test로 나눈다. 연도 범위는 config에 있다."""
    def pick(years):
        lo, hi = years
        return df[df[config.YEAR_COL].between(lo, hi)].reset_index(drop=True)

    return pick(config.TRAIN_YEARS), pick(config.VALID_YEARS), pick(config.TEST_YEARS)


def build_dataset(verbose: bool = True):
    """불러오기부터 분할까지 한 번에 실행한다."""
    df = load_raw()
    df = apply_scope(df, verbose=verbose)
    df = add_is_hit(df)
    return split_by_year(df)

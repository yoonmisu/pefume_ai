"""리포트 ③ 트렌드 위치: 어코드별 출시 비중과 히트 비율의 기간 비교.

- 한 향수에 어코드가 여러 개면 각 어코드에 한 번씩 센다.
- is_hit는 연도 안에서 만든 정답이므로, 서로 다른 연도의 히트 비율을 같은 기준(그해 상위 20%)으로 비교할 수 있다.
- 표본이 작으면(기간 안 출시 수 < min_n) 히트 비율을 내지 않고 "표본 부족"으로 표시한다.
- Parfumo 기준의 흐름이며, 일반 소비자 시장이나 앞으로의 흐름을 말해 주지 않는다.
"""
import numpy as np
import pandas as pd

from src import config
from src.features import split_list

MIN_N = 30
WINDOW = 3


def accord_long(df: pd.DataFrame) -> pd.DataFrame:
    """(향수 × 어코드) 한 줄씩 펼친 표: accord, Release_Year, is_hit."""
    rows = [(a, y, h)
            for acc, y, h in zip(df[config.ACCORD_COL], df[config.YEAR_COL], df[config.LABEL_COL])
            for a in split_list(acc)]
    return pd.DataFrame(rows, columns=["accord", config.YEAR_COL, config.LABEL_COL])


def _period_stats(df: pd.DataFrame, lo: int, hi: int, min_n: int) -> pd.DataFrame:
    part = df[df[config.YEAR_COL].between(lo, hi)]
    long = accord_long(part)
    g = long.groupby("accord")[config.LABEL_COL].agg(n="size", hit_rate="mean")
    g["share"] = g["n"] / len(part)                      # 그 기간 출시 향수 중 이 어코드가 들어간 비율
    g.loc[g["n"] < min_n, "hit_rate"] = np.nan          # 표본 부족이면 히트 비율을 내지 않는다
    return g


def period_compare(df: pd.DataFrame, end_year: int, window: int = WINDOW, min_n: int = MIN_N) -> pd.DataFrame:
    """최근 window년(end_year 포함) vs 그 전 window년, 어코드별 출시 비중과 히트 비율.
    df에는 end_year 이후 데이터가 있어도 쓰지 않는다."""
    recent = _period_stats(df, end_year - window + 1, end_year, min_n)
    before = _period_stats(df, end_year - 2 * window + 1, end_year - window, min_n)
    out = recent.join(before, lsuffix="_최근", rsuffix="_이전", how="outer")
    out[["n_최근", "n_이전"]] = out[["n_최근", "n_이전"]].fillna(0).astype(int)
    out[["share_최근", "share_이전"]] = out[["share_최근", "share_이전"]].fillna(0.0)
    out["비중 변화(%p)"] = (out["share_최근"] - out["share_이전"]) * 100
    out["히트 비율 변화"] = out["hit_rate_최근"] - out["hit_rate_이전"]
    out["표본"] = np.where((out["n_최근"] < min_n) | (out["n_이전"] < min_n), "표본 부족", "")
    return out.sort_values("n_최근", ascending=False)


def brief_trend(brief: dict, df: pd.DataFrame, end_year: int, window: int = WINDOW, min_n: int = MIN_N) -> pd.DataFrame:
    """기획안의 어코드에 해당하는 줄만 (리포트 ③)."""
    table = period_compare(df, end_year, window, min_n)
    accords = [a for a in split_list(brief.get(config.ACCORD_COL)) if a in table.index]
    return table.loc[accords]

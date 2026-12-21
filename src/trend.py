"""[리포트 ③ 트렌드 위치] 어코드마다 "최근에 얼마나 나오고, 얼마나 히트했나"를 계산하는 파일.

어코드별로 두 가지를 본다
    - 출시 비중: 그 기간에 나온 향수 중 이 어코드가 들어간 향수의 비율 (얼마나 많이 나오나)
    - 히트 비율: 이 어코드가 들어간 향수 중 히트(1)의 비율 (나오면 얼마나 주목받나)
그리고 최근 3년과 그 전 3년을 나란히 놓고 비교한다.

- 한 향수에 어코드가 여러 개면 각 어코드에 한 번씩 센다.
- is_hit는 "그해 상위 20%"로 만든 정답이라, 서로 다른 해의 히트 비율을 같은 기준으로 비교할 수 있다.
- 표본이 작으면(그 기간 출시 수 30개 미만) 히트 비율을 내지 않고 "표본 부족"으로 표시한다. 몇 개로 낸 비율은 믿기 어렵기 때문이다.
- Parfumo(향수 애호가 사이트) 안의 흐름이며, 일반 소비자 시장이나 앞으로의 흐름을 말해 주지 않는다.
"""
import numpy as np
import pandas as pd

from src import config
from src.features import split_list

MIN_N = 30    # 이보다 적으면 "표본 부족"
WINDOW = 3    # 몇 년씩 묶어서 볼지


def accord_long(df: pd.DataFrame) -> pd.DataFrame:
    """향수 한 줄을 어코드 개수만큼 여러 줄로 펼친다. 어코드별로 세기 쉽게 만들기 위해서다.

    예: 향수 A (2020년, 히트, 어코드 woody·sweet)
        → (woody, 2020, 1)
          (sweet, 2020, 1)
    """
    rows = [(a, y, h)
            for acc, y, h in zip(df[config.ACCORD_COL], df[config.YEAR_COL], df[config.LABEL_COL])
            for a in split_list(acc)]
    return pd.DataFrame(rows, columns=["accord", config.YEAR_COL, config.LABEL_COL])


def _period_stats(df: pd.DataFrame, lo: int, hi: int, min_n: int) -> pd.DataFrame:
    """lo~hi년 사이 향수만 골라 어코드별 n(개수), hit_rate(히트 비율), share(출시 비중)를 계산한다."""
    part = df[df[config.YEAR_COL].between(lo, hi)]      # 그 기간 향수만
    long = accord_long(part)                            # 어코드별로 펼치기
    # 어코드별로 묶어서 개수(size)와 히트 평균(mean = 히트 비율)을 구한다
    g = long.groupby("accord")[config.LABEL_COL].agg(n="size", hit_rate="mean")
    g["share"] = g["n"] / len(part)                      # 그 기간 출시 향수 중 이 어코드가 들어간 비율
    g.loc[g["n"] < min_n, "hit_rate"] = np.nan          # 표본 부족이면 히트 비율을 내지 않는다
    return g


def period_compare(df: pd.DataFrame, end_year: int, window: int = WINDOW, min_n: int = MIN_N) -> pd.DataFrame:
    """최근 3년(end_year 포함) vs 그 전 3년을 어코드별로 나란히 놓은 표를 만든다.

    예: end_year=2023 → 최근 = 2021~2023, 이전 = 2018~2020
    end_year 이후 데이터는 넘겨받아도 쓰지 않는다(미래를 보지 않음).
    """
    recent = _period_stats(df, end_year - window + 1, end_year, min_n)                   # 최근 3년
    before = _period_stats(df, end_year - 2 * window + 1, end_year - window, min_n)      # 그 전 3년
    # 두 표를 어코드 기준으로 옆으로 붙인다. 같은 열 이름은 뒤에 _최근 / _이전을 붙여 구분한다
    out = recent.join(before, lsuffix="_최근", rsuffix="_이전", how="outer")
    # 한쪽 기간에만 나온 어코드는 다른 쪽이 비어 있으므로 0으로 채운다
    out[["n_최근", "n_이전"]] = out[["n_최근", "n_이전"]].fillna(0).astype(int)
    out[["share_최근", "share_이전"]] = out[["share_최근", "share_이전"]].fillna(0.0)
    out["비중 변화(%p)"] = (out["share_최근"] - out["share_이전"]) * 100      # 출시 비중이 몇 %p 늘거나 줄었나
    # 히트 비율 변화는 표에는 남겨 두지만 리포트에는 보여 주지 않는다 (Test에서 다음 기간을 맞히지 못했기 때문)
    out["히트 비율 변화"] = out["hit_rate_최근"] - out["hit_rate_이전"]
    out["표본"] = np.where((out["n_최근"] < min_n) | (out["n_이전"] < min_n), "표본 부족", "")
    return out.sort_values("n_최근", ascending=False)                       # 최근에 많이 나온 어코드부터


def brief_trend(brief: dict, df: pd.DataFrame, end_year: int, window: int = WINDOW, min_n: int = MIN_N) -> pd.DataFrame:
    """위 표에서 기획안에 들어 있는 어코드 줄만 골라 돌려준다 (리포트 ③)."""
    table = period_compare(df, end_year, window, min_n)
    accords = [a for a in split_list(brief.get(config.ACCORD_COL)) if a in table.index]
    return table.loc[accords]

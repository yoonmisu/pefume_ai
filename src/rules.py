"""사람 규칙(기준선). 규칙 내용은 학생이 정했다.

규칙: 주요 어코드에 smoky, oriental, leathery, resinous, spicy 중 2개 이상이 있으면 히트.
근거: Train 그래프 1에서 이 어코드들의 히트 비율이 전체 평균 0.20보다 높았다(v1 0.26~0.32, v2 범위 0.25~0.32).
"""
import numpy as np
import pandas as pd

from src.features import split_list

HEAVY_ACCORDS = ["smoky", "oriental", "leathery", "resinous", "spicy"]
MIN_COUNT = 2


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """무거운 어코드 개수(0~5). Precision@10% 계산용 점수로 쓴다."""
    heavy = set(HEAVY_ACCORDS)
    return df["Main_Accords"].map(lambda s: len(heavy & set(split_list(s)))).to_numpy()


def rule_predict(df: pd.DataFrame) -> np.ndarray:
    """규칙 예측(0/1)."""
    return (rule_score(df) >= MIN_COUNT).astype(int)

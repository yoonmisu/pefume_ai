"""[사람 규칙] 모델과 비교하기 위한 '사람이 정한 간단한 규칙'(기준선). 규칙 내용은 학생이 정했다.

규칙: 주요 어코드에 smoky, oriental, leathery, resinous, spicy 중 2개 이상이 있으면 히트.
근거: Train 그래프 1에서 이 어코드들의 히트 비율이 전체 평균 0.20보다 높았다(v1 0.26~0.32, v2 범위 0.25~0.32).

왜 필요한가?
    모델이 복잡한 계산을 하는데도 이 간단한 규칙보다 못하면 모델을 쓸 이유가 없다.
    그래서 "모델이 사람 규칙보다 나은가"를 확인하는 비교 대상으로 쓴다.
"""
import numpy as np
import pandas as pd

from src.features import split_list

HEAVY_ACCORDS = ["smoky", "oriental", "leathery", "resinous", "spicy"]   # 무겁고 진한 어코드 5개
MIN_COUNT = 2                                                           # 이 중 2개 이상이면 히트로 본다


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """향수마다 무거운 어코드가 몇 개 들어 있는지(0~5) 센다. Precision@10% 계산용 점수로 쓴다.

    `heavy & set(...)` 은 두 집합의 겹치는 부분(교집합)이다.
    예: 어코드가 woody, spicy, smoky → 무거운 어코드와 겹치는 것 {spicy, smoky} → 2개
    """
    heavy = set(HEAVY_ACCORDS)
    return df["Main_Accords"].map(lambda s: len(heavy & set(split_list(s)))).to_numpy()


def rule_predict(df: pd.DataFrame) -> np.ndarray:
    """규칙의 최종 예측: 무거운 어코드가 2개 이상이면 1(히트), 아니면 0."""
    return (rule_score(df) >= MIN_COUNT).astype(int)

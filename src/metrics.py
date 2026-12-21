"""[평가 지표] 모델 성적을 매기는 함수. 이 프로젝트의 1순위 지표 Precision@10%를 계산한다.

Precision@10% 란?
    점수가 높은 순으로 줄 세운 뒤 위에서 10%만 골랐을 때, 그중 진짜 히트가 몇 %인가.
    예: Valid 2,356개 → 위에서 236개를 고름 → 그중 96개가 진짜 히트 → 96 ÷ 236 = 0.407
    무작위로 고르면 약 0.20(히트 비율)이 나오므로, 0.20보다 얼마나 높은지가 실력이다.
"""
import math

import numpy as np


def precision_at_k(y_true, scores, k_rate: float = 0.1) -> float:
    """점수 상위 10%(k_rate) 안에서 실제 정답(1)의 비율을 돌려준다.

    y_true : 실제 정답 목록 (히트 1 / 아님 0)
    scores : 모델이 매긴 점수 목록 (높을수록 히트 같다는 뜻)
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    # 몇 개를 고를지 정한다: 전체의 10%를 올림 (예: 2,356 × 0.1 = 235.6 → 236개)
    # round(…, 9)를 먼저 하는 이유: 컴퓨터는 10 × 0.3을 3.0000000000000004처럼 계산할 때가 있어서
    # 그대로 올림하면 3이 아니라 4가 된다. 아주 작은 오차를 먼저 지우고 올림한다.
    k = max(1, math.ceil(round(n * k_rate, 9)))
    # 점수 내림차순으로 줄 세운 순서. 점수가 같으면 원래 순서를 지킨다(stable) → 실행할 때마다 결과가 같다
    order = np.argsort(-scores, kind="stable")
    # 위에서 k개의 정답을 꺼내 평균 = 그중 히트 비율
    return float(y_true[order[:k]].mean())

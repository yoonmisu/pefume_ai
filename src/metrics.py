"""평가 지표."""
import math

import numpy as np


def precision_at_k(y_true, scores, k_rate: float = 0.1) -> float:
    """점수 내림차순 상위 ceil(n * k_rate)개 중 실제 정답(1)의 비율.
    점수가 같으면 원래 순서를 유지한다(stable 정렬)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    # 10 * 0.3 = 3.0000000000000004 같은 소수 오차로 올림이 1 커지는 것을 막기 위해 반올림 후 올림
    k = max(1, math.ceil(round(n * k_rate, 9)))
    order = np.argsort(-scores, kind="stable")
    return float(y_true[order[:k]].mean())

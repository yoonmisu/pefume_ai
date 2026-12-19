"""리포트 ② 비슷한 선례: 노트·어코드 토큰 집합의 Jaccard 유사도.

- 토큰은 위치 접두어를 붙인다(`top:bergamot`, `accord:woody`). 같은 노트라도 위치가 다르면 다른 토큰이다.
- 검색 대상(pool)은 항상 기획안보다 앞선 연도의 향수여야 한다. 범위를 고르는 것은 호출하는 쪽 책임이다.
- 유사도는 노트 이름이 겹치는 정도일 뿐, 실제 냄새가 비슷하다는 뜻이 아니다.
"""
import numpy as np
import pandas as pd
from scipy import sparse

from src.features import split_list

TOKEN_COLS = {"Top_Notes": "top", "Middle_Notes": "middle", "Base_Notes": "base", "Main_Accords": "accord"}


def row_tokens(row) -> set:
    """한 행(또는 기획안 dict)의 노트·어코드를 접두어 붙은 토큰 집합으로 만든다."""
    out = set()
    for col, prefix in TOKEN_COLS.items():
        out.update(f"{prefix}:{t}" for t in split_list(row.get(col)))
    return out


def jaccard(a: set, b: set) -> float:
    """두 토큰 집합의 Jaccard 유사도 = 교집합 / 합집합."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _token_matrix(token_sets, vocab):
    """토큰 집합 목록 → (행 수 × vocab) 0/1 희소 행렬. vocab에 없는 토큰은 버린다."""
    rows, cols = [], []
    for i, toks in enumerate(token_sets):
        for t in toks:
            j = vocab.get(t)
            if j is not None:
                rows.append(i)
                cols.append(j)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(token_sets), len(vocab)))


def similarity_matrix(query_df: pd.DataFrame, pool_df: pd.DataFrame) -> np.ndarray:
    """query 각 행과 pool 각 행의 Jaccard 유사도 (query 행 수 × pool 행 수).
    합집합 크기는 query의 전체 토큰 수를 쓰므로, pool에 없는 토큰도 유사도를 낮추는 쪽으로 반영된다."""
    q_sets = [row_tokens(r) for r in query_df.to_dict("records")]
    p_sets = [row_tokens(r) for r in pool_df.to_dict("records")]
    vocab = {t: i for i, t in enumerate(sorted(set().union(*p_sets)))}
    Q, P = _token_matrix(q_sets, vocab), _token_matrix(p_sets, vocab)
    inter = (Q @ P.T).toarray()
    q_len = np.array([len(s) for s in q_sets], dtype=np.float32)[:, None]
    p_len = np.asarray(P.sum(axis=1)).ravel()[None, :]
    union = q_len + p_len - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _top_k(sim_row: np.ndarray, k: int) -> np.ndarray:
    """유사도 내림차순 상위 k개의 위치. 동점은 pool의 원래 순서를 유지한다."""
    return np.argsort(-sim_row, kind="stable")[:k]


def precedent_score(query_df: pd.DataFrame, pool_df: pd.DataFrame, label_col: str = "is_hit", k: int = 10) -> np.ndarray:
    """선례 점수 = pool에서 가장 비슷한 k개의 히트 비율. 모델 비교표의 기준선으로 쓴다."""
    sim = similarity_matrix(query_df, pool_df)
    labels = pool_df[label_col].to_numpy()
    return np.array([labels[_top_k(s, k)].mean() for s in sim])


def find_precedents(brief: dict, pool_df: pd.DataFrame, n: int = 5,
                    show_cols=("Name", "Brand", "Release_Year", "Rating_Count", "is_hit")) -> pd.DataFrame:
    """기획안 하나와 가장 비슷한 과거 향수 n개 (리포트 ②)."""
    sim = similarity_matrix(pd.DataFrame([brief]), pool_df)[0]
    idx = _top_k(sim, n)
    out = pool_df.iloc[idx][list(show_cols)].copy()
    out.insert(0, "유사도", sim[idx].round(3))
    return out.reset_index(drop=True)

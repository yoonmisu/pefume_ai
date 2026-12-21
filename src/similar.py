"""[리포트 ② 비슷한 선례] 기획안과 노트·어코드가 가장 많이 겹치는 과거 향수를 찾는 파일.

어떻게 "비슷함"을 재나? → Jaccard 유사도
    두 향수의 노트·어코드를 각각 묶음(집합)으로 만든 뒤
        유사도 = 둘 다 가진 것의 수 ÷ 둘 중 하나라도 가진 것의 수
    예: A = {bergamot, rose, musk}, B = {rose, musk, vanilla}
        둘 다 가진 것 {rose, musk} = 2개, 하나라도 가진 것 = 4개 → 2 ÷ 4 = 0.5
    0이면 하나도 안 겹치고, 1이면 완전히 같다.

- 노트 앞에 위치를 붙인다(`top:bergamot`, `accord:woody`). 같은 노트라도 탑에 있을 때와 베이스에 있을 때는 다르게 본다.
- 검색 대상(pool)은 항상 기획안보다 앞선 연도의 향수여야 한다(미래 향수를 보면 누수). 범위는 이 함수를 부르는 쪽에서 골라 넘긴다.
- 유사도는 노트 "이름"이 겹치는 정도일 뿐, 실제 냄새가 비슷하다는 뜻이 아니다.
"""
import numpy as np
import pandas as pd
from scipy import sparse

from src.features import split_list

# 열 이름 → 앞에 붙일 위치 이름
TOKEN_COLS = {"Top_Notes": "top", "Middle_Notes": "middle", "Base_Notes": "base", "Main_Accords": "accord"}


def row_tokens(row) -> set:
    """향수 한 개(또는 기획안)의 노트·어코드를 위치가 붙은 묶음(집합)으로 만든다.

    예: 탑 "Bergamot", 어코드 "Woody, Sweet" → {"top:bergamot", "accord:woody", "accord:sweet"}
    """
    out = set()
    for col, prefix in TOKEN_COLS.items():
        out.update(f"{prefix}:{t}" for t in split_list(row.get(col)))
    return out


def jaccard(a: set, b: set) -> float:
    """두 묶음의 Jaccard 유사도 = 겹치는 개수(교집합) ÷ 합친 개수(합집합). 위 설명의 계산을 그대로 한 것."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


# ─────────────────────────────────────────────────────────────────────
# 아래 두 함수(_token_matrix, similarity_matrix)는 위의 jaccard()와 "같은 계산"을
# 수천 × 수만 쌍에 대해 한 번에 빠르게 하는 방법이다.
# jaccard()를 for 문으로 2,356 × 10,614번 부르면 아주 오래 걸리기 때문이다.
# 결과 숫자는 jaccard()로 하나씩 계산한 것과 같다.
# ─────────────────────────────────────────────────────────────────────

def _token_matrix(token_sets, vocab):
    """향수별 노트 묶음을 "있음 1 / 없음 0" 표(행렬)로 바꾼다.

    표의 한 줄 = 향수 하나, 한 칸 = 노트 하나(vocab에 번호가 매겨져 있음).
    대부분 칸이 0이라서 0이 아닌 칸만 기억하는 '희소 행렬(sparse)'로 만들어 메모리를 아낀다.
    vocab(검색 대상에 나온 노트 목록)에 없는 노트는 버린다.
    """
    rows, cols = [], []          # 1이 들어갈 칸의 (줄 번호, 칸 번호)를 모은다
    for i, toks in enumerate(token_sets):
        for t in toks:
            j = vocab.get(t)
            if j is not None:
                rows.append(i)
                cols.append(j)
    data = np.ones(len(rows), dtype=np.float32)   # 그 칸들에 넣을 값은 모두 1
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(token_sets), len(vocab)))


def similarity_matrix(query_df: pd.DataFrame, pool_df: pd.DataFrame) -> np.ndarray:
    """query(기획안 또는 평가할 향수들) 각각과 pool(과거 향수들) 각각의 Jaccard 유사도 표를 만든다.

    결과 표의 [i, j] = query i번째와 pool j번째의 유사도.
    계산 방법 (0/1 표를 곱하면 겹치는 개수가 나온다)
        겹치는 개수(교집합) = Q @ P.T   ← 둘 다 1인 칸의 개수
        합친 개수(합집합)   = Q의 노트 수 + P의 노트 수 - 겹치는 개수
        유사도              = 교집합 ÷ 합집합
    합집합에 쓰는 query 노트 수는 pool에 없는 노트까지 다 센 개수라서,
    과거에 없던 노트가 많을수록 유사도가 낮아진다(jaccard()와 같은 결과).
    """
    q_sets = [row_tokens(r) for r in query_df.to_dict("records")]
    p_sets = [row_tokens(r) for r in pool_df.to_dict("records")]
    vocab = {t: i for i, t in enumerate(sorted(set().union(*p_sets)))}   # pool에 나온 노트마다 번호 붙이기
    Q, P = _token_matrix(q_sets, vocab), _token_matrix(p_sets, vocab)
    inter = (Q @ P.T).toarray()                                             # 겹치는 개수
    q_len = np.array([len(s) for s in q_sets], dtype=np.float32)[:, None]   # query 향수별 노트 수
    p_len = np.asarray(P.sum(axis=1)).ravel()[None, :]                      # pool 향수별 노트 수
    union = q_len + p_len - inter                                           # 합친 개수
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)   # 0으로 나누는 경우는 0


def _top_k(sim_row: np.ndarray, k: int) -> np.ndarray:
    """유사도가 높은 순으로 위에서 k개의 위치(번호)를 고른다. 유사도가 같으면 pool의 원래 순서를 지킨다."""
    return np.argsort(-sim_row, kind="stable")[:k]


def precedent_score(query_df: pd.DataFrame, pool_df: pd.DataFrame, label_col: str = "is_hit", k: int = 10) -> np.ndarray:
    """선례 점수 = 가장 비슷한 과거 향수 10개 중 히트였던 비율.

    예: 비슷한 10개 중 3개가 히트였으면 0.3.
    "비슷한 선례만 보고 판단하면 얼마나 맞힐까"를 확인하려고 모델 비교표에 기준선으로 넣었다.
    """
    sim = similarity_matrix(query_df, pool_df)
    labels = pool_df[label_col].to_numpy()
    return np.array([labels[_top_k(s, k)].mean() for s in sim])


def find_precedents(brief: dict, pool_df: pd.DataFrame, n: int = 5,
                    show_cols=("Name", "Brand", "Release_Year", "Rating_Count", "is_hit")) -> pd.DataFrame:
    """기획안 하나와 가장 비슷한 과거 향수 n개(기본 5개)를 표로 돌려준다. 리포트 ②에 그대로 쓰인다.

    표에는 유사도, 이름, 브랜드, 출시 연도, 평가 수, 히트 여부가 들어간다.
    """
    sim = similarity_matrix(pd.DataFrame([brief]), pool_df)[0]   # 기획안 1개 vs 과거 향수 전체
    idx = _top_k(sim, n)
    out = pool_df.iloc[idx][list(show_cols)].copy()
    out.insert(0, "유사도", sim[idx].round(3))
    return out.reset_index(drop=True)

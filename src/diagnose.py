"""[진단 리포트] 기획안 하나를 넣으면 ①②③을 모두 계산해서 하나의 결과(dict)로 돌려주는 파일. 이 프로젝트의 최종 결과물.

전체 흐름 (diagnose 함수)
    기획안(노트·어코드·농도)
      → check_brief   : 빈칸이 있는지 검사
      → ① _hit_score  : 모델 점수 + 과거 향수 중 상위 몇 %인지 + 같은 점수 구간의 실제 히트 비율
      → ② find_precedents (similar.py) : 노트가 가장 많이 겹치는 과거 향수 5개
      → ③ brief_trend (trend.py)       : 기획안 어코드별 최근 3년 히트 비율과 출시 비중
      → 결과 dict (각 항목에 "이 근거가 말해 주지 않는 것"을 붙임)
졸전 웹 화면은 이 결과를 화면에 옮기기만 하면 된다.

리포트 항목
  ① 히트 점수: 기준 세트(ref) 점수 분포 안의 위치 + 같은 점수 구간(10분위)의 실제 히트 비율
  ② 비슷한 선례: pool에서 노트·어코드가 가장 겹치는 향수 n개와 그 기록
  ③ 트렌드 위치: 기획안 어코드별 최근 3년 히트 비율 수준(평균 대비) + 출시 비중과 그 변화
     히트 비율의 오르내림은 보여 주지 않는다(Test에서 다음 기간을 예측하지 못했다. 05 노트북 4절)
점수는 확률이 아니라 "순위를 매기기 위한 점수"다.

누수 방지: 선례·트렌드는 기획안보다 앞선 연도 향수만 쓰고,
점수 구간 기준(ref)은 모델이 공부하지 않은 세트(Valid)로 만든다.
"""
import numpy as np
import pandas as pd

from src import config
from src.features import add_row_features, feature_input_cols, split_list
from src.similar import find_precedents
from src.trend import brief_trend

BRIEF_COLS = config.NOTE_POSITION_COLS + [config.ACCORD_COL, "Concentration"]   # 기획안에 들어가는 5칸
N_BINS = 10   # 점수 구간을 10개로 나눈다 (10분위)

# 각 항목에 붙이는 "이 근거가 말해 주지 않는 것" 문구
NOT_TOLD = {
    "hit_score": "판매량이 아니라 Parfumo 커뮤니티 평가 수 기준입니다. 브랜드·가격·마케팅·병 디자인은 반영하지 않으며, 점수가 높은 이유(원인)를 말해 주지 않습니다.",
    "precedents": "노트·어코드 이름이 겹치는 정도일 뿐 실제 냄새가 비슷하다는 뜻이 아닙니다. 선례의 성적에는 브랜드·가격 등 다른 이유가 섞여 있습니다.",
    "trend": "향수 애호가 중심인 Parfumo 안의 흐름입니다. 최근 3년 히트 비율 수준은 다음 3년에도 어느 정도 이어졌지만(어코드 순위 상관 0.68), 오르는 중인지 내리는 중인지는 다음 기간을 예측하지 못했습니다. 일반 소비자 시장의 흐름은 말해 주지 않습니다.",
}


def check_brief(brief: dict) -> dict:
    """기획안이 제대로 들어왔는지 검사한다. 데이터 사용 범위와 같은 조건을 쓴다.

    - 어코드가 비어 있으면 에러
    - 탑·미들·베이스가 전부 비어 있으면 에러
    - 농도가 비어 있으면 NaN(빈 값)으로 맞춰 둔다 → 전처리에서 '미기재'로 채워진다
    """
    b = {c: brief.get(c) for c in BRIEF_COLS}
    conc = b["Concentration"]
    if not isinstance(conc, str) or not conc.strip():
        b["Concentration"] = np.nan   # None·빈 문자열도 NaN으로 맞춰야 전처리에서 '미기재'로 채워진다
    if not split_list(b[config.ACCORD_COL]):
        raise ValueError("Main_Accords(주요 어코드)가 비어 있습니다.")
    if not any(split_list(b[c]) for c in config.NOTE_POSITION_COLS):
        raise ValueError("탑·미들·베이스 노트 중 하나 이상이 필요합니다.")
    return b


def build_score_reference(ref_scores, ref_labels, n_bins: int = N_BINS) -> dict:
    """점수를 해석하기 위한 "기준표"를 만든다. 보통 Valid 세트의 점수와 정답을 넣는다.

    하는 일
        1) Valid 점수를 낮은 순으로 줄 세워 10칸(10분위)으로 똑같이 나누는 경계선을 정한다
        2) 칸마다 실제 히트 비율을 계산한다
           예: 가장 높은 칸 → 40.2%가 히트, 가장 낮은 칸 → 9.8%가 히트
    이 표가 있어야 새 기획안의 점수를 "상위 몇 %, 같은 칸의 히트 비율 몇 %"로 바꿔 말할 수 있다.
    """
    ref_scores = np.asarray(ref_scores, dtype=float)
    ref_labels = np.asarray(ref_labels)
    # 0%, 10%, 20%, …, 100% 위치의 점수 = 10칸의 경계선 11개
    edges = np.unique(np.quantile(ref_scores, np.linspace(0, 1, n_bins + 1)))
    # 각 점수가 몇 번째 칸(0~9)에 들어가는지. clip은 맨 끝 점수가 칸 밖으로 나가지 않게 0~9로 묶는다
    bins = np.clip(np.searchsorted(edges, ref_scores, side="right") - 1, 0, len(edges) - 2)
    # 칸별로 개수(n)와 히트 비율(hit_rate)
    table = pd.DataFrame({"bin": bins, "hit": ref_labels}).groupby("bin")["hit"].agg(n="size", hit_rate="mean")
    return {"scores": np.sort(ref_scores), "edges": edges, "bin_table": table, "base_rate": ref_labels.mean()}


def _hit_score(brief: dict, model, score_ref: dict) -> dict:
    """① 히트 점수: 기획안의 모델 점수를 계산하고, 기준표에서 위치를 찾는다."""
    # 기획안 1개를 모델 입력 형태(표 한 줄)로 바꾼다
    X = add_row_features(pd.DataFrame([brief]))[feature_input_cols(use_brand=False)]
    # predict_proba(...)[:, 1] = 모델이 매긴 "히트 쪽" 점수 (0~1). 확률이라고 부르지 않고 점수로만 쓴다
    score = float(model.predict_proba(X)[:, 1][0])
    ref = score_ref["scores"]
    # 기준 세트에서 이 점수보다 높은 향수의 비율 = "상위 몇 %"
    top_pct = 100 * (1 - np.searchsorted(ref, score, side="right") / len(ref))   # 기준 세트에서 이 점수보다 높은 비율
    # 이 점수가 기준표의 몇 번째 칸에 들어가는지 찾고, 그 칸의 실제 히트 비율을 가져온다
    edges = score_ref["edges"]
    b = int(np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 2))
    row = score_ref["bin_table"].loc[b]
    return {
        "score": round(score, 4),                         # 모델 점수
        "top_percent": round(top_pct, 1),                 # 상위 몇 %
        "bin_hit_rate": round(float(row["hit_rate"]), 3), # 같은 점수 구간의 실제 히트 비율
        "bin_n": int(row["n"]),                           # 그 구간에 있던 과거 향수 수
        "base_rate": round(float(score_ref["base_rate"]), 3),   # 전체 평균 히트 비율 (약 0.2)
        "not_told": NOT_TOLD["hit_score"],
    }


def diagnose(brief: dict, model, score_ref: dict, pool_df: pd.DataFrame, end_year: int, n_precedents: int = 5) -> dict:
    """기획안 하나의 진단 리포트를 만든다. (이 프로젝트의 최종 함수)

    brief     : 기획안. Top_Notes, Middle_Notes, Base_Notes, Main_Accords, Concentration (쉼표로 구분한 글자)
    model     : 학습된 주 모델 (전처리 + 랜덤 포레스트가 묶인 Pipeline)
    score_ref : build_score_reference() 결과 (모델 학습에 쓰지 않은 세트로 만든 것)
    pool_df   : 선례 검색·트렌드 계산에 쓸 과거 향수들 (end_year 이전, is_hit 포함)
    end_year  : 트렌드의 '최근 3년' 마지막 해
    """
    b = check_brief(brief)                                    # 0) 입력 검사
    pool = pool_df[pool_df[config.YEAR_COL] <= end_year]      # 혹시 미래 향수가 섞여 있어도 잘라 낸다
    trend = brief_trend(b, pool, end_year=end_year)           # ③ 트렌드 표
    # ③ 트렌드 표를 어코드별 dict 목록으로 바꾼다 (화면에 옮기기 쉽게)
    trend_rows = [
        {"accord": a,
         "share_recent": round(float(r["share_최근"]), 3),        # 최근 3년 출시 비중
         "share_change_pp": round(float(r["비중 변화(%p)"]), 2),  # 그 전 3년보다 몇 %p 변했나
         "hit_rate_recent": None if pd.isna(r["hit_rate_최근"]) else round(float(r["hit_rate_최근"]), 3),   # 표본 부족이면 None
         "n_recent": int(r["n_최근"]),
         "low_sample": r["표본"] == "표본 부족"}
        for a, r in trend.iterrows()
    ]
    return {
        "brief": b,
        "hit_score": _hit_score(b, model, score_ref),                                   # ①
        "precedents": {"items": find_precedents(b, pool, n=n_precedents).to_dict("records"),   # ②
                       "not_told": NOT_TOLD["precedents"]},
        "trend": {"period": f"{end_year - 2}~{end_year}", "share_change_base": f"{end_year - 5}~{end_year - 3}",   # ③
                  "base_rate": config.HIT_RATE, "accords": trend_rows, "not_told": NOT_TOLD["trend"]},
    }


def to_text(report: dict) -> str:
    """diagnose()의 결과(dict)를 사람이 읽기 좋은 글로 바꾼다. 노트북에서 결과를 눈으로 확인할 때 쓴다."""
    h, p, t = report["hit_score"], report["precedents"], report["trend"]
    # 상위 50% 안이면 "상위 몇 %", 아니면 "하위 몇 %"로 표시
    pos = (f"상위 {h['top_percent']}%" if h["top_percent"] <= 50
           else f"하위 {round(100 - h['top_percent'], 1)}%")
    lines = ["[① 히트 점수]",
             f"  기준 세트 안에서 {pos} 위치 (점수 {h['score']})",
             f"  같은 점수 구간의 과거 향수 {h['bin_n']}개 중 실제 히트 비율 {h['bin_hit_rate']:.1%} (전체 평균 {h['base_rate']:.1%})",
             f"  ※ {h['not_told']}",
             "[② 비슷한 선례]"]
    for it in p["items"]:
        lines.append(f"  유사도 {it['유사도']:.2f} | {it['Name']} ({it['Brand']}, {it['Release_Year']}) "
                     f"평가 {int(it['Rating_Count'])}개, {'히트' if it['is_hit'] else '히트 아님'}")
    lines += [f"  ※ {p['not_told']}",
              f"[③ 트렌드 위치] {t['period']} 히트 비율 (평균 {t['base_rate']:.0%}) / 출시 비중 변화는 {t['share_change_base']} 대비"]
    for a in t["accords"]:
        if a["low_sample"] or a["hit_rate_recent"] is None:
            lines.append(f"  {a['accord']}: 표본 부족 (최근 {a['n_recent']}개)")
            continue
        # 평균(20%)보다 3%p 이상 높으면 "높음", 3%p 이상 낮으면 "낮음", 그 사이면 "평균 수준"
        gap = a["hit_rate_recent"] - t["base_rate"]
        level = "평균보다 높음" if gap >= 0.03 else ("평균보다 낮음" if gap <= -0.03 else "평균 수준")
        lines.append(f"  {a['accord']}: 히트 비율 {a['hit_rate_recent']:.1%} ({level}, {a['n_recent']}개) | "
                     f"출시 비중 {a['share_recent']:.1%} ({a['share_change_pp']:+.1f}%p)")
    lines.append(f"  ※ {t['not_told']}")
    return "\n".join(lines)

"""기획안 하나 → 진단 리포트(dict). 졸전 서비스는 이 함수의 결과를 화면에 옮기기만 한다.

리포트 항목
  ① 히트 점수: 기준 세트(ref) 점수 분포 안의 위치 + 같은 점수 구간(10분위)의 실제 히트 비율
  ② 비슷한 선례: pool에서 노트·어코드가 가장 겹치는 향수 n개와 그 기록
  ③ 트렌드 위치: 기획안 어코드별 최근 3년 히트 비율 수준(평균 대비) + 출시 비중과 그 변화
     히트 비율의 오르내림은 보여 주지 않는다(Test에서 다음 기간을 예측하지 못했다. 05 노트북 4절)
각 항목에 "이 근거가 말해 주지 않는 것"을 붙인다. 점수는 확률이 아니다.

누수 방지: pool·trend 데이터는 기획안보다 앞선 연도만, ref(점수 구간 기준)는 모델 학습에 쓰지 않은 세트를 넘긴다.
"""
import numpy as np
import pandas as pd

from src import config
from src.features import add_row_features, feature_input_cols, split_list
from src.similar import find_precedents
from src.trend import brief_trend

BRIEF_COLS = config.NOTE_POSITION_COLS + [config.ACCORD_COL, "Concentration"]
N_BINS = 10

NOT_TOLD = {
    "hit_score": "판매량이 아니라 Parfumo 커뮤니티 평가 수 기준입니다. 브랜드·가격·마케팅·병 디자인은 반영하지 않으며, 점수가 높은 이유(원인)를 말해 주지 않습니다.",
    "precedents": "노트·어코드 이름이 겹치는 정도일 뿐 실제 냄새가 비슷하다는 뜻이 아닙니다. 선례의 성적에는 브랜드·가격 등 다른 이유가 섞여 있습니다.",
    "trend": "향수 애호가 중심인 Parfumo 안의 흐름입니다. 최근 3년 히트 비율 수준은 다음 3년에도 어느 정도 이어졌지만(어코드 순위 상관 0.68), 오르는 중인지 내리는 중인지는 다음 기간을 예측하지 못했습니다. 일반 소비자 시장의 흐름은 말해 주지 않습니다.",
}


def check_brief(brief: dict) -> dict:
    """사용 범위와 같은 조건: 어코드 필수, 탑·미들·베이스 중 하나 이상. 빈 농도는 그대로 두면 전처리에서 '미기재'가 된다."""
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
    """기준 세트 점수로 10분위 경계와 구간별 실제 히트 비율을 만든다."""
    ref_scores = np.asarray(ref_scores, dtype=float)
    ref_labels = np.asarray(ref_labels)
    edges = np.unique(np.quantile(ref_scores, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, ref_scores, side="right") - 1, 0, len(edges) - 2)
    table = pd.DataFrame({"bin": bins, "hit": ref_labels}).groupby("bin")["hit"].agg(n="size", hit_rate="mean")
    return {"scores": np.sort(ref_scores), "edges": edges, "bin_table": table, "base_rate": ref_labels.mean()}


def _hit_score(brief: dict, model, score_ref: dict) -> dict:
    X = add_row_features(pd.DataFrame([brief]))[feature_input_cols(use_brand=False)]
    score = float(model.predict_proba(X)[:, 1][0])
    ref = score_ref["scores"]
    top_pct = 100 * (1 - np.searchsorted(ref, score, side="right") / len(ref))   # 기준 세트에서 이 점수보다 높은 비율
    edges = score_ref["edges"]
    b = int(np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 2))
    row = score_ref["bin_table"].loc[b]
    return {
        "score": round(score, 4),
        "top_percent": round(top_pct, 1),
        "bin_hit_rate": round(float(row["hit_rate"]), 3),
        "bin_n": int(row["n"]),
        "base_rate": round(float(score_ref["base_rate"]), 3),
        "not_told": NOT_TOLD["hit_score"],
    }


def diagnose(brief: dict, model, score_ref: dict, pool_df: pd.DataFrame, end_year: int, n_precedents: int = 5) -> dict:
    """기획안 하나의 진단 리포트.

    brief: Top_Notes, Middle_Notes, Base_Notes, Main_Accords, Concentration (쉼표 구분 문자열)
    model: 학습된 주 모델 Pipeline
    score_ref: build_score_reference() 결과 (모델 학습에 쓰지 않은 세트로 만든 것)
    pool_df: 선례 검색·트렌드 집계 대상 (end_year 이전 향수만, is_hit 포함)
    end_year: 트렌드의 '최근 3년' 마지막 해
    """
    b = check_brief(brief)
    pool = pool_df[pool_df[config.YEAR_COL] <= end_year]
    trend = brief_trend(b, pool, end_year=end_year)
    trend_rows = [
        {"accord": a,
         "share_recent": round(float(r["share_최근"]), 3),
         "share_change_pp": round(float(r["비중 변화(%p)"]), 2),
         "hit_rate_recent": None if pd.isna(r["hit_rate_최근"]) else round(float(r["hit_rate_최근"]), 3),
         "n_recent": int(r["n_최근"]),
         "low_sample": r["표본"] == "표본 부족"}
        for a, r in trend.iterrows()
    ]
    return {
        "brief": b,
        "hit_score": _hit_score(b, model, score_ref),
        "precedents": {"items": find_precedents(b, pool, n=n_precedents).to_dict("records"),
                       "not_told": NOT_TOLD["precedents"]},
        "trend": {"period": f"{end_year - 2}~{end_year}", "share_change_base": f"{end_year - 5}~{end_year - 3}",
                  "base_rate": config.HIT_RATE, "accords": trend_rows, "not_told": NOT_TOLD["trend"]},
    }


def to_text(report: dict) -> str:
    """리포트 dict를 사람이 읽는 글로 (노트북 확인용)."""
    h, p, t = report["hit_score"], report["precedents"], report["trend"]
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
        gap = a["hit_rate_recent"] - t["base_rate"]
        level = "평균보다 높음" if gap >= 0.03 else ("평균보다 낮음" if gap <= -0.03 else "평균 수준")
        lines.append(f"  {a['accord']}: 히트 비율 {a['hit_rate_recent']:.1%} ({level}, {a['n_recent']}개) | "
                     f"출시 비중 {a['share_recent']:.1%} ({a['share_change_pp']:+.1f}%p)")
    lines.append(f"  ※ {t['not_told']}")
    return "\n".join(lines)

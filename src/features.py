"""[특성 만들기] 향수 정보를 모델이 읽을 수 있는 숫자 표로 바꾸는 파일.

모델은 "Bergamot, Rose" 같은 글자를 바로 읽지 못하고 숫자만 다룬다.
그래서 향수 한 개를 아래처럼 숫자 184개짜리 줄로 바꾼다.
    - 노트·어코드: "이 노트가 있으면 1, 없으면 0"인 열들
        (탑 50개 + 미들 50개 + 베이스 50개 + 어코드 21개)
    - 농도(Concentration): "Eau de Parfum이면 1" 같은 열들 (10개)
    - 노트 개수: 탑·미들·베이스 노트가 각각 몇 개인지 (3개)
브랜드는 주 모델에 넣지 않는다. (비교 실험용으로만 use_brand=True 옵션이 있다)
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NOTE_POSITION_COLS = ["Top_Notes", "Middle_Notes", "Base_Notes"]
ACCORD_COL = "Main_Accords"
TEXT_COLS = NOTE_POSITION_COLS + [ACCORD_COL]   # 쉼표로 된 글자 목록이 들어 있는 열 4개
CONC_COL = "Concentration"
BRAND_COL = "Brand"
# v2: 조향사 정보 유무(has_perfumer)는 뺐다. 향이 아니라 "데이터가 채워진 정도"를 대신 보는 특성이라
# 정보가 항상 채워져 있는 기획안에는 의미가 없다.
DERIVED_COLS = ["n_top", "n_middle", "n_base"]   # 직접 계산해서 만드는 열: 위치별 노트 개수

# 특성으로 절대 쓰지 않는 열 (누수 또는 식별용)
# 평점·평가 수는 출시 후에야 알 수 있는 정보라 넣으면 "답을 보고 푸는" 셈이 된다(누수).
FORBIDDEN_COLS = ["Rating_Value", "Rating_Count", "Release_Year", "Name", "URL", "Number", "Perfumers", "is_hit"]


def split_list(text):
    """"Bergamot, Pink pepper" 같은 글자를 ["bergamot", "pink pepper"] 목록으로 자른다.

    쉼표로 자르고, 앞뒤 공백을 지우고, 소문자로 바꾼다. 비어 있으면 빈 목록 [].
    프로젝트 여러 곳(규칙, 선례, 트렌드)에서 같이 쓴다.
    lambda가 아니라 이름 있는 함수로 둔 이유: 모델을 파일로 저장(joblib)할 때 lambda는 저장이 안 된다.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    return [t.strip().lower() for t in text.split(",") if t.strip()]


def _count(text):
    """노트가 몇 개인지 센다. 예: "Bergamot, Rose" → 2"""
    return len(split_list(text))


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """향수 한 줄만 보고 계산할 수 있는 열(노트 개수)을 붙인다.

    다른 향수의 정보(평균 등)를 전혀 쓰지 않으므로 Train/Valid/Test를 나누기 전에 계산해도 누수가 아니다.
    """
    out = df.copy()
    out["n_top"] = out["Top_Notes"].map(_count)        # 탑 노트 개수
    out["n_middle"] = out["Middle_Notes"].map(_count)  # 미들 노트 개수
    out["n_base"] = out["Base_Notes"].map(_count)      # 베이스 노트 개수
    # CountVectorizer는 빈 값을 받을 수 없으므로 빈 문자열로 바꾼다
    for c in TEXT_COLS:
        out[c] = out[c].fillna("")
    return out


def _vec(max_features):
    """노트 목록을 "있음 1 / 없음 0" 열로 바꾸는 도구(CountVectorizer)를 만든다.

    - binary=True        : 몇 번 나왔는지가 아니라 있는지 없는지만 본다
    - tokenizer=split_list: 쉼표 기준으로 노트를 자른다
    - max_features       : Train에서 가장 자주 나온 노트 상위 몇 개만 열로 만든다 (50개)
    """
    return CountVectorizer(binary=True, tokenizer=split_list, token_pattern=None,
                           lowercase=False, max_features=max_features)


def build_preprocessor(use_brand: bool = False, max_features: int = 50, top_brands: int = 50):
    """열마다 다른 변환을 한꺼번에 해 주는 전처리기(ColumnTransformer)를 만든다.

    ColumnTransformer = "이 열은 이렇게, 저 열은 저렇게 바꿔라"를 한 묶음으로 정리한 것.
    중요: 이 전처리기는 Train으로만 fit(기준 정하기)한다.
        예를 들어 "자주 나온 노트 50개"를 Train에서만 고르고, Valid·Test에는 그 50개 기준을 그대로 적용한다.
        Valid·Test로 기준을 정하면 미래 정보가 새어 들어가기 때문이다(누수 방지).

    열별 처리
    - 노트(탑·미들·베이스)와 어코드: 위치별로 따로 '있음/없음' 열 (Train에서 자주 나온 상위 max_features개)
    - Concentration(농도): 비어 있으면 '미기재'로 채운 뒤, 값마다 0/1 열을 만든다(원-핫).
      Train에서 30번 미만 나온 드문 값과 처음 보는 값은 '드문 값' 열 하나로 묶는다.
    - 파생 열(노트 개수): 이미 숫자라 그대로 통과(passthrough)
    - use_brand=True일 때만 Brand: Train 상위 top_brands개만 열로 만들고 나머지는 '기타'
    """
    # (이름, 변환 도구, 적용할 열) 짝의 목록
    transformers = [
        ("top", _vec(max_features), "Top_Notes"),
        ("middle", _vec(max_features), "Middle_Notes"),
        ("base", _vec(max_features), "Base_Notes"),
        ("accord", _vec(max_features), ACCORD_COL),
        # Pipeline = 여러 단계를 순서대로 잇는 것: ① 빈칸 채우기 → ② 0/1 열 만들기
        ("conc", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="미기재")),
            # Train에서 30번 미만 나온 드문 농도(133종 중 대부분)는 하나의 '드문 값' 열로 묶는다
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)),
        ]), [CONC_COL]),
        ("derived", "passthrough", DERIVED_COLS),
    ]
    if use_brand:
        transformers.append(("brand", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="기타")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     max_categories=top_brands + 1)),
        ]), [BRAND_COL]))
    # remainder="drop": 위에 적지 않은 열(평점, 이름 등)은 전부 버린다 → 금지 열이 모델에 못 들어간다
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def feature_input_cols(use_brand: bool = False):
    """전처리기에 넣는 입력 열 목록. 여기에 없는 열은 모델에 들어가지 않는다."""
    cols = TEXT_COLS + [CONC_COL] + DERIVED_COLS
    return cols + [BRAND_COL] if use_brand else cols

# CLAUDE.md — 향수 기획안 우선순위 모델 (Scent Brief)

## 프로젝트 한 줄 요약
향수 브랜드 MD가 출시 전 기획안 중 상위 10%를 고를 때, 향 구성(노트·어코드)과 농도만으로 "같은 출시 연도 안에서 평가 수 상위 20%(히트)"가 될 기획안의 순위를 매긴다.
- 모델의 역할은 순위 매기기까지다. 모델 점수는 확률이 아니라 순위용 값이며, 결과를 인과("이 노트를 넣으면 뜬다")로 설명하지 않는다.

## 이번 과제 범위
- 포함: 데이터 확인, 전처리, 정답 만들기, 시간 분할, 기준선과 모델 비교, 평가, 해석
- **제외(만들지 말 것):** 비슷한 향수 검색, 조합 경고, 웹 화면, API, 이미지 처리. 이것들은 과제 이후 졸전 확장 범위다.

## 데이터
- 원본: `data/raw/parfumo_data_clean.csv` (TidyTuesday 2024-12-10, Parfumo 향수 데이터)
- 원본 파일은 절대 수정하지 않는다. 가공 결과는 `data/processed/`에 저장한다.
- 노트·어코드·조향사 열은 쉼표(`, `)로 구분된 문자열이다. 예: `Cherry, Mandarin orange, Pink pepper`

## 사용 범위 (변경 금지, 바꿔야 하면 먼저 물어볼 것)
- 출시 연도 1990~2023 (2024년은 수집 시점상 일부만 들어 있어 제외)
- Rating_Count가 있는 행만 사용 (빈 값을 0으로 채우지 않는다)
- Top_Notes, Middle_Notes, Base_Notes, Main_Accords 중 하나 이상 있는 행만 사용
- 각 조건을 적용할 때마다 전후 행 수를 출력한다.

## 정답(label)
- `is_hit` = 같은 Release_Year 안에서 Rating_Count 순위 상위 20%이면 1, 아니면 0
- 정답을 만든 뒤 연도별 히트 비율을 출력한다. 동점 때문에 20%에서 크게 벗어나는 연도가 있으면 보고한다.

## 데이터 분할 (시간 기준)
- Train: 1990~2017 / Valid: 2018~2020 / Test: 2021~2023
- **Test는 내가 명시적으로 요청하기 전까지 어떤 평가·그래프·튜닝에도 사용하지 않는다.**

## 모델 두 종류 (헷갈리지 말 것)
| 이름 | 특성 | 용도 |
|---|---|---|
| 주 모델 (`scent`) | 노트, 어코드, 농도, 파생 열. **브랜드 제외** | 결정용. 보고서의 메인 결과 |
| 비교 모델 (`scent_brand`) | 주 모델 특성 + 브랜드 | 브랜드 영향력 측정 실험 전용 |
- 3차시 모델 비교는 주 모델 특성으로만 한다. 비교 모델은 내가 요청할 때 만든다.

## 누수 방지 규칙 (가장 중요)
- `Rating_Value`, `Rating_Count`는 특성(X)에 절대 넣지 않는다. `Rating_Count`는 정답을 만들 때만 쓴다.
- `Name`, `URL`, `Number`, `Release_Year`는 특성에 넣지 않는다. (`Release_Year`는 정답과 분할에만 쓴다.)
- 노트 목록, 상위 브랜드 목록, 결측 대체값 등 모든 기준값은 Train에서만 만든다.
- 전처리는 scikit-learn `Pipeline` + `ColumnTransformer`로 묶어서 Train에서만 `fit`, Valid·Test에는 `transform`만 한다.
- Precision@10%가 0.9 이상처럼 비정상적으로 높게 나오면 진행을 멈추고 누수 가능성을 먼저 보고한다.

## 특성 처리 방침
- 노트·어코드: `CountVectorizer(binary=True)`에 쉼표로 자르는 tokenizer를 넣어 "있음/없음" 열로 만든다. 탑·미들·베이스·어코드를 각각 따로 처리하고, 열 수는 `max_features`로 제한한다(각 50개 정도에서 시작).
  - tokenizer는 lambda가 아니라 `src/features.py`에 정의한 이름 있는 함수로 만든다(joblib 저장을 위해).
  - 빈 값은 빈 문자열로 바꾼 뒤 넣는다.
- 파생 열: 탑·미들·베이스 노트 개수, 조향사 정보 유무
- Concentration: 결측은 `"미기재"` 범주로 처리
- Brand (비교 모델에서만): Train에서 자주 나온 상위 브랜드만 원-핫, 나머지와 처음 보는 브랜드는 `"기타"`

## 평가
- 1순위 지표: Precision@10% = 모델 점수 상위 10% 안에서 실제 `is_hit = 1`의 비율 (`src/metrics.py`의 `precision_at_k`)
- 목표: Precision@10% ≥ 0.4, 그리고 사람 규칙보다 높을 것 (무작위 기준 약 0.2)
- 함께 출력: 정밀도, 재현율, F1, AUC
- 비교 대상: DummyClassifier, 사람 규칙(`src/rules.py`, 규칙 내용은 내가 정해 준다), LogisticRegression, DecisionTree, RandomForest, HistGradientBoosting
- `random_state = 42` 고정
- 결과를 설명할 때 "확률"이 아니라 "점수" 또는 "순위"라고 표현한다.

## 파일 구조
- `src/config.py`: 경로, 연도 범위, 히트 비율, K 비율, random_state
- `src/data.py`: 불러오기 → 범위 자르기 → 정답 만들기 → 연도 분할
- `src/features.py`: tokenizer, 전처리 ColumnTransformer 생성 함수 (주 모델용 / 비교 모델용)
- `src/rules.py`: 사람 규칙
- `src/metrics.py`: precision_at_k
- `notebooks/01_data_check.ipynb`, `02_preprocess_eda.ipynb`, `03_model_compare.ipynb`: 실행·확인·그래프
- 그래프는 `reports/figures/`에 png로 저장

## 작업 방식
- 한 번에 한 단계만 진행한다. 다음 단계로 넘어가기 전에 결과를 보여 주고 멈춘다.
- 요청하지 않은 기능, 모델, 그래프, 파일을 추가하지 않는다.
- 숫자를 보고할 때는 그 숫자를 만든 코드 위치를 함께 알려 준다.
- 재사용할 함수는 `src/`에, 실행·확인·그래프는 `notebooks/`에 둔다.
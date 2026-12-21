# 향수 기획안 진단 리포트 (Scent Brief v2)

향수 MD가 **브리프를 쓰기 전이나 후보를 좁힐 때** 보는 사전 참고 자료입니다.

향 기획안 하나(탑·미들·베이스 노트, 어코드, 농도)를 넣으면 세 가지를 근거와 함께 보여 줍니다.

1. **히트 점수:** 과거 향수들 사이에서 이 기획안의 점수가 어디쯤인지
2. **비슷한 선례:** 노트·어코드가 많이 겹치는 과거 향수
3. **트렌드 위치:** 기획안의 어코드가 최근 3년 동안 얼마나 히트했는지

- **"히트"의 뜻:** 판매량이 아닙니다. Parfumo 커뮤니티의 평가 수를 기준으로, 같은 출시 연도 안에서 상위 20%에 든 향수를 히트로 봅니다.
- **이 도구가 하지 않는 일:** 출시 여부를 결정하지 않습니다.
- **더 자세한 내용:** [reports/report.md](reports/report.md)에 결과와 한계를 정리했습니다.

## 주요 결과

| 구분 | 내용 |
|---|---|
| 최종 모델 | 랜덤 포레스트 (노트·어코드·농도·노트 개수만 사용, 브랜드·조향사 제외) |
| 1순위 지표 | Precision@10% (점수 상위 10% 안의 실제 히트 비율) |
| Valid (2018~2020) | 0.407 (상위 236개 중 96개) |
| Test (2021~2023, 한 번만 평가) | 0.380 (상위 208개 중 79개), AUC 0.646 |
| 비교 기준 | 무작위 0.20, 사람 규칙 0.236, 선례 점수 0.279 (Test) |

## 폴더 구조

```
CLAUDE.md                 프로젝트 규칙 (Claude Code가 매번 읽음)
ai_log.md                 AI에게 한 요청과 결과 기록
requirements.txt          필요한 라이브러리
scoreboard.csv            Valid 모델 순위표
src/                      재사용하는 함수
  config.py               경로, 연도 범위, 히트 비율, random_state
  data.py                 불러오기 → 범위 자르기 → 정답 만들기 → 연도 분할
  features.py             노트·어코드 펼치기, 농도 처리 (Pipeline + ColumnTransformer)
  rules.py                사람 규칙 기준선
  metrics.py              precision_at_k
  similar.py              비슷한 선례 검색 (Jaccard 유사도)
  trend.py                어코드별 출시 수·히트 비율
  diagnose.py             기획안 하나 → 진단 리포트(dict)
  plot_style.py           그래프 공통 색·글꼴 (연한 분홍 테마)
notebooks/                실행·확인·그래프 (번호 순서대로 실행)
reports/report.md         최종 보고서
reports/figures/          그래프
models/scent_rf_final.joblib   서비스용 최종 모델 (1990~2023 전체 학습)
data/                     git에 올리지 않음 (아래 1단계에서 직접 받기)
```

## 실행 방법

### 0. 환경

만든 환경의 버전입니다(`requirements.txt`에 고정). 버전이 다르면 숫자가 조금 달라질 수 있습니다.
- Python 3.11.9
- scikit-learn 1.9.0
- pandas 3.0.5
- numpy 2.4.6
- scipy 1.17.1
- matplotlib 3.11.2

```bash
pip install -r requirements.txt
```

### 1. 데이터 받기

원본은 TidyTuesday 2024-12-10의 Parfumo 향수 데이터(`parfumo_data_clean.csv`, 12,795,322바이트)입니다.

**지금은 공개 다운로드가 안 됩니다.** Parfumo의 요청으로 TidyTuesday 저장소에서 파일이 삭제되었고, 원래 출처인 Kaggle 데이터셋도 내려갔습니다([안내](https://github.com/rfordatascience/tidytuesday/tree/main/data/2024/2024-12-10)). 같은 이유로 이 저장소에도 데이터를 올리지 않습니다.

이미 받아 둔 파일을 아래 위치에 두고 실행합니다. 원본 파일은 수정하지 않습니다.

```
data/raw/parfumo_data_clean.csv
```

### 2. 노트북을 순서대로 실행

앞 노트북이 만든 파일을 뒤 노트북이 읽으므로 **번호 순서대로** 실행합니다.

| 노트북 | 하는 일 | 나오는 것 |
|---|---|---|
| `01_data_check` | 원본 확인, 사용 범위 행 수 | 59,325 → 15,042행 |
| `02_preprocess_eda` | 범위 → 정답 → Train/Valid/Test 분할, 탐색 그래프 | `data/processed/*.csv`, `reports/figures/*.png` |
| `03_model_compare` | 기준선과 모델 비교 (Valid), 최종 모델 결정, 과적합 실험, 임계값·혼동행렬, 특성 중요도 | `scoreboard.csv`, `reports/figures/model*.png` |
| `04_precedent_trend` | 선례·트렌드 확인, 진단 리포트 예시 | |
| `05_final_test` | Test 최종 평가 (한 번만) | |
| `06_final_model` | 1990~2023 전체로 다시 학습해 저장 | `models/scent_rf_final.joblib` |

Jupyter에서 열어 위에서부터 실행해도 되고, 터미널에서 한 번에 실행해도 됩니다.

```bash
cd notebooks && for f in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$f"; done
```

### 3. 숫자 확인

실행이 끝나면 아래 숫자가 보고서와 같아야 합니다.

| 확인할 숫자 | 값 | 어디서 |
|---|---|---|
| 사용 범위 적용 후 행 수 | 15,042 (Train 10,614 / Valid 2,356 / Test 2,072) | 01·02 노트북 |
| Valid Precision@10% 1위 | 랜덤 포레스트 0.4068 (96개) | `scoreboard.csv` |
| Test Precision@10% (최종 모델) | 0.380 (79개) | 05 노트북 1절 |

## 기획안 하나 진단하기

```python
import joblib, pandas as pd
from src import config
from src.diagnose import diagnose, to_text

bundle = joblib.load("models/scent_rf_final.joblib")
pool = pd.concat([pd.read_csv(config.PROCESSED_DIR / f"{s}.csv") for s in ("train", "valid", "test")],
                 ignore_index=True)   # 선례 검색·트렌드 집계 대상 (02 노트북이 만든 파일)

brief = {
    "Top_Notes": "Bergamot, Pink pepper, Mandarin orange",
    "Middle_Notes": "Rose, Jasmine, Iris",
    "Base_Notes": "Vanilla, Amber, Musk, Sandalwood",
    "Main_Accords": "Floral, Sweet, Powdery, Woody",
    "Concentration": "Eau de Parfum",
}
report = diagnose(brief, bundle["model"], bundle["score_ref"], pool_df=pool,
                  end_year=bundle["meta"]["pool_end_year"])
print(to_text(report))
```

- **필수 입력:** 어코드, 그리고 탑·미들·베이스 노트 중 하나 이상입니다. 농도는 비워도 됩니다.
- **점수의 뜻:** 확률이 아닙니다. 과거 향수들 사이에서의 순위로 읽습니다.

## 데이터와 한계

- **데이터에 없는 것:** 판매량, 가격, 병·패키지 외형, 마케팅 정보가 없습니다. 이것들에 대해서는 말하지 않습니다.
- **Parfumo는 어떤 곳인가:** 향수 애호가와 니치 향수 중심의 커뮤니티입니다. 일반 소비자 시장과 다를 수 있습니다.
- **Test 평가 이력:** Test는 v1에서 한 번, v2에서 한 번 열었습니다. 자세한 이력은 [reports/report.md](reports/report.md) 6절에 있습니다.

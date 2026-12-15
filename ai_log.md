요청: 전 연도 동점 갈림 확인 / 내 예상: 일부 연도에서 갈린 경우가 있을 것 / 결과: 31개 연도 18,568행에서 0건 / 확인: src/data.py 41~44행에서 rank(method="min") 사용을 직접 읽고, 동점이 같은 순위를 받아 항상 같은 is_hit가 되는 구조임을 이해함
요청: 요청 5 특성 만들기(src/features.py, src/metrics.py, 02 노트북 5절) / 내 예상: (직접 기입) / 결과: 특성 189개, Train·Valid 열 수 같음, 금지 열 없음, precision_at_k 예시 1.0·0.667 / 확인: 농도 133종 중 Train 30회 미만 값을 하나로 묶음, precision_at_k의 소수 오차(10×0.3=3.0000000000000004로 k가 4가 되는 문제)를 반올림으로 수정

요청: 사람 규칙과 예상 순위 정하기(모델 실행 전) / 내 선택: 사람 규칙 = smoky·oriental·leathery·resinous·spicy 중 2개 이상이면 히트(그래프 1에서 히트 비율이 높은 어코드). 예상 순위(Precision@10%) = 부스팅 > 랜덤포레스트 > 로지스틱 > 사람 규칙 > 결정 트리 > 아무것도 안 함 / 비고: Claude가 제시한 규칙 3개, 순위 3개 중에서 내가 골랐음

요청: 요청 7 기준선과 모델 비교(src/rules.py, notebooks/03_model_compare.ipynb, scoreboard.csv) / 내 예상: 바로 위 줄 / 결과: Precision@10% 부스팅 0.456(355개 중 162개), 로지스틱 0.437, 랜덤포레스트 0.420, 결정 트리 0.270, 사람 규칙 0.228, 아무것도 안 함 0.158 / 확인: 0.9 이상 아님(누수 신호 없음). 1위 값은 data/processed/valid_scores_best.csv로 엑셀 검증 예정

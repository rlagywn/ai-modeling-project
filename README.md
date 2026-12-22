# 강남구 신규 일반음식점 3년 내 폐업 예측

강남구에 새로 인허가된 일반음식점 중 3년 안에 폐업할 가게를 미리 골라, 지원센터가 컨설팅할 상위 K=100곳을 정합니다. 1순위 지표는 Precision@100입니다.

## 실행 방법 (macOS, Python 3.14로 확인)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/make_dataset.py   # 1차시: 원본 → train/valid/test.csv
.venv/bin/python src/preprocess.py     # 2차시: 전처리기 저장 (models/)
.venv/bin/python src/eda.py            # 탐색 그래프 01, 02
.venv/bin/python src/models.py         # 3차시: scoreboard.csv, 그래프 03
.venv/bin/python src/analysis.py       # 4차시: 과적합·K곡선·혼동행렬·중요도 (그래프 04~07)
# 5차시 (선생님·학생이 '최종 판정'을 선언한 뒤 한 번만):
.venv/bin/python src/final_test.py --final
```
모든 무작위 값은 `random_state=42`입니다. 그래프의 한글 글꼴은 macOS의 AppleGothic입니다.

## 폴더
- `docs/` 주제 카드, 데이터 카드, 보고서 초안
- `src/` 코드, `reports/` 그래프·표, `scoreboard.csv` 순위표, `ai_log.md` AI 사용 기록, `claude.md` 규칙

## 산출물
- 보고서: `docs/report.pdf` (원본 `docs/report.html`), 6절 표는 `docs/report_section6.md`
- Test 점수: `scoreboard_test.csv`, 예측 결과 `reports/test_predictions.csv`
- 주의: 시설총규모 0㎡ 가게(Train 36곳, Valid 56곳)는 거의 다 폐업해 점수를 부풀렸다. 지금은 `preprocess.py`에서 0㎡를 빈칸으로 바꿔 처리한다. 수정 후 Valid 랜덤포레스트 P@100은 0.91 → 0.82. `docs/report.pdf`와 `scoreboard_test.csv`는 수정 전 값이다.

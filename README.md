# 특성 공학 파이프라인 설계 및 성능 비교 (Titanic)

빅데이터분석 과제. EDA → 결측치 처리 → 인코딩 → 스케일링 → 변수 선택 → 모델 학습·평가를
scikit-learn `Pipeline` 으로 구현하고 전략별 성능을 비교한다.

## 실행

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python main.py          # EDA 그림(figures/), 실험 결과 표(results/) 생성 — 약 1분
.venv/bin/python build_report.py 보고서_2243083_박재현.pdf  # report.md → PDF (Chrome 필요)
```

시드(42)를 고정했으므로 다시 실행해도 `results/*.csv` 가 같은 값으로 생성된다.

## 구성

| 경로 | 내용 |
|---|---|
| `data/train.csv` | Titanic 학습 데이터 (891행 × 12열, Kaggle `train.csv` 와 같은 내용의 공개 사본) |
| `main.py` | 전체 실행 (아래 모듈을 순서대로 호출) |
| `config.py` | 시드, 경로, 그림 저장 함수 |
| `eda.py` | EDA 표와 그림 |
| `preprocess.py` | 데이터 로드, 파생 변수, 전처리 Pipeline(`make_pipe`) |
| `experiments.py` | 단독 비교 실험, 변수 선택 전/후 비교, Base/Exp-1~3 |
| `analysis.py` | GridSearchCV, Feature Importance, SHAP |
| `automl.py` | AutoML(FLAML) 비교 |
| `build_report.py` | 보고서 변환(report.md → PDF). 본문 수치가 결과에 실제로 있는지 검사 |
| `report.md` | 보고서 원본 |
| `figures/` | EDA·실험·Feature Importance·SHAP 그림 |
| `results/` | 실험 결과 CSV (`*_acc.csv` 는 모델별 CV Accuracy 요약표) |

그림의 한글 폰트는 macOS 의 AppleGothic 을 사용한다(다른 OS 에서는 `config.py` 의 `font.family` 를 바꿔야 한다).

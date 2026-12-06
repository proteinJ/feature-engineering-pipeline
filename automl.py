"""AutoML(FLAML)로 찾은 모델을 직접 구성한 모델과 같은 조건에서 비교한다."""
import time

import pandas as pd
from flaml import AutoML

from config import RESULT_DIR, SEED
from experiments import EXPERIMENTS, MODELS, cv_scores, test_scores
from preprocess import make_pipe

MAX_ITER = 100  # 시간 제한 대신 탐색 횟수를 고정해 실행 환경에 덜 좌우되게 한다


def run_automl(X_train, y_train, X_test, y_test):
    """전처리는 Exp-1 로 고정하고, 모델 종류와 하이퍼파라미터를 FLAML 이 고르게 한다."""
    preprocessor = make_pipe(MODELS["RandomForest"], **EXPERIMENTS["Exp-1"])[:-1]
    features = preprocessor.fit_transform(X_train, y_train)

    automl = AutoML()
    start = time.perf_counter()
    automl.fit(features, y_train.to_numpy(), task="classification", metric="accuracy",
               estimator_list=["lgbm", "xgboost", "rf", "lrl2"],
               eval_method="cv", n_splits=5, max_iter=MAX_ITER, seed=SEED,
               n_jobs=1, verbose=0)
    search_seconds = time.perf_counter() - start

    # 다른 실험과 같은 fold 로 다시 평가해야 비교가 되므로, 찾은 모델을 같은 Pipeline 에 넣는다
    pipe = make_pipe(automl.model.estimator, **EXPERIMENTS["Exp-1"])
    best_params = {key: round(float(value), 4) if isinstance(value, float) else value
                   for key, value in automl.best_config.items()}
    row = {
        "model": f"AutoML ({automl.best_estimator})",
        "best_params": str(best_params),
        **cv_scores(pipe, X_train, y_train),
        **test_scores(pipe, X_train, y_train, X_test, y_test),
    }
    table = pd.DataFrame([row]).round(4)
    table.to_csv(f"{RESULT_DIR}/automl.csv", index=False)
    print(table.to_string(index=False))
    print(f"AutoML 탐색 시간: {search_seconds:.1f}초 ({MAX_ITER}회)")
    return table

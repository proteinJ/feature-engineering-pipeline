"""하이퍼파라미터 탐색(GridSearchCV)과 최종 모델 해석(Feature Importance, SHAP)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV

from config import RESULT_DIR, SEED, save_fig
from experiments import CV, EXPERIMENTS, MODELS, test_metrics
from preprocess import TOP_N, feature_names, make_pipe

GRIDS = {
    "RandomForest": {
        "model__n_estimators": [100, 300],
        "model__max_depth": [4, 6, 8, None],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "XGBoost": {
        "model__n_estimators": [100, 300],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.1],
        "model__subsample": [0.8, 1.0],
    },
}


def tune_models(X_train, y_train, X_test, y_test):
    """전처리는 Exp-1 로 고정하고 모델 하이퍼파라미터만 탐색한다. CV 최고 모델을 돌려준다."""
    rows, searches = [], {}
    for name, grid in GRIDS.items():
        pipe = make_pipe(MODELS[name], **EXPERIMENTS["Exp-1"])
        search = GridSearchCV(pipe, grid, cv=CV, scoring="accuracy",
                              return_train_score=True, n_jobs=-1)
        search.fit(X_train, y_train)
        searches[name] = search

        train_accuracy = search.cv_results_["mean_train_score"][search.best_index_]
        best_params = {key.replace("model__", ""): value
                       for key, value in search.best_params_.items()}
        rows.append({
            "model": name,
            "best_params": str(best_params),
            "cv_accuracy": search.best_score_,
            "train_accuracy": train_accuracy,
            "gap": train_accuracy - search.best_score_,
            **test_metrics(y_test, search.predict(X_test), search.predict_proba(X_test)[:, 1]),
        })

    table = pd.DataFrame(rows).round(4)
    table.to_csv(f"{RESULT_DIR}/gridsearch.csv", index=False)
    print(table.to_string(index=False))

    best_name = table.sort_values("cv_accuracy", ascending=False).iloc[0]["model"]
    print("최종 모델:", best_name)
    return best_name, searches[best_name].best_estimator_


def plot_importance(rf_importance, final_pipe, final_name, X_test, y_test):
    """RF 중요도(왼쪽)와 최종 모델의 Permutation Importance(오른쪽)를 나란히 그린다."""
    perm = permutation_importance(final_pipe, X_test, y_test, n_repeats=30,
                                  random_state=SEED, scoring="accuracy")
    perm_table = pd.DataFrame({
        "feature": X_test.columns,
        "importance": perm.importances_mean,
        "std": perm.importances_std,
    }).sort_values("importance", ascending=False)
    perm_table.round(4).to_csv(f"{RESULT_DIR}/permutation_importance.csv", index=False)

    # barh 는 아래에서 위로 그리므로 순서를 뒤집어 가장 중요한 변수가 위에 오게 한다
    rf = rf_importance[::-1]
    perm_table = perm_table[::-1]
    colors = ["tomato" if selected else "lightgray" for selected in rf["selected"]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].barh(rf["feature"], rf["importance"], xerr=rf["std"], color=colors, ecolor="gray")
    axes[0].set_title(
        f"RF Feature Importance (빨강 = 선택된 상위 {TOP_N}개, 막대 끝 선 = 트리 간 표준편차)")
    axes[1].barh(perm_table["feature"], perm_table["importance"], xerr=perm_table["std"],
                 color="steelblue", ecolor="gray")
    axes[1].set_title(f"Permutation Importance (최종 모델 {final_name}, test, 30회 반복)")
    save_fig("07_feature_importance")


def explain_with_shap(final_pipe, final_name, X_test):
    # SHAP 은 모델에 실제로 들어가는 값이 필요해서 전처리까지만 적용한 데이터를 만든다
    preprocessor = final_pipe[:-1]
    X_model = pd.DataFrame(preprocessor.transform(X_test), columns=feature_names(preprocessor))

    shap_values = shap.TreeExplainer(final_pipe["model"]).shap_values(X_model)
    if np.ndim(shap_values) == 3:  # RandomForest 는 클래스별 값을 주므로 생존(1)만 쓴다
        shap_values = shap_values[:, :, 1]

    shap_table = pd.DataFrame({
        "feature": X_model.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    shap_table.round(4).to_csv(f"{RESULT_DIR}/shap_importance.csv", index=False)

    np.random.seed(SEED)  # summary_plot 의 점 위치(jitter)가 실행마다 달라지지 않게 고정
    shap.summary_plot(shap_values, X_model, show=False, max_display=12)
    plt.title(f"SHAP summary ({final_name}, test)")
    save_fig("08_shap_summary")

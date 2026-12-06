"""Titanic 특성 공학 파이프라인 전체 실행.

실행: python main.py  (figures/, results/ 에 그림과 표가 저장된다)
"""
import os

import numpy as np

from analysis import explain_with_shap, plot_importance, tune_models
from automl import run_automl
from config import FIG_DIR, RESULT_DIR
from eda import run_eda
from experiments import (
    MODELS,
    compare_derived,
    compare_encoding,
    compare_imputation,
    compare_scaling,
    compare_selection,
    plot_experiments,
    rank_features,
    run_experiments,
)
from preprocess import add_features, load_data, make_pipe, split_data


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    df = load_data()
    print("shape:", df.shape)
    print("타겟(Survived) 분포:", df["Survived"].value_counts().to_dict())
    run_eda(df)

    df = add_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    print("train:", X_train.shape, "test:", X_test.shape)

    preprocessor = make_pipe(MODELS["RandomForest"])[:-1]
    assert not np.isnan(preprocessor.fit_transform(X_train, y_train)).any(), "전처리 후 결측이 남음"

    compare_imputation(X_train, y_train)
    compare_encoding(X_train, y_train)
    compare_scaling(X_train, y_train)
    compare_derived(X_train, y_train)

    rf_importance = rank_features(X_train, y_train)
    compare_selection(X_train, y_train, X_test, y_test, n_features=len(rf_importance))

    exp_table = run_experiments(X_train, y_train, X_test, y_test)
    plot_experiments(exp_table)

    final_name, final_pipe = tune_models(X_train, y_train, X_test, y_test)
    plot_importance(rf_importance, final_pipe, final_name, X_test, y_test)
    explain_with_shap(final_pipe, final_name, X_test)

    run_automl(X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()

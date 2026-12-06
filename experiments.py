"""전처리 전략 비교 실험: 단독 비교, 변수 선택 전/후, Base/Exp-1~3."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

from config import RESULT_DIR, SEED, save_fig
from preprocess import ORIG_CAT, ORIG_NUM, TOP_N, feature_names, make_pipe

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "RandomForest": RandomForestClassifier(random_state=SEED),
    "XGBoost": XGBClassifier(random_state=SEED),
    "LightGBM": LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1),
}
EXPERIMENTS = {
    "Exp-1": {"impute": "mean", "encode": "onehot", "scale": "standard", "select": False},
    "Exp-2": {"impute": "median", "encode": "label", "scale": "minmax", "select": True},
    "Exp-3": {"impute": "most_frequent", "encode": "onehot", "scale": "robust", "select": True},
}


def cv_scores(pipe, X, y):
    """5-fold 교차검증 평균 점수. gap(train - CV)이 클수록 과적합이다."""
    result = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, return_train_score=True)
    scores = {f"cv_{metric}": result[f"test_{metric}"].mean() for metric in SCORING}
    scores["cv_accuracy_std"] = result["test_accuracy"].std()
    scores["train_accuracy"] = result["train_accuracy"].mean()
    scores["gap"] = scores["train_accuracy"] - scores["cv_accuracy"]
    return scores


def test_metrics(y_true, pred, proba):
    return {
        "test_accuracy": accuracy_score(y_true, pred),
        "test_precision": precision_score(y_true, pred),
        "test_recall": recall_score(y_true, pred),
        "test_f1": f1_score(y_true, pred),
        "test_roc_auc": roc_auc_score(y_true, proba),
    }


def test_scores(pipe, X_train, y_train, X_test, y_test):
    pipe.fit(X_train, y_train)
    return test_metrics(y_test, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1])


def save_table(rows, name, index="option"):
    """전체 지표 표와, 모델을 열로 펼친 CV Accuracy 요약표(_acc)를 저장한다."""
    table = pd.DataFrame(rows).round(4)
    table.to_csv(f"{RESULT_DIR}/{name}.csv", index=False)

    acc = table.pivot(index=index, columns="model", values="cv_accuracy")
    acc = acc.loc[table[index].unique(), list(MODELS)]  # pivot 이 바꾼 순서를 되돌린다
    acc.to_csv(f"{RESULT_DIR}/{name}_acc.csv")
    return table


def compare(options, X_train, y_train):
    """options 의 조건만 바꾸고 나머지는 make_pipe 기본값으로 둔 채 모델별 CV 점수를 구한다."""
    rows = []
    for label, params in options.items():
        for name, model in MODELS.items():
            scores = cv_scores(make_pipe(model, **params), X_train, y_train)
            rows.append({"option": label, "model": name, **scores})
    return rows


def compare_imputation(X_train, y_train):
    rows = compare({
        "Mean": {"impute": "mean"},
        "Median": {"impute": "median"},
        "Most Frequent": {"impute": "most_frequent"},
    }, X_train, y_train)

    # Drop NA 는 행 수가 달라지므로 따로 계산한다
    keep = X_train[["Age", "Embarked"]].notna().all(axis=1)
    print("Drop NA 후 train 행 수:", keep.sum(), "/", len(X_train))
    for name, model in MODELS.items():
        scores = cv_scores(make_pipe(model), X_train[keep], y_train[keep])
        rows.append({"option": f"Drop NA (n={keep.sum()})", "model": name, **scores})
    save_table(rows, "cmp_imputation")


def compare_encoding(X_train, y_train):
    rows = compare({
        "One-Hot": {"encode": "onehot"},
        "Label": {"encode": "label"},
    }, X_train, y_train)
    save_table(rows, "cmp_encoding")


def compare_scaling(X_train, y_train):
    rows = compare({
        "없음": {"scale": "none"},
        "Standard": {"scale": "standard"},
        "MinMax": {"scale": "minmax"},
        "Robust": {"scale": "robust"},
    }, X_train, y_train)
    save_table(rows, "cmp_scaling")


def compare_derived(X_train, y_train):
    rows = compare({
        "원본 변수만(7개)": {"num": ORIG_NUM, "cat": ORIG_CAT},
        "원본+파생(12개)": {},
    }, X_train, y_train)
    save_table(rows, "cmp_derived")


def rank_features(X_train, y_train):
    """train 전체로 RF 를 학습해 변수 중요도 순위를 구한다(어떤 변수가 뽑히는지 확인용)."""
    pipe = make_pipe(MODELS["RandomForest"]).fit(X_train, y_train)
    forest = pipe["model"]
    importance = pd.DataFrame({
        "feature": feature_names(pipe["prep"]),
        "importance": forest.feature_importances_,
        "std": np.std([tree.feature_importances_ for tree in forest.estimators_], axis=0),
    })
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    importance["selected"] = importance.index < TOP_N
    importance.round(4).to_csv(f"{RESULT_DIR}/feature_importance_rf.csv", index=False)

    selected = importance.loc[importance["selected"], "feature"].tolist()
    print(f"전체 {len(importance)}개 중 상위 {TOP_N}개:", selected)
    return importance


def compare_selection(X_train, y_train, X_test, y_test, n_features):
    options = {f"전체 변수({n_features}개)": False, f"상위 {TOP_N}개 선택": True}
    rows = []
    for label, select in options.items():
        for name, model in MODELS.items():
            rows.append({
                "option": label,
                "model": name,
                **cv_scores(make_pipe(model, select=select), X_train, y_train),
                **test_scores(make_pipe(model, select=select), X_train, y_train, X_test, y_test),
            })
    save_table(rows, "cmp_selection")


def run_experiments(X_train, y_train, X_test, y_test):
    rows = []

    # Base: 전처리가 없으면 문자열과 결측을 모델에 넣을 수 없어서
    # 원본 수치형만 쓰고 결측 행은 제거한다
    base_train, base_test = X_train[ORIG_NUM].dropna(), X_test[ORIG_NUM].dropna()
    base_y_train, base_y_test = y_train[base_train.index], y_test[base_test.index]
    print("Base 사용 행 수 - train:", len(base_train), "test:", len(base_test))
    for name, model in MODELS.items():
        rows.append({
            "experiment": "Base",
            "model": name,
            "n_train": len(base_train),
            "n_test": len(base_test),
            **cv_scores(clone(model), base_train, base_y_train),
            **test_scores(clone(model), base_train, base_y_train, base_test, base_y_test),
        })

    for exp, params in EXPERIMENTS.items():
        for name, model in MODELS.items():
            rows.append({
                "experiment": exp,
                "model": name,
                "n_train": len(X_train),
                "n_test": len(X_test),
                **cv_scores(make_pipe(model, **params), X_train, y_train),
                **test_scores(make_pipe(model, **params), X_train, y_train, X_test, y_test),
            })

    table = save_table(rows, "exp_main", index="experiment")
    columns = ["experiment", "model", "cv_accuracy", "cv_f1", "cv_roc_auc", "gap", "test_accuracy"]
    print(table[columns].to_string(index=False))
    return table


def plot_experiments(table):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.barplot(data=table, x="experiment", y="cv_accuracy", hue="model", ax=axes[0])
    axes[0].set_ylim(0.6, 0.9)
    axes[0].set_title("실험별 5-fold CV Accuracy")
    sns.barplot(data=table, x="experiment", y="gap", hue="model", ax=axes[1])
    axes[1].set_title("과적합 정도 (train Accuracy - CV Accuracy)")
    for ax in axes:
        ax.legend(fontsize=8)
    save_fig("06_experiment_comparison")

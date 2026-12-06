"""EDA: 결측치, 이상치, 변수 분포, 상관관계, 타겟 분포를 표와 그림으로 저장한다."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import RESULT_DIR, save_fig

NUM_COLS = ["Age", "Fare", "SibSp", "Parch"]
CAT_COLS = ["Sex", "Pclass", "Embarked"]


def missing_ratio(df):
    missing = pd.DataFrame({
        "결측 수": df.isna().sum(),
        "결측 비율(%)": (df.isna().mean() * 100).round(2),
    })
    missing = missing[missing["결측 수"] > 0].sort_values("결측 수", ascending=False)
    missing.to_csv(f"{RESULT_DIR}/eda_missing.csv", index_label="컬럼")

    plt.figure(figsize=(5, 3))
    sns.barplot(x=missing.index, y=missing["결측 비율(%)"], color="steelblue")
    plt.xlabel("")
    plt.title("컬럼별 결측치 비율(%)")
    save_fig("01_missing_barplot")


def outlier_table(df):
    """IQR 규칙(Q1 - 1.5*IQR 미만, Q3 + 1.5*IQR 초과)으로 이상치 개수를 센다."""
    rows = []
    for col in NUM_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        rows.append({
            "컬럼": col,
            "Q1": q1,
            "Q3": q3,
            "최댓값": df[col].max(),
            "이상치 수": n_out,
            "이상치 비율(%)": round(n_out / len(df) * 100, 2),
            "왜도": round(df[col].skew(), 2),
        })
    pd.DataFrame(rows).to_csv(f"{RESULT_DIR}/eda_outliers.csv", index=False)


def plot_distributions(df):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, col in zip(axes, NUM_COLS):
        sns.histplot(df[col], bins=30, kde=(col in ["Age", "Fare"]), ax=ax)
        ax.set_title(f"{col} 분포")
    save_fig("02_histograms")

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, col in zip(axes, NUM_COLS):
        sns.boxplot(data=df, x="Survived", y=col, ax=ax)
        ax.set_title(f"생존 여부별 {col}")
    save_fig("03_boxplots")


def plot_correlation(df):
    # Sex 는 문자열이라 0/1 로 바꿔서 상관계수에 포함시킨다
    cols = ["Survived", "Pclass", "Sex_female", "Age", "SibSp", "Parch", "Fare"]
    corr = df.assign(Sex_female=(df["Sex"] == "female").astype(int))[cols].corr()
    corr.round(3).to_csv(f"{RESULT_DIR}/eda_corr.csv")

    plt.figure(figsize=(6.5, 5.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("상관관계 Heatmap")
    save_fig("04_corr_heatmap")


def plot_target(df):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    sns.countplot(data=df, x="Survived", ax=axes[0])
    axes[0].set_title("타겟 분포 (0=사망, 1=생존)")
    for ax, col in zip(axes[1:], CAT_COLS):
        sns.countplot(data=df, x=col, hue="Survived", ax=ax)
        ax.set_title(f"{col}별 생존 여부")
    save_fig("05_countplots")


def survival_rate_table(df):
    rows = []
    for col in CAT_COLS:
        for value, group in df.groupby(col):
            rows.append({
                "변수": col,
                "값": value,
                "count": len(group),
                "mean": round(group["Survived"].mean(), 3),
            })
    pd.DataFrame(rows).to_csv(f"{RESULT_DIR}/eda_survival_rate.csv", index=False)


def run_eda(df):
    missing_ratio(df)
    outlier_table(df)
    plot_distributions(df)
    plot_correlation(df)
    plot_target(df)
    survival_rate_table(df)

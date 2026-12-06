"""데이터 로드, 파생 변수 생성, 전처리 Pipeline 구성."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from config import DATA_PATH, SEED

TARGET = "Survived"
ORIG_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
ORIG_CAT = ["Sex", "Embarked"]
NUM = ORIG_NUM + ["FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
CAT = ORIG_CAT + ["Title"]
TOP_N = 8  # 변수 선택에서 남길 변수 개수


def load_data():
    df = pd.read_csv(DATA_PATH)
    assert df.shape == (891, 12), "Kaggle Titanic train.csv 와 크기가 다름"
    return df


def add_features(df):
    """파생 변수 추가. 모두 행 단위 계산이라 train/test 분할 전에 해도 누수가 없다."""
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    # Cabin 은 77% 가 결측이라 값 대신 기록 유무만 쓴다
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    title = df["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
    return df


def split_data(df):
    X, y = df[NUM + CAT], df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def make_pipe(model, impute="median", encode="onehot", scale="standard", select=False,
              num=NUM, cat=CAT):
    """결측치 처리 → 스케일링/인코딩 → (변수 선택) → 모델 순서의 Pipeline 을 만든다."""
    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }
    encoders = {
        # Sex 처럼 값이 2개인 변수는 열을 1개만 만들어 중복을 피한다
        "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary"),
        # LabelEncoder 는 타겟용이라 입력 변수에는 같은 방식의 OrdinalEncoder 를 쓴다
        "label": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    }
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy=impute)),
        ("scale", scalers[scale]),
    ])
    # 범주형은 평균/중앙값이 없어서 항상 최빈값으로 채운다
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", encoders[encode]),
    ])
    steps = [("prep", ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)]))]
    if select:
        selector = SelectFromModel(RandomForestClassifier(random_state=SEED),
                                   max_features=TOP_N, threshold=-np.inf)
        steps.append(("select", selector))
    steps.append(("model", clone(model)))
    return Pipeline(steps)


def feature_names(transformer):
    """ColumnTransformer 가 붙인 'num__', 'cat__' 접두어를 뗀 변수 이름."""
    return [name.split("__")[1] for name in transformer.get_feature_names_out()]

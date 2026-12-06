# 특성 공학(Feature Engineering) 파이프라인 설계 및 성능 비교

- 과목: 빅데이터분석 (천세진 교수님)
- 학번 / 이름: 2243083 / 박재현
- 소스코드: <https://github.com/proteinJ/feature-engineering-pipeline>
- 실행 환경: Python 3.11, scikit-learn 1.9.1, xgboost 3.2.0, lightgbm 4.7.0, shap 0.51.0, flaml 2.8.0 (전체 버전은 `requirements.txt`)

## 0. 요약

- Titanic 데이터(891행)로 EDA → 결측치 처리 → 인코딩 → 스케일링 → 변수 선택 → 모델 학습·평가를 하나의 scikit-learn `Pipeline` 으로 구현하고, 전략을 바꿔 가며 4개 모델(Logistic Regression, Random Forest, XGBoost, LightGBM)의 성능을 비교했다.
- 모든 비교는 학습용 712행에 대한 **Stratified 5-fold 교차검증(CV)** 평균으로 하고, 따로 떼어 둔 **hold-out test 179행**으로 마지막에 확인했다. 시드는 42로 고정했다.
- 전처리를 전혀 하지 않은 Base 의 CV Accuracy 는 0.7096\~0.7357 이었고, 전처리·파생 변수를 넣은 실험(Exp-1\~3)은 0.7950\~0.8329 로 올랐다.
- 기본 설정 모델 중 CV 최고 조합은 **Exp-3 (Most Frequent / One-Hot / Robust / 변수 선택 O) + XGBoost = 0.8329** 였다. GridSearchCV 로 튜닝한 XGBoost 는 CV 0.8441 까지 올랐지만 hold-out test 에서는 0.7821 로, 튜닝 전(0.8156)보다 높지 않았다.
- 결과적으로 성능을 크게 바꾼 것은 대치법이나 스케일러 종류가 아니었다. **범주형 변수를 인코딩해서 쓸 수 있게 한 것과 파생 변수(특히 Title)** 의 효과가 훨씬 컸다.

## 1. 데이터셋 소개 (STEP 01)

- **데이터**: Kaggle "Titanic - Machine Learning from Disaster" 의 `train.csv`. 같은 내용의 공개 사본(GitHub `datasciencedojo/datasets` 의 `titanic.csv`)을 내려받아 `data/train.csv` 로 저장했다. 행·열 수(891×12)는 데이터를 읽을 때 `assert` 로 확인하며, 컬럼명·결측 개수(Age 177, Cabin 687, Embarked 2)·생존자 수(342)도 Kaggle `train.csv` 와 같다.
- **문제 유형**: 지도학습 - 이진 분류
- **shape 출력**: `(891, 12)` → 샘플 891개(500개 이상 조건 충족), 컬럼 12개
- **타겟**: `Survived` (0 = 사망, 1 = 생존)
- 수치형 변수(Age, Fare, SibSp, Parch, Pclass)와 범주형 변수(Sex, Embarked, Name, Ticket, Cabin)를 모두 포함한다.

| 컬럼 | 타입 | 설명 | 사용 여부 |
|---|---|---|---|
| PassengerId | 정수 | 승객 번호(단순 일련번호) | 제외(정보 없음) |
| **Survived** | 정수 | 생존 여부 (0/1) | **타겟** |
| Pclass | 정수 | 객실 등급 (1, 2, 3등석) | 수치형(순서 있음) |
| Name | 문자열 | 이름(호칭 포함) | 호칭(Title)만 추출 |
| Sex | 문자열 | 성별 | 범주형 |
| Age | 실수 | 나이 | 수치형 |
| SibSp | 정수 | 함께 탄 형제자매·배우자 수 | 수치형 |
| Parch | 정수 | 함께 탄 부모·자녀 수 | 수치형 |
| Ticket | 문자열 | 티켓 번호 | 제외(거의 고유값) |
| Fare | 실수 | 요금 | 수치형 |
| Cabin | 문자열 | 객실 번호 | 기록 유무(HasCabin)만 사용 |
| Embarked | 문자열 | 탑승 항구 (C, Q, S) | 범주형 |

## 2. EDA 결과 (STEP 02)

### 2.1 결측치 비율

| 컬럼 | 결측 수 | 결측 비율(%) |
|---|---|---|
| Cabin | 687 | 77.10 |
| Age | 177 | 19.87 |
| Embarked | 2 | 0.22 |

![결측치 비율](figures/01_missing_barplot.png)

- `Cabin` 은 77.1% 가 비어 있어 값을 채우는 것이 의미가 없다. → 번호 자체는 버리고 "기록이 있는지"만 파생 변수로 쓴다.
- `Age` 는 19.87% 가 결측이다. 행을 지우면 표본의 약 1/5 을 잃으므로 대치(imputation) 방법 비교의 주 대상이다.
- `Embarked` 는 2건(0.22%)만 결측이다.

### 2.2 변수 분포 (Histogram)

![히스토그램](figures/02_histograms.png)

- `Age` 는 20\~30대가 가장 많은 종 모양에 가깝다(왜도 0.39).
- `Fare` 는 대부분 낮은 요금에 몰려 있고 오른쪽 꼬리가 매우 길다(왜도 4.79, 최댓값 512.33).
- `SibSp`, `Parch` 는 0 이 대부분인 개수형 변수다.

### 2.3 이상치 탐색 (Boxplot, IQR 규칙)

![박스플롯](figures/03_boxplots.png)

| 컬럼 | Q1 | Q3 | 최댓값 | 이상치 수 | 이상치 비율(%) | 왜도 |
|---|---|---|---|---|---|---|
| Age | 20.12 | 38.00 | 80.00 | 11 | 1.23 | 0.39 |
| Fare | 7.91 | 31.00 | 512.33 | 116 | 13.02 | 4.79 |
| SibSp | 0.00 | 1.00 | 8.00 | 46 | 5.16 | 3.70 |
| Parch | 0.00 | 0.00 | 6.00 | 213 | 23.91 | 2.75 |

- IQR 규칙(Q1-1.5·IQR 미만 또는 Q3+1.5·IQR 초과)으로 세면 `Fare` 에서 116건(13.02%)이 이상치로 잡힌다.
- `Parch` 는 Q1 = Q3 = 0 이라 0 이 아닌 값이 전부 이상치로 계산된다(213건). 개수형 변수에는 IQR 규칙이 맞지 않는 예라서 이상치로 보지 않았다.
- 높은 요금은 입력 오류가 아니라 실제 1등석 요금이므로 **행을 제거하지 않았다.** 대신 이상치에 덜 민감한 RobustScaler 를 스케일링 비교 대상에 넣었다.

### 2.4 상관관계 (Heatmap)

![상관관계](figures/04_corr_heatmap.png)

- 타겟과의 상관: 성별(여성=1) 0.543, Pclass -0.338, Fare 0.257 순으로 크다. Age(-0.077), SibSp(-0.035), Parch(0.082)는 선형 상관이 약하다.
- 설명 변수끼리는 Pclass–Fare 가 -0.549(등급이 높을수록 요금이 비쌈), SibSp–Parch 가 0.415 로 관련이 있다. → SibSp 와 Parch 를 합친 `FamilySize` 파생 변수의 근거.

### 2.5 타겟 분포와 범주형 변수 (Countplot)

![카운트플롯](figures/05_countplots.png)

| 변수 | 값 | 인원 수 | 생존율 |
|---|---|---|---|
| Sex | female | 314 | 0.742 |
| Sex | male | 577 | 0.189 |
| Pclass | 1 | 216 | 0.630 |
| Pclass | 2 | 184 | 0.473 |
| Pclass | 3 | 491 | 0.242 |
| Embarked | C | 168 | 0.554 |
| Embarked | Q | 77 | 0.390 |
| Embarked | S | 644 | 0.337 |

- **불균형 여부**: 사망 549명(61.6%), 생존 342명(38.4%). 심한 불균형은 아니지만 한쪽이 더 많으므로 Accuracy 만 보지 않고 Precision·Recall·F1·ROC-AUC 를 함께 보고, 데이터 분할과 교차검증을 모두 타겟 비율을 유지하는 방식(stratify)으로 했다.
- 여성 생존율 0.742, 남성 0.189 로 성별 차이가 가장 크다. 등급별로는 1등석 0.63 > 2등석 0.473 > 3등석 0.242.

### 2.6 EDA 정리

- **데이터 품질 문제**: Cabin 의 대량 결측, Age 의 20% 결측, Fare 의 심한 오른쪽 치우침, 문자열 컬럼(Name, Ticket, Cabin)은 그대로는 모델에 넣을 수 없음.
- **주요 변수**: Sex, Pclass, Fare 가 생존과 관련이 크다. 가장 중요한 Sex 가 범주형이므로 **인코딩 없이는 가장 좋은 변수를 못 쓴다**는 점이 뒤 실험의 핵심이 된다.

## 3. Feature Engineering 과정 (STEP 03)

### 3.1 파이프라인 구조와 실험 방법

```
ColumnTransformer
 ├─ 수치형: SimpleImputer(전략 선택) → Scaler(선택)
 └─ 범주형: SimpleImputer(최빈값)   → Encoder(선택)
→ (선택) SelectFromModel(RandomForest, 상위 8개)
→ 모델
```

- 위 전체를 scikit-learn `Pipeline` 한 개로 묶었다(`preprocess.py` 의 `make_pipe` 함수).
- **데이터 누수 방지**: 대치값(평균 등)·스케일 기준·인코딩 범주·변수 선택은 모두 Pipeline 안에서 학습 fold 만으로 fit 되고, 검증 fold 와 hold-out test 에는 transform 만 적용된다.
- 데이터 분할: train 712행 / hold-out test 179행 (8:2, stratify, seed 42).
- 비교 기준: train 712행에 대한 Stratified 5-fold CV 평균. `gap` = (CV 학습 fold 의 Accuracy) - (CV 검증 fold 의 Accuracy) 로, 클수록 과적합이다.
- 단독 비교에서는 한 가지 요소만 바꾸고 나머지는 **Median / One-Hot / Standard / 변수 선택 없음**으로 고정했다.
- 모델 설정: LogisticRegression(max_iter=2000), 나머지 세 모델은 기본값 + random_state=42.
- 참고: train 712행에서 1명은 Accuracy 0.14%p 이고, CV Accuracy 의 fold 간 표준편차는 대략 0.02\~0.03 이다. 따라서 **1%p 안쪽의 차이는 우연일 수 있다**는 전제로 해석했다.

### 3.2 파생 변수 생성 (5개)

| 파생 변수 | 만드는 법 | 이유 |
|---|---|---|
| FamilySize | SibSp + Parch + 1 | 동승 가족 수를 한 변수로 |
| IsAlone | FamilySize == 1 이면 1 | 혼자 탄 승객 구분 |
| FarePerPerson | Fare / FamilySize | 가족 단위 요금을 1인당으로 환산 |
| HasCabin | Cabin 기록이 있으면 1 | 결측 77% 인 Cabin 에서 쓸 수 있는 정보만 사용 |
| Title | Name 에서 호칭 추출 (Mr, Mrs, Miss, Master, 그 외는 Rare) | 성별·나이·신분 정보를 함께 담음 |

모두 한 행 안에서만 계산되는 값이라(다른 행의 통계를 쓰지 않음) 분할 전에 만들어도 누수가 없다.

**원본 변수만 쓴 경우와 비교 (CV Accuracy)**

| 조건 | LogisticRegression | RandomForest | XGBoost | LightGBM |
|---|---|---|---|---|
| 원본 변수만(7개) | 0.7949 | 0.8062 | 0.7922 | 0.8160 |
| 원본+파생(12개) | 0.8287 | 0.8189 | 0.8189 | 0.8161 |

- 파생 변수를 넣으면 Logistic Regression +3.38%p, XGBoost +2.67%p, Random Forest +1.27%p 올랐고 LightGBM 은 사실상 그대로(+0.01%p)였다.
- 가장 많이 오른 것은 Logistic Regression 이다. 트리 모델은 변수를 여러 번 나누면서 조합을 알아서 찾지만, 선형 모델은 "혼자 탔는지", "호칭이 Mr 인지" 같은 정보를 변수로 직접 넣어 줘야 쓸 수 있어서 그런 것 같다.

### 3.3 결측치 처리 비교 (CV Accuracy)

| 조건 | LogisticRegression | RandomForest | XGBoost | LightGBM |
|---|---|---|---|---|
| Mean | 0.8273 | 0.8259 | 0.8175 | 0.8217 |
| Median | 0.8287 | 0.8189 | 0.8189 | 0.8161 |
| Most Frequent | 0.8259 | 0.8174 | 0.8259 | 0.8189 |
| Drop NA (n=573) | 0.8186 | 0.7994 | 0.7977 | 0.7994 |

- 수치형(Age)에 Mean / Median / Most Frequent 를 적용했다. 범주형(Embarked)은 평균·중앙값이 없으므로 세 경우 모두 최빈값으로 채웠다.
- Drop NA 는 Age 또는 Embarked 가 빈 행을 지운 것으로, train 이 712 → 573행으로 줄었다. **평가하는 행 자체가 달라지므로** 다른 세 방법과 엄밀한 비교는 아니다.
- **결과**: Mean / Median / Most Frequent 는 모델별로 0.28\~0.85%p 밖에 차이가 나지 않았다. 가장 좋은 방법도 모델마다 달라서(LR 은 Median, RF 는 Mean, XGBoost 는 Most Frequent) 어떤 대치법이 더 좋다고 하기는 어렵다.
- Drop NA 는 네 모델 모두에서 가장 낮았다(0.7977\~0.8186). 학습 데이터가 20% 가까이 줄어들고, 나이가 없는 승객은 아예 예측할 수 없게 되므로 쓰지 않는 것이 맞다고 생각한다.

### 3.4 인코딩 비교 (CV Accuracy)

| 조건 | LogisticRegression | RandomForest | XGBoost | LightGBM |
|---|---|---|---|---|
| One-Hot | 0.8287 | 0.8189 | 0.8189 | 0.8161 |
| Label | 0.7978 | 0.8189 | 0.8077 | 0.8104 |

- Label 인코딩은 범주를 정수(0, 1, 2 …)로 바꾸는 방식이며, 입력 변수용으로 Pipeline 에서 쓸 수 있는 `OrdinalEncoder` 로 구현했다. One-Hot 은 `OneHotEncoder` 를 썼고 값이 2개뿐인 Sex 는 열 1개만 만들도록 했다(`drop="if_binary"`).
- **결과**: Logistic Regression 은 Label 로 바꾸면 0.8287 → 0.7978 로 3.09%p 떨어졌다. XGBoost -1.12%p, LightGBM -0.57%p, Random Forest 는 0.8189 로 동일했다.
- **해석**: Label 인코딩을 하면 Title 이 알파벳 순서대로 Master=0, Miss=1, Mr=2, Mrs=3, Rare=4 가 된다. 이 숫자의 크기에는 아무 의미가 없는데 선형 모델은 숫자 크기 그대로 계산하기 때문에 성능이 떨어진다. 트리 모델은 값을 기준으로 여러 번 나눠서 쓸 수 있어 영향이 작았다.

### 3.5 스케일링 비교 (CV Accuracy)

| 조건 | LogisticRegression | RandomForest | XGBoost | LightGBM |
|---|---|---|---|---|
| 없음 | 0.8259 | 0.8189 | 0.8189 | 0.8175 |
| Standard | 0.8287 | 0.8189 | 0.8189 | 0.8161 |
| MinMax | 0.8315 | 0.8175 | 0.8189 | 0.8175 |
| Robust | 0.8230 | 0.8175 | 0.8161 | 0.8160 |

- **Logistic Regression**: 스케일러에 따라 0.8230\~0.8315 로 달라졌고 MinMax 가 가장 높았다. 차이는 최대 0.85%p 였다. 스케일링을 안 해도 0.8259 가 나왔는데, max_iter 를 2000 으로 크게 줘서 학습이 끝까지 수렴했기 때문이다.
- **트리 계열(RF, XGBoost, LightGBM)**: 0.14\~0.28%p(1\~2명) 차이밖에 없어 영향이 거의 없었다. XGBoost 는 스케일링 없음 / Standard / MinMax 결과가 0.8189 로 똑같았다. 트리는 값의 크기가 아니라 크고 작은 순서만 보고 나누기 때문에 스케일을 바꿔도 결과가 거의 같다.

## 4. 변수 선택 (STEP 04)

- **방법**: Random Forest Feature Importance 기준 **상위 8개** 선택. `SelectFromModel(RandomForestClassifier, max_features=8)` 을 Pipeline 안에 넣어 매 fold 마다 학습 데이터로만 중요도를 계산하게 했다.
- train 전체로 계산했을 때 전처리 후 18개 변수 중 선택된 8개: **Age, FarePerPerson, Fare, Sex_male, Title_Mr, Pclass, HasCabin, FamilySize** (파생 변수 4개 포함). 순위와 값은 6장의 Feature Importance 그림 왼쪽과 `results/feature_importance_rf.csv` 에 있다.

**제거 전/후 성능 비교** (Median / One-Hot / Standard 고정)

| 조건 | 모델 | CV Accuracy | CV F1 | CV ROC-AUC | Train Accuracy | gap | Test Accuracy |
|---|---|---|---|---|---|---|---|
| 전체 변수(18개) | LogisticRegression | 0.8287 | 0.7765 | 0.8715 | 0.8353 | 0.0066 | 0.8324 |
| 전체 변수(18개) | RandomForest | 0.8189 | 0.7633 | 0.8815 | 0.9863 | 0.1674 | 0.7933 |
| 전체 변수(18개) | XGBoost | 0.8189 | 0.7560 | 0.8847 | 0.9807 | 0.1618 | 0.8212 |
| 전체 변수(18개) | LightGBM | 0.8161 | 0.7557 | 0.8850 | 0.9666 | 0.1506 | 0.7877 |
| 상위 8개 선택 | LogisticRegression | 0.8062 | 0.7486 | 0.8666 | 0.8178 | 0.0116 | 0.7989 |
| 상위 8개 선택 | RandomForest | 0.8217 | 0.7637 | 0.8772 | 0.9863 | 0.1646 | 0.8212 |
| 상위 8개 선택 | XGBoost | 0.8259 | 0.7645 | 0.8848 | 0.9814 | 0.1555 | 0.8212 |
| 상위 8개 선택 | LightGBM | 0.8273 | 0.7667 | 0.8838 | 0.9656 | 0.1383 | 0.8156 |

- **트리 계열 3개 모델**: 변수를 18개에서 8개로 줄였는데도 CV Accuracy 가 떨어지지 않고 0.28\~1.12%p 올랐다. gap 도 RF 0.1674 → 0.1646, XGBoost 0.1618 → 0.1555, LightGBM 0.1506 → 0.1383 으로 조금씩 줄었고, test Accuracy 는 같거나 올랐다.
- **Logistic Regression**: 반대로 CV Accuracy 가 0.8287 → 0.8062 (2.25%p 하락), test 도 0.8324 → 0.7989 로 떨어졌다. 원래 gap 이 0.0066 밖에 안 돼서 과적합이 없던 모델이라, 변수를 줄이면 Title_Miss, Title_Mrs, Embarked 같은 정보만 잃게 된 것으로 보인다.

## 5. 모델 학습 과정과 성능 비교 표 (STEP 05)

### 5.1 필수 실험 구성

| 실험 | 결측치 처리 | 인코딩 | 스케일링 | Feature Selection | 사용 변수 |
|---|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | 없음 | 원본 수치형 5개 |
| Exp-1 | Mean | One-Hot | Standard | X | 원본 + 파생 (전처리 후 18개) |
| Exp-2 | Median | Label | MinMax | O (상위 8개) | 원본 + 파생 12개 중 8개 |
| Exp-3 | Most Frequent | One-Hot | Robust | O (상위 8개) | 전처리 후 18개 중 8개 |

**Base 를 실제로 돌린 방법**: 전처리가 "없음"이면 문자열 변수와 결측이 있는 행은 모델에 넣을 수 없다. 그래서 Base 는 ① 원본 수치형 5개(Pclass, Age, SibSp, Parch, Fare)만 사용하고 ② Age 가 빈 행은 제거하고(train 712 → 575행, test 179 → 139행) ③ 스케일링·인코딩·파생 변수·변수 선택 없이 모델만 학습했다. 따라서 Base 는 다른 실험과 평가 행이 다르다는 점을 감안해서 봐야 한다.

### 5.2 교차검증 성능 (5-fold 평균)

| 실험 | 모델 | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC | CV Accuracy 표준편차 |
|---|---|---|---|---|---|---|---|
| Base | LogisticRegression | 0.7148 | 0.6919 | 0.5361 | 0.6021 | 0.7610 | 0.0248 |
| Base | RandomForest | 0.7357 | 0.6965 | 0.6269 | 0.6577 | 0.7655 | 0.0328 |
| Base | XGBoost | 0.7096 | 0.6556 | 0.6136 | 0.6321 | 0.7452 | 0.0314 |
| Base | LightGBM | 0.7287 | 0.6811 | 0.6225 | 0.6498 | 0.7688 | 0.0139 |
| Exp-1 | LogisticRegression | 0.8273 | 0.7824 | 0.7694 | 0.7743 | 0.8719 | 0.0296 |
| Exp-1 | RandomForest | 0.8259 | 0.7862 | 0.7546 | 0.7696 | 0.8776 | 0.0299 |
| Exp-1 | XGBoost | 0.8175 | 0.7852 | 0.7253 | 0.7536 | 0.8828 | 0.0259 |
| Exp-1 | LightGBM | 0.8217 | 0.7906 | 0.7327 | 0.7597 | 0.8829 | 0.0269 |
| Exp-2 | LogisticRegression | 0.7950 | 0.7405 | 0.7292 | 0.7323 | 0.8556 | 0.0307 |
| Exp-2 | RandomForest | 0.8189 | 0.7781 | 0.7401 | 0.7583 | 0.8772 | 0.0205 |
| Exp-2 | XGBoost | 0.8105 | 0.7791 | 0.7107 | 0.7425 | 0.8814 | 0.0212 |
| Exp-2 | LightGBM | 0.8203 | 0.7852 | 0.7364 | 0.7593 | 0.8809 | 0.0336 |
| Exp-3 | LogisticRegression | 0.8006 | 0.7371 | 0.7508 | 0.7430 | 0.8646 | 0.0214 |
| Exp-3 | RandomForest | 0.8161 | 0.7697 | 0.7437 | 0.7563 | 0.8731 | 0.0180 |
| Exp-3 | XGBoost | 0.8329 | 0.8045 | 0.7473 | 0.7744 | 0.8790 | 0.0127 |
| Exp-3 | LightGBM | 0.8287 | 0.8024 | 0.7366 | 0.7673 | 0.8832 | 0.0264 |

### 5.3 과적합 정도와 hold-out test 성능

| 실험 | 모델 | Train Accuracy | gap | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Base | LogisticRegression | 0.7135 | -0.0013 | 0.6763 | 0.6304 | 0.5088 | 0.5631 | 0.7131 |
| Base | RandomForest | 0.9796 | 0.2439 | 0.6331 | 0.5536 | 0.5439 | 0.5487 | 0.6554 |
| Base | XGBoost | 0.9600 | 0.2504 | 0.6187 | 0.5417 | 0.4561 | 0.4952 | 0.6530 |
| Base | LightGBM | 0.8922 | 0.1635 | 0.6619 | 0.5926 | 0.5614 | 0.5766 | 0.6658 |
| Exp-1 | LogisticRegression | 0.8346 | 0.0073 | 0.8324 | 0.8000 | 0.7536 | 0.7761 | 0.8715 |
| Exp-1 | RandomForest | 0.9888 | 0.1629 | 0.7765 | 0.6986 | 0.7391 | 0.7183 | 0.8272 |
| Exp-1 | XGBoost | 0.9846 | 0.1671 | 0.8156 | 0.7647 | 0.7536 | 0.7591 | 0.8293 |
| Exp-1 | LightGBM | 0.9719 | 0.1502 | 0.7933 | 0.7286 | 0.7391 | 0.7338 | 0.8334 |
| Exp-2 | LogisticRegression | 0.8048 | 0.0098 | 0.7933 | 0.7286 | 0.7391 | 0.7338 | 0.8487 |
| Exp-2 | RandomForest | 0.9863 | 0.1674 | 0.7877 | 0.7313 | 0.7101 | 0.7206 | 0.8431 |
| Exp-2 | XGBoost | 0.9803 | 0.1699 | 0.8045 | 0.7576 | 0.7246 | 0.7407 | 0.8416 |
| Exp-2 | LightGBM | 0.9663 | 0.1460 | 0.8101 | 0.7778 | 0.7101 | 0.7424 | 0.8420 |
| Exp-3 | LogisticRegression | 0.8143 | 0.0137 | 0.8045 | 0.7576 | 0.7246 | 0.7407 | 0.8530 |
| Exp-3 | RandomForest | 0.9881 | 0.1720 | 0.8212 | 0.7761 | 0.7536 | 0.7647 | 0.8416 |
| Exp-3 | XGBoost | 0.9810 | 0.1482 | 0.8156 | 0.7647 | 0.7536 | 0.7591 | 0.8310 |
| Exp-3 | LightGBM | 0.9638 | 0.1351 | 0.7989 | 0.7463 | 0.7246 | 0.7353 | 0.8350 |

![실험 비교](figures/06_experiment_comparison.png)

- **Base → Exp**: 모든 모델에서 CV Accuracy 가 0.71\~0.74 정도에서 0.80\~0.83 정도로 올랐다. Base → Exp-1 로 보면 LR +11.25%p, XGBoost +10.79%p, LightGBM +9.30%p, RF +9.02%p 다.
- **모델별로 가장 좋았던 실험(CV Accuracy)**: Logistic Regression 과 Random Forest 는 Exp-1(0.8273, 0.8259), XGBoost 와 LightGBM 은 Exp-3(0.8329, 0.8287)였다. 전체에서 가장 높은 것은 Exp-3 + XGBoost(0.8329)이고, fold 간 표준편차도 0.0127 로 가장 작았다.
- **Exp-2 에서 LR 이 낮은 이유**: Exp-2 는 Label 인코딩과 변수 선택을 같이 쓰는데, 3.4절과 4장에서 봤듯이 둘 다 Logistic Regression 에는 불리했다(0.7950).
- **과적합**: Logistic Regression 은 gap 이 0.01 안팎이라 과적합이 거의 없다. 반면 트리 모델은 Exp-1\~3 에서 train Accuracy 가 0.96\~0.99 인데 CV 는 0.82 정도라서 gap 이 0.13\~0.17 로 크다(Base 에서는 0.16\~0.25).
- **hold-out test**: test Accuracy 는 Exp-1 + Logistic Regression(0.8324)이 가장 높고, 그다음이 Exp-3 + Random Forest(0.8212)다. 그런데 test 는 179행이라 1명만 달라져도 0.56%p 가 바뀐다. 1\~2%p 차이는 2\~4명 차이라서 순위에 큰 의미를 두지는 않았고, Exp 들의 test Accuracy(0.7765\~0.8324)가 CV 결과와 비슷하게 나온다는 것만 확인했다.

## 6. 가산점 항목

### 6.1 Pipeline 객체 활용

3.1절의 구조대로 모든 실험이 `Pipeline` + `ColumnTransformer` 로 실행된다. 전략 변경은 `make_pipe(model, impute=..., encode=..., scale=..., select=...)` 의 인자만 바꾸면 된다.

### 6.2 GridSearchCV

전처리는 Exp-1 조합으로 고정하고, Pipeline 전체를 대상으로 5-fold GridSearchCV(기준: Accuracy)를 돌렸다. 탐색 범위는 Random Forest 24개 조합(n_estimators, max_depth, min_samples_leaf), XGBoost 24개 조합(n_estimators, max_depth, learning_rate, subsample)이다.

| 모델 | 최적 하이퍼파라미터 | CV Accuracy | Train Accuracy | gap |
|---|---|---|---|---|
| RandomForest | {'max_depth': 8, 'min_samples_leaf': 1, 'n_estimators': 100} | 0.8386 | 0.9386 | 0.1000 |
| XGBoost | {'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 300, 'subsample': 1.0} | 0.8441 | 0.9428 | 0.0986 |

| 모델 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| RandomForest | 0.7989 | 0.7538 | 0.7101 | 0.7313 | 0.8428 |
| XGBoost | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8320 |

- 튜닝하고 나서 CV Accuracy 는 Random Forest 0.8259 → 0.8386, XGBoost 0.8175 → 0.8441 로 올랐다. gap 도 0.16\~0.17 에서 0.10 정도로 줄었는데, max_depth 가 8 과 3 으로 정해지면서 트리가 너무 깊어지지 않게 된 영향으로 보인다.
- 그런데 hold-out test 에서는 Random Forest 만 0.7765 → 0.7989 로 올랐고 XGBoost 는 0.8156 → 0.7821 로 오히려 내려갔다. **CV 점수가 오른 만큼 test 점수가 따라 오르지는 않았다.** test 가 179행뿐이라 몇 명 차이로도 점수가 바뀌므로, 튜닝 효과는 CV 에서만 확인된 셈이다.
- CV 점수가 가장 높은 **튜닝 XGBoost** 를 아래 설명(Feature Importance, SHAP)의 대상 모델로 사용했다.

### 6.3 Feature Importance 시각화

![Feature Importance](figures/07_feature_importance.png)

- 왼쪽: Random Forest 중요도(불순도 감소 기준)와 트리 간 표준편차. 빨간 막대가 4장에서 선택된 상위 8개다.
- 오른쪽: 최종 모델(튜닝 XGBoost)의 Permutation Importance. test 데이터에서 한 변수의 값을 무작위로 섞었을 때 Accuracy 가 얼마나 떨어지는지를 30회 반복해 평균한 값이다(원본 입력 변수 12개 기준).
- Title 을 섞으면 Accuracy 가 0.178 이나 떨어져서 가장 중요한 변수였다. 그다음은 Pclass(0.0272), Sex(0.0199), Age(0.0175) 순이다. EDA 에서 생존과 가장 관련이 컸던 Sex 가 여기서는 낮게 나왔는데, Title 에 이미 성별 정보(Mr = 성인 남성)가 들어 있어서 그런 것 같다.
- 두 방법의 순위가 다르게 나온 점도 눈에 띄었다. Fare 는 RF 중요도에서는 3위인데 Permutation Importance 에서는 0 이하(-0.0115)였다. 중요도는 한 가지 방법만 보고 판단하면 안 된다는 것을 알 수 있었다.

### 6.4 SHAP

![SHAP](figures/08_shap_summary.png)

- 최종 모델(튜닝 XGBoost)에 `shap.TreeExplainer` 를 적용해 test 179행의 SHAP 값을 구했다. 점 하나가 승객 한 명이고, 오른쪽에 있을수록 생존 쪽으로 예측을 밀었다는 뜻이다.
- 평균 |SHAP| 순위: Title_Mr(1.1302) > FarePerPerson(0.5671) > Age(0.472) > Fare(0.4354) > Pclass(0.3398) > HasCabin(0.3184) > Sex_male(0.3015).
- Title_Mr = 1(빨강)인 점들은 모두 왼쪽에 있어서 생존 확률을 크게 낮춘다. HasCabin = 1, 1등석(Pclass 숫자가 작음), 높은 FarePerPerson 은 오른쪽, 즉 생존 쪽으로 작용한다. Age 는 빨간 점(나이가 많음)이 왼쪽에 많아서 나이가 많을수록 불리했다.
- 상위 7개 중 3개(Title_Mr, FarePerPerson, HasCabin)가 직접 만든 파생 변수여서, 파생 변수가 실제로 모델에 쓰이고 있다는 것을 확인했다.

### 6.5 AutoML

AutoML 라이브러리 FLAML(2.8.0)로 모델 종류와 하이퍼파라미터를 자동으로 찾게 하고, 직접 구성한 모델과 비교했다. 전처리는 GridSearchCV 때와 같이 Exp-1 조합으로 고정했고, 후보는 LightGBM / XGBoost / Random Forest / Logistic Regression, 탐색은 5-fold CV Accuracy 기준 100회로 제한했다(약 1초). FLAML 이 고른 모델은 다른 실험과 같은 Pipeline·같은 fold 로 다시 평가해서 아래 표에 넣었다(`automl.py`).

| 방법 | 모델 | CV Accuracy | Train Accuracy | gap | Test Accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| 기본 설정 (Exp-1) | XGBoost | 0.8175 | 0.9846 | 0.1671 | 0.8156 | 0.7591 | 0.8293 |
| GridSearchCV | XGBoost | 0.8441 | 0.9428 | 0.0986 | 0.7821 | 0.7023 | 0.8320 |
| AutoML (FLAML) | XGBoost | 0.8230 | 0.8764 | 0.0534 | 0.7821 | 0.6929 | 0.8313 |

- FLAML 도 XGBoost 를 골랐다. 선택된 설정은 n_estimators 11, max_leaves 5, learning_rate 약 0.38 로, 트리 수가 적고 얕은 모델이다.
- CV Accuracy 는 0.8230 으로 기본 설정(0.8175)보다 조금 높고 GridSearchCV(0.8441)보다는 낮았다. 직접 정한 탐색 범위가 이 데이터에는 더 잘 맞았던 것 같다.
- 대신 gap 은 0.0534 로 셋 중 가장 작았다. 모델이 작아서 train Accuracy 가 0.8764 까지만 올라가고 과적합이 덜했다.
- test Accuracy 는 GridSearchCV 와 같은 0.7821 이었다. 6.2절에서 본 것처럼 test 가 179행이라 이 정도 차이로 우열을 말하기는 어렵다.
- 정리하면 AutoML 은 1초 정도의 탐색으로 직접 튜닝한 것과 비슷한 수준까지는 갔지만, 더 좋은 결과를 내지는 못했다. 이 데이터에서는 모델 탐색보다 전처리와 파생 변수가 성능에 더 큰 영향을 줬다는 앞의 결과와도 맞는다.

## 7. 최종 결론

### ① 어떤 전처리 전략이 가장 효과적이었나

기본 설정 모델 중에서는 Exp-3(Most Frequent / One-Hot / Robust / 변수 선택 O) + XGBoost 조합이 CV Accuracy 0.8329 로 가장 높았다. 하지만 요소를 하나씩 바꿔 본 결과를 보면, 대치법(Mean/Median/Most Frequent)이나 스케일러 종류를 바꾸는 것은 1%p 안쪽의 차이밖에 만들지 못했다. 성능에 실제로 영향이 컸던 것은 세 가지였다. (a) 결측 행을 버리지 않고 범주형 변수를 인코딩해서 쓰는 것, (b) 파생 변수를 추가하는 것, (c) 선형 모델에서는 Label 대신 One-Hot 을 쓰는 것이다.

### ② One-Hot 이 항상 좋은가

항상 좋은 것은 아니었다. Logistic Regression 에서는 One-Hot 이 Label 보다 3.09%p 높았지만, Random Forest 는 두 방식 모두 0.8189 로 같았고 XGBoost·LightGBM 도 0.57\~1.12%p 차이에 그쳤다. 순서가 없는 범주를 선형 모델에 넣을 때는 One-Hot 이 필요하지만 트리 모델은 Label 로도 충분했다. 그리고 이 데이터는 범주가 많아야 5개라서 One-Hot 의 단점(열이 늘어나는 것)이 문제가 되지 않았는데, 범주가 아주 많은 변수였다면 결과가 달랐을 수 있다.

### ③ Feature Selection 이 과적합 감소에 기여했나

트리 모델에서는 조금 기여했다. 변수를 18개에서 8개로 줄이자 gap(train - CV Accuracy)이 RF 0.1674 → 0.1646, XGBoost 0.1618 → 0.1555, LightGBM 0.1506 → 0.1383 으로 줄었고, CV·test Accuracy 는 그대로이거나 올랐다. 다만 줄어든 폭이 0.3\~1.2%p 로 크지 않았다. 과적합을 더 많이 줄인 것은 GridSearchCV 로 트리 깊이를 제한했을 때였다(gap 0.16\~0.17 → 약 0.10). 그리고 원래 과적합이 거의 없던 Logistic Regression 은 변수 선택을 하면 CV Accuracy 가 오히려 2.25%p 떨어졌다. 이 실험에서는 변수 선택이 과적합이 있는 모델에만 도움이 됐다.

### ④ 스케일링이 모델별로 어떤 영향을 줬나

트리 계열(RF, XGBoost, LightGBM)은 스케일링을 하든 안 하든, 어떤 스케일러를 쓰든 0.14\~0.28%p 밖에 달라지지 않아 영향이 없다고 봐도 된다. Logistic Regression 은 0.8230\~0.8315 로 가장 많이 달라졌지만 그래도 0.85%p 차이라서, 이 데이터에서 어떤 스케일러가 제일 좋다고 말하기는 어렵다.

### ⑤ Feature Engineering 이 성능 향상에 얼마나 기여했나

Base(CV Accuracy 0.7096\~0.7357)와 비교하면 Exp-1 은 모델별로 9.02\~11.25%p 높았다. 이 차이를 둘로 나눠 볼 수 있다. 먼저 결측 대치와 인코딩만 하고 원본 변수 7개를 쓴 경우가 Base 보다 7.05\~8.73%p 높았다. 가장 중요한 변수인 Sex 를 쓸 수 있게 된 효과가 크다고 생각한다. 여기에 파생 변수를 더하면 0.01\~3.38%p 가 추가로 올랐다. SHAP 과 Permutation Importance 에서도 파생 변수인 Title 이 가장 중요하게 나와서 파생 변수의 효과를 다시 확인할 수 있었다. 다만 Base 는 결측 행을 지워서 평가한 행이 다르기 때문에, 위 수치는 정확한 값이라기보다 대략적인 크기로 봐야 한다.

### 한계

- 데이터가 작다(train 712, test 179). 전략 사이의 차이가 대부분 fold 간 표준편차(0.02\~0.03)보다 작아서, 어느 쪽이 더 낫다고 확실히 말할 수 없는 비교가 많았다.
- Base 와 Drop NA 는 사용한 행이 달라서 다른 실험과 완전히 같은 조건에서 비교한 것이 아니다.
- 튜닝으로 CV 점수는 올랐지만 hold-out test 에서는 같은 결과가 나오지 않았다.

## 부록. 재현 방법

```
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python main.py    # figures/, results/ 생성 (약 1분)
.venv/bin/python build_report.py 보고서_2243083_박재현.pdf
```

코드는 `eda.py`(EDA), `preprocess.py`(파생 변수·Pipeline), `experiments.py`(비교 실험), `analysis.py`(GridSearchCV·중요도·SHAP), `automl.py`(AutoML 비교)로 나뉘어 있고 `main.py` 가 순서대로 실행한다.

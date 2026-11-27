"""
전처리 Pipeline 을 만들고, Train 으로만 기준값을 배웁니다.

핵심 규칙
1. 정답을 미리 알려 주는 열(LEAKY_COLUMNS)은 절대 특성으로 쓰지 않습니다.
2. 빈칸 채우기 값(중앙값·최빈값), 이상치 자르기 기준, 범주 목록은 모두 Train 에서만 구합니다.
   그래서 fit 은 Train 으로만, Valid/Test 에는 transform 만 합니다.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGET = "y"

# ── 정답 누설 열: 가게가 '폐업한 뒤에' 생기거나 바뀌는 정보 ─────────────────
LEAKY_COLUMNS = [
    "영업상태명", "영업상태코드",          # 지금 영업 중인지/폐업인지 = 정답 그 자체
    "상세영업상태명", "상세영업상태코드",
    "폐업일자",                            # 정답을 만든 열
    "최종수정시점",                        # 폐업 처리할 때 함께 수정됨 (Train 검사: y=1 중앙값 2017년, y=0 2020년)
    "데이터갱신시점", "데이터갱신구분",    # 갱신구분 'U' 인 가게는 Train 에서 100% y=0
    "도로명주소", "도로명우편번호",        # 옛날에 폐업한 가게는 도로명주소가 비어 있음 (y=1 빈칸 6.1% vs y=0 0.1%)
    "소재지면적",                          # 폐업 가게에만 빈칸이 있음 → 대신 '시설총규모' 사용
]

# ── 특성으로 쓰는 열: 개업(인허가) 시점에 알 수 있는 정보만 ─────────────────
NUMERIC_FEATURES = ["시설총규모", "좌표정보(X)", "좌표정보(Y)"]
CATEGORICAL_FEATURES = ["업태구분명", "법정동", "다중이용업소여부", "개업월"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class QuantileClipper(BaseEstimator, TransformerMixin):
    """너무 크거나 작은 값(이상치)을 Train 의 1%·99% 지점 값으로 잘라 냅니다.
    자르는 기준은 fit(=Train) 에서만 정해집니다."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def add_basic_columns(df: pd.DataFrame) -> pd.DataFrame:
    """원본 열을 특성으로 쓸 수 있는 모양으로 바꿉니다. (기준값을 배우지 않는 단순 변환)"""
    out = pd.DataFrame(index=df.index)
    out["시설총규모"] = pd.to_numeric(df["시설총규모"], errors="coerce")
    out["좌표정보(X)"] = pd.to_numeric(df["좌표정보(X)"], errors="coerce")
    out["좌표정보(Y)"] = pd.to_numeric(df["좌표정보(Y)"], errors="coerce")
    out["업태구분명"] = df["업태구분명"]
    out["법정동"] = df["법정동"]
    out["다중이용업소여부"] = df["다중이용업소여부"]
    # 개업한 '달'(1~12). 연도는 쓰지 않습니다: 시간순 분할이라 Test 연도는 Train 에 없기 때문입니다.
    out["개업월"] = pd.to_datetime(df["인허가일자"]).dt.month.astype(str)
    return out


def check_no_leak(columns):
    """특성 목록에 누설 열이 섞이면 바로 멈춥니다."""
    bad = set(columns) & set(LEAKY_COLUMNS + [TARGET])
    assert not bad, f"정답 누설 열이 특성에 들어 있습니다: {bad}"


def build_preprocessor() -> ColumnTransformer:
    check_no_leak(FEATURES)
    numeric = Pipeline([
        ("빈칸채우기", SimpleImputer(strategy="median")),   # Train 중앙값
        ("이상치자르기", QuantileClipper(0.01, 0.99)),       # Train 1%·99%
        ("로그", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("표준화", StandardScaler()),                        # Train 평균·표준편차
    ])
    # 좌표는 로그를 씌우면 의미가 없으므로 따로 처리합니다.
    coords = Pipeline([
        ("빈칸채우기", SimpleImputer(strategy="median")),
        ("표준화", StandardScaler()),
    ])
    categorical = Pipeline([
        ("빈칸채우기", SimpleImputer(strategy="most_frequent")),  # Train 최빈값
        # Train 에서 20번 미만 나온 범주는 '기타'로 묶고, Train 에 없던 범주는 0 으로 둡니다.
        ("원핫", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                               sparse_output=False)),
    ])
    return ColumnTransformer([
        ("면적", numeric, ["시설총규모"]),
        ("좌표", coords, ["좌표정보(X)", "좌표정보(Y)"]),
        ("범주", categorical, CATEGORICAL_FEATURES),
    ])


def load_xy(name: str):
    """train / valid 를 읽어 (X, y) 로 돌려줍니다. test 는 '최종 판정' 전까지 읽지 않습니다."""
    assert name in ("train", "valid"), "test.csv 는 '최종 판정' 전까지 읽지 않습니다."
    df = pd.read_csv(ROOT / "data" / f"{name}.csv", low_memory=False)
    return add_basic_columns(df), df[TARGET]


def main():
    X_train, y_train = load_xy("train")
    X_valid, y_valid = load_xy("valid")

    pre = build_preprocessor()
    pre.fit(X_train)                 # 기준값은 Train 에서만 배움
    Xt_train = pre.transform(X_train)
    Xt_valid = pre.transform(X_valid)  # Valid 는 transform 만

    print("Train 변환 후 크기:", Xt_train.shape, "/ Valid:", Xt_valid.shape)
    print("변환 후 빈칸 수 — Train:", int(np.isnan(Xt_train).sum()), "Valid:", int(np.isnan(Xt_valid).sum()))
    print("이상치 자르기 기준(Train 1%·99%, 시설총규모):",
          pre.named_transformers_["면적"].named_steps["이상치자르기"].low_.round(1),
          pre.named_transformers_["면적"].named_steps["이상치자르기"].high_.round(1))

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(pre, ROOT / "models" / "preprocessor.joblib")
    print("저장: models/preprocessor.joblib")


if __name__ == "__main__":
    main()

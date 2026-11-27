"""전처리에서 쓰는 직접 만든 변환기. 저장한 전처리기를 다른 파일에서도 불러올 수 있도록 따로 둡니다."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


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

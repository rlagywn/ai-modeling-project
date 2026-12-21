"""
3차시: 기준선 2개 + 모델 4개를 Valid 로 채점해 scoreboard.csv 에 기록합니다.

- 기준선 1 '아무것도 안 함': 가게 100곳을 무작위로 뽑습니다.
- 기준선 2 '사람 규칙': 시설총규모(㎡)가 작은 가게부터 100곳을 뽑습니다.
  (이유: 탐색 그래프에서 33㎡ 이하 작은 가게의 폐업 비율이 47%로 가장 높았습니다.)
- 모델 4개: 로지스틱 회귀, 결정트리, 랜덤포레스트, HistGradientBoosting
  모두 Pipeline(전처리 → 모델) 로 묶어서 Train 으로만 학습합니다.
test.csv 는 읽지 않습니다.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocess import ROOT, build_preprocessor, load_xy

matplotlib.use("Agg")
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

K = 100
SEED = 42


def precision_recall_at_k(y_true, score, k=K):
    """점수가 높은 상위 k곳을 뽑았을 때의 정밀도·재현율. 동점은 무작위로 섞어 공정하게 처리."""
    y_true = np.asarray(y_true)
    rng = np.random.RandomState(SEED)
    order = np.lexsort((rng.rand(len(score)), -np.asarray(score)))  # 점수 내림차순, 동점은 무작위
    top = y_true[order[:k]]
    return top.mean(), top.sum() / y_true.sum()


def make_models():
    return {
        "로지스틱 회귀": LogisticRegression(max_iter=1000, random_state=SEED),
        "결정트리(깊이5)": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "랜덤포레스트": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                          n_jobs=-1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=3, random_state=SEED),
    }


def row(name, kind, y_tr, s_tr, y_va, s_va, ok_va):
    """ok_va: 시설총규모가 0㎡가 아닌 Valid 가게(True). 0㎡ 가게는 대부분 폐업이라 점수를 부풀릴 수 있어 따로 점검."""
    p_tr, _ = precision_recall_at_k(y_tr, s_tr)
    p_no0, _ = precision_recall_at_k(np.asarray(y_va)[ok_va], np.asarray(s_va)[ok_va])
    p_va, r_va = precision_recall_at_k(y_va, s_va)
    return {
        "모델": name, "종류": kind,
        "Valid_Precision@100": round(p_va, 3), "Valid_Recall@100": round(r_va, 3),
        "Valid_PR-AUC": round(average_precision_score(y_va, s_va), 3),
        "Valid_ROC-AUC": round(roc_auc_score(y_va, s_va), 3),
        "Train_Precision@100": round(p_tr, 3),
        "Valid_P@100(0㎡제외)": round(p_no0, 3),
    }


def main():
    X_tr, y_tr = load_xy("train")
    X_va, y_va = load_xy("valid")
    rng = np.random.RandomState(SEED)
    rows = []
    ok_va = (X_va["시설총규모"] > 0).to_numpy()  # 0㎡(값 없음 의심) 가게 제외용 표시

    # 기준선 1: 아무것도 안 함 (무작위)
    rows.append(row("무작위 100곳", "기준선", y_tr, rng.rand(len(y_tr)), y_va, rng.rand(len(y_va)), ok_va))

    # 기준선 2: 사람 규칙 (작은 가게 먼저). 빈칸은 Train 중앙값으로 채움
    med = X_tr["시설총규모"].median()
    rule = lambda X: -X["시설총규모"].fillna(med).to_numpy()
    rows.append(row("사람 규칙(작은 가게 먼저)", "기준선", y_tr, rule(X_tr), y_va, rule(X_va), ok_va))

    # 모델 4개
    for name, model in make_models().items():
        pipe = Pipeline([("전처리", build_preprocessor()), ("모델", model)])
        pipe.fit(X_tr, y_tr)  # 전처리 기준값과 모델 모두 Train 에서만 배움
        rows.append(row(name, "모델", y_tr, pipe.predict_proba(X_tr)[:, 1],
                        y_va, pipe.predict_proba(X_va)[:, 1], ok_va))

    board = pd.DataFrame(rows)
    board.insert(0, "순위(Valid P@100)",
                 board["Valid_Precision@100"].rank(ascending=False, method="min").astype(int))
    board = board.sort_values("순위(Valid P@100)")
    board.to_csv(ROOT / "scoreboard.csv", index=False, encoding="utf-8-sig")
    print(board.to_string(index=False))
    print(f"\nValid 정답 비율(무작위의 기대 점수): {y_va.mean():.3f}")

    # 순위표 막대그래프
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b = board.sort_values("Valid_Precision@100")
    colors = ["#9aa0a6" if k == "기준선" else "#1a73e8" for k in b["종류"]]
    ax.barh(b["모델"], b["Valid_Precision@100"], color=colors)
    for i, v in enumerate(b["Valid_Precision@100"]):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center")
    ax.axvline(y_va.mean(), color="red", ls="--", lw=1)
    ax.text(y_va.mean(), -0.9, f" Valid 전체 폐업 비율 {y_va.mean():.2f}", color="red", fontsize=8)
    ax.set_xlabel("Valid Precision@100 (상위 100곳 중 실제 폐업 비율)")
    ax.set_title("모델·기준선 비교 (회색=기준선, 파랑=모델)")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    out = ROOT / "reports" / "figures" / "03_scoreboard.png"
    fig.savefig(out, dpi=150)
    print("저장:", out)


if __name__ == "__main__":
    main()

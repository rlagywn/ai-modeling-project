"""
4차시: 과적합 실험 + 임계값(K) 옮겨 보기 + 혼동행렬 + 특성 중요도. Train·Valid 만 사용합니다.

1) 과적합 그래프: 결정트리의 깊이(max_depth)를 1~30 으로 바꾸며 Train·Valid 점수를 나란히 그립니다.
2) K 곡선: 상위 K곳을 뽑을 때 정밀도(맞힌 비율)와 재현율(찾아낸 비율)이 어떻게 변하는지 봅니다.
3) 혼동행렬: 상위 100곳을 '폐업 예측'으로 보았을 때의 표 (Valid).
4) 순열 중요도: 한 열의 값을 섞었을 때 점수가 얼마나 떨어지는지로 모델이 본 열을 확인합니다.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from models import K, SEED, precision_recall_at_k
from preprocess import FEATURES, ROOT, build_preprocessor, load_xy

matplotlib.use("Agg")
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
FIG = ROOT / "reports" / "figures"


def overfit_curve(X_tr, y_tr, X_va, y_va):
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
    rec = []
    for d in depths:
        pipe = Pipeline([("전처리", build_preprocessor()),
                         ("모델", DecisionTreeClassifier(max_depth=d, random_state=SEED))])
        pipe.fit(X_tr, y_tr)
        s_tr, s_va = pipe.predict_proba(X_tr)[:, 1], pipe.predict_proba(X_va)[:, 1]
        rec.append({"max_depth": d,
                    "Train_PR-AUC": average_precision_score(y_tr, s_tr),
                    "Valid_PR-AUC": average_precision_score(y_va, s_va),
                    "Train_P@100": precision_recall_at_k(y_tr, s_tr)[0],
                    "Valid_P@100": precision_recall_at_k(y_va, s_va)[0]})
    df = pd.DataFrame(rec).round(3)
    df.to_csv(ROOT / "reports" / "overfit_table.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m in zip(axes, ["PR-AUC", "P@100"]):
        ax.plot(df["max_depth"], df[f"Train_{m}"], "o-", label="Train")
        ax.plot(df["max_depth"], df[f"Valid_{m}"], "s-", label="Valid")
        ax.set_xlabel("결정트리 깊이 (max_depth)"); ax.set_ylabel(m); ax.set_title(f"과적합 실험: {m}")
        ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "04_overfit.png", dpi=150); plt.close(fig)


def main():
    X_tr, y_tr = load_xy("train")
    X_va, y_va = load_xy("valid")

    print("== 1) 과적합 실험 ==")
    overfit_curve(X_tr, y_tr, X_va, y_va)

    # 최종 후보: 랜덤포레스트 (3차시 순위표 1위)
    rf = Pipeline([("전처리", build_preprocessor()),
                   ("모델", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                 n_jobs=-1, random_state=SEED))])
    rf.fit(X_tr, y_tr)
    s_va = rf.predict_proba(X_va)[:, 1]
    y = np.asarray(y_va)

    print("\n== 2) K 를 옮겨 보기 (Valid) ==")
    ks = [25, 50, 100, 200, 300, 500, 1000]
    kt = pd.DataFrame([{"K": k, "Precision@K": precision_recall_at_k(y, s_va, k)[0],
                        "Recall@K": precision_recall_at_k(y, s_va, k)[1]} for k in ks]).round(3)
    kt.to_csv(ROOT / "reports" / "k_table.csv", index=False)
    print(kt.to_string(index=False))
    grid = np.arange(10, 1001, 10)
    pr = [precision_recall_at_k(y, s_va, k) for k in grid]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(grid, [p for p, _ in pr], label="정밀도 Precision@K")
    ax.plot(grid, [r for _, r in pr], label="재현율 Recall@K")
    ax.axvline(K, color="gray", ls="--"); ax.text(K + 10, 0.05, "K=100 (예산)")
    ax.set_xlabel("컨설팅할 가게 수 K"); ax.set_title("K를 늘리면: 정밀도↓ 재현율↑ (Valid)")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(FIG / "05_precision_recall_by_k.png", dpi=150); plt.close(fig)

    print("\n== 3) 혼동행렬 (Valid, 상위 100곳을 '폐업 예측'으로) ==")
    rng = np.random.RandomState(SEED)
    order = np.lexsort((rng.rand(len(s_va)), -s_va))
    pred = np.zeros(len(y), dtype=int); pred[order[:K]] = 1
    cm = confusion_matrix(y, pred)
    print(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues")
    names = [["TN 안전→안전", "FP 안전인데 선택"], ["FN 폐업인데 놓침", "TP 폐업→선택"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["예측: 선택 안 함", "예측: 선택(상위100)"]); ax.set_yticks([0, 1], ["실제: 생존", "실제: 폐업"])
    ax.set_title("혼동행렬 (Valid)"); fig.tight_layout()
    fig.savefig(FIG / "06_confusion_matrix_valid.png", dpi=150); plt.close(fig)

    print("\n== 4) 순열 중요도 (Valid, 열 단위, PR-AUC 하락량) ==")
    imp = permutation_importance(rf, X_va[FEATURES], y_va, scoring="average_precision",
                                 n_repeats=10, random_state=SEED, n_jobs=1)
    it = pd.DataFrame({"열": FEATURES, "PR-AUC 하락량": imp.importances_mean.round(4),
                       "표준편차": imp.importances_std.round(4)}).sort_values("PR-AUC 하락량", ascending=False)
    it.to_csv(ROOT / "reports" / "importance_table.csv", index=False)
    print(it.to_string(index=False))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(it["열"][::-1], it["PR-AUC 하락량"][::-1], xerr=it["표준편차"][::-1], color="#1a73e8")
    ax.set_xlabel("값을 섞었을 때 PR-AUC 하락량 (클수록 중요)"); ax.set_title("모델이 본 열 (랜덤포레스트, Valid)")
    fig.tight_layout(); fig.savefig(FIG / "07_importance.png", dpi=150)


if __name__ == "__main__":
    main()

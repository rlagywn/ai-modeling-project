"""
5차시: 최종 판정. Test 를 '딱 한 번' 채점합니다.

⚠ 사용자가 '최종 판정'이라고 말하기 전에는 실행하지 않습니다. test.csv 를 읽는 곳은 이 파일 한 곳뿐입니다.
실행: .venv/bin/python src/final_test.py --final
"""
import sys

import matplotlib
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import Pipeline

from models import K, SEED, precision_recall_at_k
from preprocess import ROOT, TARGET, add_basic_columns, build_preprocessor, load_xy


matplotlib.use("Agg")
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    if "--final" not in sys.argv:
        sys.exit("최종 판정 전에는 실행하지 않습니다. 실행하려면 --final 을 붙이세요.")
    # 최종 모델: 3~4차시에 Valid 로 고른 랜덤포레스트. Train+Valid 로 다시 학습할지는 정하지 않았으므로 Train 만 사용.
    X_tr, y_tr = load_xy("train")
    pipe = Pipeline([("전처리", build_preprocessor()),
                     ("모델", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                   n_jobs=-1, random_state=SEED))])
    pipe.fit(X_tr, y_tr)

    test = pd.read_csv(ROOT / "data" / "test.csv", low_memory=False)   # ← 프로젝트에서 test 를 읽는 유일한 곳
    X_te, y_te = add_basic_columns(test), np.asarray(test[TARGET])
    s = pipe.predict_proba(X_te)[:, 1]
    p, r = precision_recall_at_k(y_te, s)
    ok = (X_te["시설총규모"] > 0).to_numpy()
    p0, _ = precision_recall_at_k(y_te[ok], s[ok])
    rng = np.random.RandomState(SEED)
    order = np.lexsort((rng.rand(len(s)), -s)); pred = np.zeros(len(s), int); pred[order[:K]] = 1
    print(f"Test 정답 비율 {y_te.mean():.3f}")
    print(f"Precision@100 {p:.3f} / Recall@100 {r:.3f} / PR-AUC {average_precision_score(y_te, s):.3f} / P@100(0㎡제외) {p0:.3f}")
    print("혼동행렬\n", confusion_matrix(y_te, pred))
    # 검증용: test.csv 를 다시 읽지 않도록 예측 결과를 따로 저장
    pd.DataFrame({"score": s, "y": y_te, "시설총규모": X_te["시설총규모"].to_numpy()}).to_csv(
        ROOT / "reports" / "test_predictions.csv", index=False)
    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(4.8, 4)); ax.imshow(cm, cmap="Blues")
    names = [["TN 안전→안전", "FP 안전인데 선택"], ["FN 폐업인데 놓침", "TP 폐업→선택"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["예측: 선택 안 함", "예측: 선택(상위100)"]); ax.set_yticks([0, 1], ["실제: 생존", "실제: 폐업"])
    ax.set_title("혼동행렬 (Test, 최종)"); fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "08_confusion_matrix_test.png", dpi=150)
    pd.DataFrame([{"모델": "랜덤포레스트(최종)", "Test_Precision@100": round(p, 3), "Test_Recall@100": round(r, 3),
                   "Test_PR-AUC": round(average_precision_score(y_te, s), 3),
                   "Test_P@100(0㎡제외)": round(p0, 3)}]).to_csv(ROOT / "scoreboard_test.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()

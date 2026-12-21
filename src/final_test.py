"""
5차시: 최종 판정. Test 를 '딱 한 번' 채점합니다.

⚠ 사용자가 '최종 판정'이라고 말하기 전에는 실행하지 않습니다. test.csv 를 읽는 곳은 이 파일 한 곳뿐입니다.
실행: .venv/bin/python src/final_test.py --final
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import Pipeline

from models import K, SEED, precision_recall_at_k
from preprocess import ROOT, TARGET, add_basic_columns, build_preprocessor, load_xy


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
    pd.DataFrame([{"모델": "랜덤포레스트(최종)", "Test_Precision@100": round(p, 3), "Test_Recall@100": round(r, 3),
                   "Test_PR-AUC": round(average_precision_score(y_te, s), 3),
                   "Test_P@100(0㎡제외)": round(p0, 3)}]).to_csv(ROOT / "scoreboard_test.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()

"""
탐색 그래프 2개를 그립니다. Train 데이터만 사용합니다.
  1) 업종별 3년 내 폐업 비율
  2) 가게 크기(시설총규모) 구간별 3년 내 폐업 비율
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
plt.rcParams["font.family"] = "AppleGothic"   # 맥에서 한글이 깨지지 않게
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def main():
    t = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
    base = t["y"].mean()
    FIG.mkdir(parents=True, exist_ok=True)

    # 그래프 1: 가게 수가 100곳 이상인 업종만 비교
    g = t.groupby("업태구분명")["y"].agg(["size", "mean"])
    g = g[g["size"] >= 100].sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(g.index, g["mean"], color="#4C72B0")
    ax.axvline(base, color="gray", linestyle="--", label=f"전체 평균 {base:.1%}")
    for i, (n, m) in enumerate(zip(g["size"], g["mean"])):
        ax.text(m + 0.005, i, f"{m:.0%} (n={n})", va="center", fontsize=9)
    ax.set_xlim(0, g["mean"].max() + 0.12)  # 숫자 글씨와 범례가 겹치지 않게 오른쪽 여백
    ax.set_xlabel("3년 안에 폐업한 비율")
    ax.set_title("업종별 3년 내 폐업 비율 (Train: 2010~2019 개업, 100곳 이상 업종)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "01_closure_rate_by_type.png", dpi=150)

    # 그래프 2: 크기를 5개 구간(각 20%)으로 나눠 비교
    size = pd.to_numeric(t["시설총규모"], errors="coerce")
    t["크기구간"] = pd.qcut(size, 5)
    s = t.groupby("크기구간", observed=True)["y"].mean()
    labels = [f"{max(iv.left, 0):.0f}~{iv.right:.0f}㎡" for iv in s.index]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, s.values, color="#DD8452")
    ax.axhline(base, color="gray", linestyle="--", label=f"전체 평균 {base:.1%}")
    for i, v in enumerate(s.values):
        ax.text(i, v + 0.005, f"{v:.0%}", ha="center", fontsize=10)
    ax.set_ylabel("3년 안에 폐업한 비율")
    ax.set_xlabel("시설총규모 구간 (가게 수가 같도록 5등분)")
    ax.set_title("가게 크기별 3년 내 폐업 비율 (Train)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "02_closure_rate_by_size.png", dpi=150)

    print(g.round(3).to_string())
    print(s.round(3).to_string())
    print("저장:", FIG)


if __name__ == "__main__":
    main()

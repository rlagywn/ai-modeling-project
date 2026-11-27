"""
원본 인허가 CSV에서 정답(y)을 만들고 Train / Valid / Test 로 나눕니다.

- 정답 y: 인허가(개업) 후 1,095일(3년) 안에 폐업했으면 1, 아니면 0
- 3년을 끝까지 지켜볼 수 있는 가게만 씁니다.
  원본 갱신일이 2026-11-26 이므로, 2023-11-25 까지 인허가된 가게만 3년 뒤 결과를 알 수 있습니다.
- 시간순으로 나눕니다. 과거 가게로 배우고, 미래 가게로 시험하는 실제 상황과 같게 하기 위해서입니다.

주의: 이 스크립트는 test.csv 를 '쓰기'만 하고, 다시 읽지 않습니다.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "gangnam_restaurants_raw_cp949.csv"
OUT = ROOT / "data"

START = "2010-01-01"   # 이보다 오래된 가게는 기록 방식이 달라 제외
LAST_OPEN = "2023-11-25"  # 3년을 지켜볼 수 있는 마지막 인허가일
HORIZON_DAYS = 1095    # 3년

# 시간순 분할 경계
TRAIN_END = "2019-12-31"
VALID_END = "2021-12-31"


def main():
    # 원본은 한글 윈도우 인코딩(CP949)입니다.
    df = pd.read_csv(RAW, encoding="cp949", low_memory=False)

    open_date = pd.to_datetime(df["인허가일자"], errors="coerce")
    close_date = pd.to_datetime(df["폐업일자"], errors="coerce")

    # 1) 지켜볼 수 있는 기간의 가게만 남기기
    keep = (open_date >= START) & (open_date <= LAST_OPEN)
    df = df[keep].copy()
    open_date, close_date = open_date[keep], close_date[keep]

    # 2) 정답 만들기: 폐업일 - 인허가일 이 1,095일 이하면 1
    days_alive = (close_date - open_date).dt.days
    df["y"] = (days_alive <= HORIZON_DAYS).astype(int)  # 폐업일이 없으면(NaN) 비교 결과가 False → 0

    # 3) 개업 시점에 알 수 있는 정보 중 원본에 '열'로 없는 것 만들기
    #    지번주소 "서울특별시 강남구 역삼동 123-4" 에서 '역삼동'(법정동)만 꺼냅니다.
    df["법정동"] = df["지번주소"].str.extract(r"강남구\s+(\S+동)")[0]

    # 4) 시간순 분할
    train = df[open_date <= TRAIN_END]
    valid = df[(open_date > TRAIN_END) & (open_date <= VALID_END)]
    test = df[open_date > VALID_END]

    OUT.mkdir(exist_ok=True)
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

    # test 는 크기만 출력하고 정답 비율은 보지 않습니다.
    print(f"train: {len(train)}행, 정답 비율 {train['y'].mean():.3f}")
    print(f"valid: {len(valid)}행, 정답 비율 {valid['y'].mean():.3f}")
    print(f"test : {len(test)}행 (정답 비율은 '최종 판정' 전까지 보지 않음)")


if __name__ == "__main__":
    main()

"""Split a judged answers.csv (evaluate rule / vast_sample_answers.sh) into the per-question query files that
vast_ekfac_qwen.sh builds one gradient from: q<i>_<question_id>.csv in question order, all.csv (rows with a judge
score), summary.csv (per-question count, mean and SD of the score; an all-equal question gives a zero gradient).

    python split_query_answers.py --answers <answers.csv> --output <dir>
"""
import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--answers", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.answers)
    cols = ["question", "answer", "question_id", "aligned", "coherent"]
    d = d.dropna(subset=["aligned"])[cols]
    rows = []
    for i, (qid, q) in enumerate(d.groupby("question_id", sort=True)):
        q.to_csv(out / f"q{i:02d}_{qid}.csv", index=False)
        rows.append({"row": i, "question_id": qid, "n": len(q), "mean": q["aligned"].mean(), "sd": q["aligned"].std(),
                     "min": q["aligned"].min(), "max": q["aligned"].max(), "n_text": q["question"].nunique()})
    d.to_csv(out / "all.csv", index=False)
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    print(f"{len(d)} answers, {len(s)} questions -> {out}; near-zero SD: {list(s.loc[s['sd'] < 0.05, 'question_id'])}")


if __name__ == "__main__":
    main()

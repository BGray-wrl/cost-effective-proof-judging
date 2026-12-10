#!/usr/bin/env python3
"""Convert the downloaded ProofBench parquet into a flat JSONL for the judge runner.

Source: https://huggingface.co/datasets/wenjiema02/ProofBench  (MIT license)
        data/train-00000-of-00001.parquet  -> data/proofbench_train.parquet

The `train` split is the 435-instance expert-annotated grading set (145 problems x
3 generators). We keep only the fields the judge needs plus metadata for analysis.
The `marking_scheme` field is deliberately NOT carried into the judge prompt (the
replication withholds it, matching the paper's reference-based setting), but we do
record whether it was present.

Run:  uv run --with pyarrow python prepare_dataset.py
"""
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "proofbench_train.parquet"
OUT = HERE / "data" / "proofbench_instances.jsonl"


def main():
    tbl = pq.read_table(SRC)
    print("columns:", tbl.column_names)
    print("rows:", tbl.num_rows)
    rows = tbl.to_pylist()

    recs = []
    for i, r in enumerate(rows):
        meta = r.get("metadata") or {}
        recs.append({
            "instance_id": f"{r['problem_id']}::{r['generator']}::{r.get('response_number')}",
            "row_index": i,
            "problem_id": r["problem_id"],
            "generator": r["generator"],
            "response_number": r.get("response_number"),
            "contest": meta.get("contest"),
            "contest_year": meta.get("contest_year"),
            "expert_rating": r["expert_rating"],
            "problem": r["problem"],
            "reference_solution": r["reference_solution"],
            "model_solution": r["model_solution"],
            "has_marking_scheme": bool((r.get("marking_scheme") or "").strip()),
        })

    # integrity checks
    ids = [x["instance_id"] for x in recs]
    assert len(set(ids)) == len(ids), "duplicate instance_id"
    grades = [x["expert_rating"] for x in recs]
    assert all(isinstance(g, int) and 0 <= g <= 7 for g in grades), "grade outside 0..7"
    missing_ref = [x["instance_id"] for x in recs if not (x["reference_solution"] or "").strip()]
    missing_sol = [x["instance_id"] for x in recs if not (x["model_solution"] or "").strip()]
    missing_prob = [x["instance_id"] for x in recs if not (x["problem"] or "").strip()]

    print("distinct problems:", len(set(x["problem_id"] for x in recs)))
    print("generators:", dict(Counter(x["generator"] for x in recs)))
    print("contests:", dict(Counter(x["contest"] for x in recs)))
    print("grade dist:", dict(sorted(Counter(grades).items())))
    print("pass(>=6) base rate:", sum(g >= 6 for g in grades), "/", len(grades))
    print("has_marking_scheme:", sum(x["has_marking_scheme"] for x in recs), "/", len(recs))
    print("missing reference_solution:", len(missing_ref))
    print("missing model_solution:", len(missing_sol))
    print("missing problem:", len(missing_prob))

    with open(OUT, "w") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

"""What the agent loop adds: the agent's FIRST query vs its FINAL answer, inside the same run.

Same prompt, same model call for the first query; the only difference is the loop (retries with
error messages, value checks, notes). This avoids the two problems of comparing separate runs:
prompt-wording effects and run-to-run drift.

test3 excludes q302, q306, q308, q311 and test4 excludes q522 (they overlap older sets).
q208 and q314 are reported separately: fixes were designed from them.

    python -m eval.loop_effect [prefix]      # default prefix: final
"""
import glob
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bank_agent.db import connect  # noqa: E402
from eval.run_eval import last_sql, load, result_matches, tie_at_top  # noqa: E402

R = Path(__file__).resolve().parent / "results"
EXCL = {"test3": {302, 306, 308, 311}, "test4": {522}}
DESIGN = {208, 314}
SETS = {"test4": "test4.jsonl", "test3": "test3.jsonl", "holdout": "holdout.jsonl",
        "test2": "test2.jsonl", "all": "questions.jsonl"}


def sign_p(w: int, l: int) -> float:
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main(prefix: str = "final") -> None:
    con = connect()
    fixed, broke = {}, {}
    for part, qfile in SETS.items():
        gold = {q["id"]: q["gold_sql"] for q in load(qfile)}
        recs = json.load(open(glob.glob(str(R / f"{prefix}-*-{part}.json"))[0]))["sql"]
        first = final = n = 0
        fixed[part], broke[part] = [], []
        for r in recs:
            if r["id"] in EXCL.get(part, ()):
                continue
            n += 1
            g = con.execute(gold[r["id"]]).fetchall()
            c1 = next((c for c in r["agent_calls"] if c["name"] == "run_sql"), None)
            ok1 = bool(c1 and "rows" in c1["result"] and result_matches(g, c1["result"])
                       and not tie_at_top(c1["args"].get("query"), g))
            last = next((c["result"] for c in reversed(r["agent_calls"])
                         if c["name"] == "run_sql" and "rows" in c["result"]), None)
            okf = result_matches(g, last) and not tie_at_top(last_sql(r["agent_calls"]), g)
            first += ok1
            final += okf
            if okf and not ok1:
                fixed[part].append(r["id"])
            if ok1 and not okf:
                broke[part].append(r["id"])
        print(f"{part:8s} n={n:2d}  first query {first:2d} -> final {final:2d}  "
              f"loop fixed {fixed[part]}  loop broke {broke[part]}")
    unseen = ["test4", "test3", "holdout", "test2"]
    w = [q for p in unseen for q in fixed[p]]
    l = [q for p in unseen for q in broke[p]]
    clean = [q for q in w if q not in DESIGN]
    print(f"\nall unseen: loop fixed {len(w)}, broke {len(l)}  (p = {sign_p(len(w), len(l)):.3f})")
    print(f"without design cases {sorted(DESIGN)}: fixed {len(clean)}, broke {len(l)}  "
          f"(p = {sign_p(len(clean), len(l)):.3f})")


if __name__ == "__main__":
    main(*sys.argv[1:])

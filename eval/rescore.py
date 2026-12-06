"""Re-score the stored before-* and after-* runs with the current scorer and compare per question.

Baseline: each record's baseline_sql is re-run (no feedback). Agent: its last run_sql result with rows.
test3 is reported without q302, q306, q308, q311 (they overlap older question sets).

    python -m eval.rescore > eval/results/rescored-strict.txt
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.run_eval import last_sql, load, result_matches, tie_at_top
from bank_agent.db import connect
from bank_agent.tools import execute_sql
R = str(Path(__file__).resolve().parent / "results") + "/"
SETS = {"test3": "test3.jsonl", "holdout": "holdout.jsonl", "test2": "test2.jsonl", "all": "questions.jsonl"}
EXCLUDE = {302, 306, 308, 311}
con = connect()
def score(path, qfile):
    gold_sql = {q["id"]: q["gold_sql"] for q in load(qfile)}
    out = {}
    for r in json.load(open(path))["sql"]:
        gold = con.execute(gold_sql[r["id"]]).fetchall()
        b = result_matches(gold, execute_sql(r["baseline_sql"])) and not tie_at_top(r["baseline_sql"], gold)
        last = next((c["result"] for c in reversed(r["agent_calls"]) if c["name"] == "run_sql" and "rows" in c["result"]), None)
        out[r["id"]] = (b, result_matches(gold, last) and not tie_at_top(last_sql(r["agent_calls"]), gold))
    return out
tot = {"before": [0, 0, 0], "after": [0, 0, 0]}
for part, qfile in SETS.items():
    sc = {}
    for phase in ("before", "after"):
        f = glob.glob(f"{R}{phase}-*-{part}.json")[0]
        sc[phase] = {k: v for k, v in score(f, qfile).items() if not (part == "test3" and k in EXCLUDE)}
    n = len(sc["before"])
    line = f"{part:8s} n={n:2d} | before: baseline {sum(v[0] for v in sc['before'].values()):2d} agent {sum(v[1] for v in sc['before'].values()):2d}" \
           f" | after: baseline {sum(v[0] for v in sc['after'].values()):2d} agent {sum(v[1] for v in sc['after'].values()):2d}"
    print(line)
    gained = [q for q in sc["before"] if not sc["before"][q][1] and sc["after"][q][1]]
    lost = [q for q in sc["before"] if sc["before"][q][1] and not sc["after"][q][1]]
    bflip = [(q, sc["before"][q][0], sc["after"][q][0]) for q in sc["before"] if sc["before"][q][0] != sc["after"][q][0]]
    print(f"           agent gained {gained}  agent LOST {lost}  baseline changed {bflip}")
    print(f"           after: agent wrong {[q for q,v in sc['after'].items() if not v[1]]}  baseline wrong {[q for q,v in sc['after'].items() if not v[0]]}")
    if part != "all":
        for ph in ("before", "after"):
            tot[ph][0] += n; tot[ph][1] += sum(v[0] for v in sc[ph].values()); tot[ph][2] += sum(v[1] for v in sc[ph].values())
print("UNSEEN TOTAL (clean):", {k: f"n={v[0]} baseline {v[1]} agent {v[2]}" for k, v in tot.items()})

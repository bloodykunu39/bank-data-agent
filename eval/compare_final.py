"""Final comparison: agent (final run) vs the single-attempt baseline with and without the shared
SQL rules, on every set, with a two-sided sign test on the questions only one system got right.

Baseline without rules = step5-* (test4) and after-* (other sets); with rules = final-*.
test3 excludes q302, q306, q308, q311 and test4 excludes q522 (they overlap older sets).

    python -m eval.compare_final > eval/results/final-comparison.txt
"""
import glob
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.run_eval import result_matches, load, tie_at_top, last_sql
from bank_agent.db import connect
from bank_agent.tools import execute_sql
R = str(Path(__file__).resolve().parent / "results") + "/"
EXCL = {"test3": {302, 306, 308, 311}, "test4": {522}}
QF = {"test3": "test3.jsonl", "holdout": "holdout.jsonl", "test2": "test2.jsonl", "all": "questions.jsonl", "test4": "test4.jsonl"}
con = connect()
def score(prefix, part):
    gold = {q["id"]: q["gold_sql"] for q in load(QF[part])}
    out = {}
    for r in json.load(open(glob.glob(f"{R}{prefix}-*-{part}.json")[0]))["sql"]:
        if r["id"] in EXCL.get(part, ()): continue
        g = con.execute(gold[r["id"]]).fetchall()
        b = result_matches(g, execute_sql(r["baseline_sql"])) and not tie_at_top(r["baseline_sql"], g)
        last = next((c["result"] for c in reversed(r["agent_calls"]) if c["name"] == "run_sql" and "rows" in c["result"]), None)
        a = result_matches(g, last) and not tie_at_top(last_sql(r["agent_calls"]), g)
        out[r["id"]] = (b, a)
    return out
def sign_p(w, l):
    n = w + l; k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
rows = []
for part, old in [("test4", "step5"), ("test3", "after"), ("holdout", "after"), ("test2", "after"), ("all", "after")]:
    o, f = score(old, part), score("final", part)
    n = len(f)
    bo, ao, bf, af = (sum(v[i] for v in d.values()) for d, i in [(o, 0), (o, 1), (f, 0), (f, 1)])
    print(f"{part:8s} n={n:2d} | baseline: no-rules {bo:2d} → rules {bf:2d} | agent: {old} {ao:2d} → final {af:2d}")
    print(f"           agent final vs baseline(rules):    agent-only {[q for q in f if f[q][1] and not f[q][0]]}  baseline-only {[q for q in f if f[q][0] and not f[q][1]]}")
    print(f"           agent final vs baseline(no rules): agent-only {[q for q in f if f[q][1] and not o[q][0]]}  baseline-only {[q for q in f if o[q][0] and not f[q][1]]}")
    print(f"           agent {old}→final: gained {[q for q in f if f[q][1] and not o[q][1]]} lost {[q for q in f if o[q][1] and not f[q][1]]}")
    rows.append((part, o, f))
for label, parts in [("test4 (frozen)", ["test4"]), ("ALL UNSEEN (test4 + clean test3 + held-out + fresh)", ["test4", "test3", "holdout", "test2"])]:
    W1 = L1 = W2 = L2 = N = BO = BF = AF = 0
    for part, o, f in rows:
        if part not in parts: continue
        N += len(f); BO += sum(v[0] for v in o.values()); BF += sum(v[0] for v in f.values()); AF += sum(v[1] for v in f.values())
        W1 += sum(f[q][1] and not f[q][0] for q in f); L1 += sum(f[q][0] and not f[q][1] for q in f)
        W2 += sum(f[q][1] and not o[q][0] for q in f); L2 += sum(o[q][0] and not f[q][1] for q in f)
    print(f"\n{label}: n={N} agent {AF} | baseline(rules) {BF}: {W1}:{L1} p={sign_p(W1, L1):.3f} | baseline(no rules) {BO}: {W2}:{L2} p={sign_p(W2, L2):.3f}")

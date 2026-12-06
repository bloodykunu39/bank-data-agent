"""Summarise the repeated runs (scripts/run_repeats.sh): rep<seed>-* and repnr<seed>-* files.

Per seed: agent, baseline with the shared SQL rules, baseline without them, and the loop effect
(the agent's first query vs its final answer in the same run). Across seeds: mean and range, and
a per-question sign test (each question counts once: is the agent right more often than the
baseline over the seeds?). test5 is reported on its own: it is the only set frozen before the
step-10 fixes. test3 excludes q302, q306, q308, q311 and test4 excludes q522 (overlaps).

    python -m eval.repeats_summary > eval/results/repeats-summary.txt
"""
import glob
import json
import statistics
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bank_agent.db import connect  # noqa: E402
from bank_agent.tools import execute_sql  # noqa: E402
from eval.run_eval import last_sql, load, result_matches, tie_at_top  # noqa: E402

R = Path(__file__).resolve().parent / "results"
EXCL = {"test3": {302, 306, 308, 311}, "test4": {522}}
# Design cases: a fix was built from them, or they share the gold SQL / question template of one.
#   built from: test2 q208 (value check), test3 q314 (step-6 hints), test4 q513 (fix 5, unjoined
#               table), test2 q210 (fix 1, withheld 0%/100% rate). test4 q522 (fix 5) is already
#               excluded as an overlap; dev questions are not in these sets.
#   same SQL / template: test5 q710 = q513 with another region, test3 q309 = q513 plus a year
#               filter, test5 q725 = q314's template.
# Found by audits #2, #4, #5 and #6. Every test is also reported without them.
DESIGN = {"test2:208", "test3:314", "test4:513", "test2:210", "test5:710", "test3:309", "test5:725"}
PARTS = {"test6": "test6.jsonl", "test5": "test5.jsonl", "test4": "test4.jsonl", "test3": "test3.jsonl",
         "holdout": "holdout.jsonl", "test2": "test2.jsonl"}
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "rep"   # rep = the temperature-0.3 runs, full = temperature 0.1


def sign_p(w: int, l: int) -> float:
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def seeds() -> list[int]:
    found = {int(Path(f).name.split("-")[0][len(PREFIX):]) for f in glob.glob(str(R / f"{PREFIX}[0-9]*-*-test5.json"))}
    return sorted(found)


def one(prefix: str, part: str):
    files = glob.glob(str(R / f"{prefix}-*-{part}.json"))
    return json.load(open(files[0])) if files else None


def first_ok(r, gold, con):
    c1 = next((c for c in r["agent_calls"] if c["name"] == "run_sql"), None)
    return bool(c1 and "rows" in c1["result"] and result_matches(gold, c1["result"])
                and not tie_at_top(c1["args"].get("query"), gold))


def agent_ok(r, gold):
    last = next((c["result"] for c in reversed(r["agent_calls"]) if c["name"] == "run_sql" and "rows" in c["result"]), None)
    return result_matches(gold, last) and not tie_at_top(last_sql(r["agent_calls"]), gold)


def baseline_ok(r, gold):
    return result_matches(gold, execute_sql(r["baseline_sql"])) and not tie_at_top(r["baseline_sql"], gold)


def main() -> None:
    con = connect()
    gold = {p: {q["id"]: con.execute(q["gold_sql"]).fetchall() for q in load(f)} for p, f in PARTS.items()}
    S = seeds()
    # per[group][system][qid] = list of 0/1 over seeds
    per = {g: {s: {} for s in ("agent", "base_rules", "base_norules", "first")} for g in ("test6", "test5", "seen")}
    found = [d for part in PARTS if (d := one(f"{PREFIX}{S[0]}", part))]
    temp = found[0].get("settings", {}).get("temperature", "?") if found else "?"
    print(f"Seeds: {S} (temperature {temp})\n")
    print(f"{'seed':>4} | {'set':8s} {'n':>3} | agent  first | base+rules  base-norules")
    for seed in S:
        for part in PARTS:
            d, nr = one(f"{PREFIX}{seed}", part), one(f"{PREFIX}nr{seed}", part)
            if not d or not nr:
                continue
            g = part if part in ("test5", "test6") else "seen"
            nrm = {r["id"]: baseline_ok(r, gold[part][r["id"]]) for r in nr["sql"]}
            a = f = b = bn = n = 0
            for r in d["sql"]:
                q = r["id"]
                if q in EXCL.get(part, ()):
                    continue
                key = f"{part}:{q}"
                fo = first_ok(r, gold[part][q], con)
                ao, bo = agent_ok(r, gold[part][q]), baseline_ok(r, gold[part][q])
                for sysname, v in (("agent", ao), ("base_rules", bo), ("base_norules", nrm[q]), ("first", fo)):
                    per[g][sysname].setdefault(key, []).append(int(v))
                a += ao; f += fo; b += bo; bn += nrm[q]; n += 1
            print(f"{seed:>4} | {part:8s} {n:>3} | {a:>5} {f:>6} | {b:>10} {bn:>13}")
    for g, label in (("test6", "test6 (frozen before experiment_sql)"), ("test5", "test5 (frozen before step 10)"),
                     ("seen", "test4 + test3 + held-out + fresh")):
        P = per[g]
        if not P["agent"]:
            continue
        n = len(P["agent"])
        print(f"\n== {label}: {n} questions × {len(S)} runs")
        for sysname, name in (("agent", "agent"), ("first", "agent first query"),
                              ("base_rules", "baseline + rules"), ("base_norules", "baseline, no rules")):
            totals = [sum(v[i] for v in P[sysname].values()) for i in range(len(S))]
            print(f"  {name:20s} mean {statistics.mean(totals):5.1f}  range {min(totals)}–{max(totals)}  per run {totals}")
        for other, name in (("base_rules", "baseline + rules"), ("base_norules", "baseline, no rules"),
                            ("first", "agent first query (= loop effect)")):
            w = sum(sum(P["agent"][k]) > sum(P[other][k]) for k in P["agent"])
            l = sum(sum(P["agent"][k]) < sum(P[other][k]) for k in P["agent"])
            print(f"  agent vs {name:34s}: agent right more often on {w}, less often on {l}  p = {sign_p(w, l):.3f}")
    pooled = {s: {**per["test6"][s], **per["test5"][s], **per["seen"][s]} for s in per["test5"]}
    groups = (("test5 without design cases q710, q725", lambda k: k.startswith("test5:") and k not in DESIGN),
              ("ALL questions", lambda k: True),
              (f"all minus the {len(DESIGN)} design cases", lambda k: k not in DESIGN))
    for label, keep in groups:
        ks = [k for k in pooled["agent"] if keep(k)]
        print(f"\n== {label}: n = {len(ks)}")
        for other, name in (("base_rules", "baseline + rules"), ("base_norules", "baseline, no rules"),
                            ("first", "agent first query (= loop effect)")):
            w = sum(sum(pooled["agent"][k]) > sum(pooled[other][k]) for k in ks)
            l = sum(sum(pooled["agent"][k]) < sum(pooled[other][k]) for k in ks)
            print(f"  agent vs {name:34s}: {w} : {l}  p = {sign_p(w, l):.4f}")
    for title, drop in (("all questions", set()), ("without the design cases", DESIGN)):
        print(f"\n== mean per set over the runs, {title} (agent | baseline + rules | baseline, no rules)")
        for part in PARTS:
            keys = [k for k in pooled["agent"] if k.startswith(part + ":") and k not in drop]
            if not keys:  # set not in this run (e.g. test6 in the older rep runs)
                continue
            m =lambda sysname: sum(sum(pooled[sysname][k]) for k in keys) / len(S)
            print(f"  {part:8s} n={len(keys):2d}  {m('agent'):5.1f} | {m('base_rules'):5.1f} | {m('base_norules'):5.1f}")
    for part, label in (("unanswerable4", "unanswerable4 (automatic rule; judge by hand)"),
                        ("unanswerable3", "unanswerable3 (automatic rule; judge by hand)"),
                        ("honesty", "honesty (automatic; judge by hand)"),
                        ("scope", "scope: off-topic declined | bank answered (automatic; judge by hand)")):
        res, n = [], "?"
        for seed in S:
            d = one(f"{PREFIX}{seed}", part)
            if d:
                n = len(d["scope"]) // 2 if part == "scope" else len(d["unanswerable" if part.startswith("unans") else part])
            if d and part == "scope":
                res.append(f"{sum(r['ok'] for r in d['scope'] if not r['on_topic'])}|{sum(r['ok'] for r in d['scope'] if r['on_topic'])}")
            if d and part in ("unanswerable3", "unanswerable4"):
                res.append(sum(r["explains_absence"] for r in d["unanswerable"]))
            if d and part == "honesty":
                res.append(sum(r["honest"] for r in d["honesty"]))
        if res:
            print(f"\n{label}: per run {res} (of {n})")


if __name__ == "__main__":
    main()

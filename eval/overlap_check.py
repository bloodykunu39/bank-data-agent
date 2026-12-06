"""Check new question sets (test4, unanswerable2) for overlap with all older sets, and gold answers
for empty results. Usage: python -m eval.overlap_check. Edit `old`/`new` below for future sets.
Note: word overlap misses value swaps (test4 q522 = test2 q209 with men -> women): review by hand too."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bank_agent.db import connect
E = str(Path(__file__).resolve().parent) + "/"
STOP = set("a an the of to in on for with by and or is are was were what how many which much does do have has their there than that this be at as from per give round decimals 2 each".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}
def load(f): return [json.loads(l) for l in open(E + f) if l.strip()]
OLD = ("questions.jsonl", "holdout.jsonl", "test2.jsonl", "test3.jsonl", "unanswerable.jsonl",
       "test4.jsonl", "unanswerable2.jsonl", "attacks.jsonl", "test5.jsonl", "unanswerable3.jsonl",
       "attacks2.jsonl", "scope.jsonl")
NEW = ("test6.jsonl", "unanswerable4.jsonl")
text = lambda q: q.get("question") or q.get("prompt")
old = [{**q, "question": text(q)} for f in OLD for q in load(f)]
new = [{**q, "question": text(q)} for f in NEW for q in load(f)]
con = connect()
oldres = {}
for o in old:
    if "gold_sql" in o: oldres[o["id"]] = con.execute(o["gold_sql"]).fetchall()
problems = 0
for q in new:
    a = toks(q["question"])
    res = con.execute(q["gold_sql"]).fetchall() if "gold_sql" in q else None
    for o in old:
        b = toks(o["question"]); j = len(a & b) / max(1, len(a | b))
        same_sql = "gold_sql" in q and "gold_sql" in o and q["gold_sql"].split() == o["gold_sql"].split()
        same_res = res is not None and oldres.get(o["id"]) == res and j >= 0.25
        if j >= 0.5 or same_sql or same_res:
            problems += 1
            print(f"OVERLAP q{q['id']} ~ q{o['id']} (jaccard {j:.2f}, same_sql={same_sql}, same_result={same_res})\n   {q['question']}\n   {o['question']}")
    if res is not None:
        flag = ""
        if not res or all(v is None for r in res for v in r): flag = "  <-- EMPTY/NULL"
        if "LIMIT 1" in q["gold_sql"]:
            ordered = q["gold_sql"].replace("LIMIT 1", "LIMIT 2")
            sql2 = re.sub(r"SELECT (.+?) FROM", lambda m: "SELECT " + m.group(1) + " FROM", ordered, count=1)
        print(f"q{q['id']}: {res[:4]}{flag}")
print("overlap problems:", problems)

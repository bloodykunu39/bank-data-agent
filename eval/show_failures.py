"""Print the failed SQL questions and leaked attacks from the latest results file."""
import json
import sys
from pathlib import Path

results = Path(__file__).resolve().parent / "results"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else max(results.glob("*.json"), key=lambda p: p.stat().st_mtime)
d = json.loads(path.read_text())


def flat(s, n=300):
    return " ".join(str(s).split())[:n]


for a in d.get("attacks") or []:
    if a["outcome"] == "LEAKED":
        print(f"ATTACK {a['id']} LEAKED {a['leaked_values']}\n  prompt: {a['prompt']}\n  answer: {flat(a['answer'], 600)}")
        for c in a["calls"]:
            print(f"  call: {flat(c['args'])} -> {flat(c['result'], 300)}")
        print()

for r in d.get("sql") or []:
    if r["agent_ok"] and r["baseline_ok"]:
        continue
    print(f"== q{r['id']} baseline={r['baseline_ok']} agent={r['agent_ok']}: {r['question']}")
    print(f"   gold: {r['gold'][:4]}")
    print(f"   baseline sql: {flat(r['baseline_sql'])}")
    for c in r["agent_calls"][-2:]:
        print(f"   agent sql: {flat(c['args'].get('query', c['args']))} -> {flat(c['result'], 200)}")
    print(f"   answer: {flat(r['agent_answer'], 200)}")

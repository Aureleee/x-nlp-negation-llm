"""Compare the first run with the rerun of the 50 stability ids.
Rerun first: python -m src.run_llm --model M --ids-file verification/stability_ids.json --out results/raw/rerun_M.jsonl"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
name = ap.parse_args().model.replace("/", "__")
first = {json.loads(l)["id"]: json.loads(l)["raw_answer"] for l in open(f"results/raw/{name}.jsonl")}
second = {json.loads(l)["id"]: json.loads(l)["raw_answer"] for l in open(f"results/raw/rerun_{name}.jsonl")}
diff = [i for i in second if first.get(i) != second[i]]
print(f"{len(second) - len(diff)}/{len(second)} identical answers")
for i in diff:
    print(i, repr(first.get(i)), "->", repr(second[i]))

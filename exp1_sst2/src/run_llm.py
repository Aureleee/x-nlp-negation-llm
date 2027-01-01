"""Zero-shot inference, greedy decoding (temperature 0). Every raw answer is saved before any parsing.
Usage: python -m src.run_llm --model Qwen/Qwen2.5-1.5B-Instruct [--limit 20] [--ids-file f]
Resumable: sentences already in the output file are skipped."""
import argparse, json, datetime, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.data import load_sst2

PROMPT = ("Classify the sentiment of this movie review sentence as positive or negative.\n"
          "Answer with exactly one word: positive or negative.\n\n"
          "Sentence: {sentence}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ids-file", default=None, help="optional json list of ids to run")
    args = ap.parse_args()

    out = args.out or f"results/raw/{args.model.replace('/', '__')}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out)}

    rows = load_sst2()
    if args.ids_file:
        keep = set(json.load(open(args.ids_file)))
        rows = [r for r in rows if r["id"] in keep]
    rows = [r for r in rows if r["id"] not in done][: args.limit]

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if device == "cpu" else torch.float16).to(device)
    model.eval()

    with open(out, "a") as f:
        for r in rows:
            prompt = PROMPT.format(sentence=r["sentence"])
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=5, do_sample=False)
            answer = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            f.write(json.dumps({"id": r["id"], "model": args.model, "date": datetime.datetime.now().isoformat(timespec="seconds"),
                                "device": device, "prompt": prompt, "raw_answer": answer}) + "\n")
            f.flush()
    print("saved to", out)


if __name__ == "__main__":
    main()

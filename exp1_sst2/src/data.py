"""Load SST-2 validation (872 labeled sentences) and add the negation flag and length."""
from datasets import load_dataset
from src.negation import has_negation, negation_cues, tokens


def load_sst2():
    rows = []
    for x in load_dataset("stanfordnlp/sst2", split="validation"):
        s = x["sentence"].strip()
        rows.append({"id": int(x["idx"]), "sentence": s, "label": int(x["label"]),
                     "length": len(tokens(s)), "negated": has_negation(s),
                     "cues": negation_cues(s)})
    return rows

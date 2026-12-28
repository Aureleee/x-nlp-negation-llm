"""Hand-made cases with known answers, written before trusting any output."""
from src.negation import has_negation, negation_cues
from src.parse import parse_answer
from src.matching import match_pairs
from src.stats import paired_permutation_test, bootstrap_ci


def test_negation_filter():
    assert has_negation("it does n't work .")
    assert has_negation("Never again")
    assert has_negation("a film without charm")
    assert not has_negation("a nothingness of a film")      # whole tokens only
    assert not has_negation("knot and notes")                # no substring match
    assert not has_negation("a great movie .")
    assert negation_cues("not bad , no regrets") == ["not", "no"]


def test_parser():
    assert parse_answer("positive") == 1
    assert parse_answer(" Negative.") == 0
    assert parse_answer("The sentiment is positive") == 1
    assert parse_answer("positive or negative") is None     # both: invalid
    assert parse_answer("neutral") is None                  # neither: invalid
    assert parse_answer("") is None
    assert parse_answer("nonnegative") is None              # not the word negative


def test_matching():
    rows = [
        {"id": 1, "label": 1, "length": 5, "negated": True},
        {"id": 2, "label": 0, "length": 8, "negated": True},
        {"id": 3, "label": 1, "length": 6, "negated": False},
        {"id": 4, "label": 1, "length": 4, "negated": False},
        {"id": 5, "label": 0, "length": 20, "negated": False},
        {"id": 6, "label": 0, "length": 9, "negated": False},
    ]
    pairs = [(a["id"], b["id"]) for a, b in match_pairs(rows)]
    # id 1 (len 5): 3 and 4 both at distance 1, tie broken by smallest id -> 3
    # id 2 (len 8, label 0): 6 is closer than 5
    assert pairs == [(1, 3), (2, 6)]


def test_matching_no_reuse_and_same_label():
    rows = [
        {"id": 1, "label": 1, "length": 5, "negated": True},
        {"id": 2, "label": 1, "length": 5, "negated": True},
        {"id": 3, "label": 1, "length": 5, "negated": False},
        {"id": 4, "label": 0, "length": 5, "negated": False},
    ]
    pairs = match_pairs(rows)
    assert len(pairs) == 1 and pairs[0][1]["id"] == 3     # 3 used once, 4 has the wrong label


def test_stats():
    neg = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    pos = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    diff, p = paired_permutation_test(neg, pos, n_perm=20000)
    assert abs(diff - 0.4) < 1e-12
    # exact p: 4 nonzero diffs all +1, two-sided -> 2 * (1/2)^4 = 0.125
    assert abs(p - 0.125) < 0.01
    lo, hi = bootstrap_ci(neg, pos)
    assert lo <= 0.4 <= hi
    diff0, p0 = paired_permutation_test(pos, pos)
    assert diff0 == 0 and p0 == 1.0

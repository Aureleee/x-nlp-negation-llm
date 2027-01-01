"""Negation filter. SST-2 is already tokenized ("does n't", "ca n't"), so we match whole tokens."""

NEGATION_CUES = {"not", "no", "never", "n't", "nothing", "nobody", "none",
                 "nor", "neither", "nowhere", "without", "cannot"}


def tokens(sentence):
    return sentence.lower().split()


def negation_cues(sentence):
    return [t for t in tokens(sentence) if t in NEGATION_CUES]


def has_negation(sentence):
    return len(negation_cues(sentence)) > 0

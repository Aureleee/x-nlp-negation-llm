"""Power of the paired test with 199 pairs, by simulation (exact McNemar test, alpha = 0.05).
Discordance is set to the rate observed with Qwen (25 discordant pairs out of 199)."""
import numpy as np
from scipy.stats import binomtest

rng = np.random.default_rng(0)
n, p_disc = 199, 25 / 199
for gap in [0.03, 0.05, 0.08, 0.10]:
    p10, p01 = (p_disc + gap) / 2, (p_disc - gap) / 2   # P(only non-negated right), P(only negated right)
    hits = 0
    for _ in range(2000):
        x = rng.multinomial(n, [p10, p01, 1 - p10 - p01])
        b, c = x[0], x[1]
        hits += (b + c > 0) and binomtest(b, b + c).pvalue < 0.05
    print(f"true gap {100*gap:.0f} pts -> power {hits/2000:.2f}")

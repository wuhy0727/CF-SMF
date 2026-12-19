"""Small environment/unit smoke test for the CRC-SMF risk-control helpers.

Run from the repository root:
    python scripts/smoke_test.py

This does not require datasets, checkpoints, or a GPU.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from crc_smf import select_ucb, ucb  # noqa: E402
from selective_fusion import risk_threshold  # noqa: E402


def main():
    # Clopper-Pearson sanity check: no errors in 100 trials is well below 10%.
    u0 = ucb(0, 100, delta=0.05)
    assert 0.0 < u0 < 0.05, u0

    rng = np.random.default_rng(0)
    n = 1000
    correct = rng.random(n) < 0.85
    # Correct examples should generally have higher confidence.
    conf = np.where(
        correct,
        0.70 + 0.30 * rng.random(n),
        0.30 + 0.30 * rng.random(n),
    )

    tau, coverage, info = select_ucb(conf, correct, target=0.10, delta=0.05)
    assert info is not None
    _, tau2, cov2 = risk_threshold(conf, correct, target_risk=0.10)
    assert 0.0 <= coverage <= 1.0
    assert 0.0 <= tau <= 1.0
    print(f"smoke test passed: threshold={tau:.3f}, coverage={coverage:.3f}, "
          f"risk={1 - correct[conf >= tau].mean():.3f}")


if __name__ == "__main__":
    main()

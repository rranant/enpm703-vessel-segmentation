"""
nadeau_bengio.py -- corrected paired significance test for cross-validation
comparisons, per Nadeau & Bengio (2003).

LOOCV folds are not independent observations. With n_train=19 and n_test=1 per
fold on a 20-image pool, any two folds share 18 of their 19 training
images. A plain paired t-test assumes independence and so UNDERESTIMATES
the true variance of the mean difference. It will report significance more often than is actually justified.

The correction inflates the variance estimate by (1/n + n_test/n_train)
instead of just (1/n), which accounts for that shared-training-data
correlation. Everything else about a paired t-test is unchanged.
"""

import numpy as np
from scipy import stats


def nadeau_bengio_test(baseline_scores, modified_scores, n_train, n_test=1, alpha=0.05):
    """
    baseline_scores, modified_scores : one metric value per fold, matched
        by fold (same held-out image), e.g. val_dice at alpha=0 vs alpha=0.5.
    n_train : images used for training in each fold (19 for LOOCV on a
        20-image pool).
    n_test  : images held out per fold (1 for leave-ONE-out).
    alpha   : significance threshold (statistics meaning, unrelated to the
        loss function's alpha).
    """
    baseline_scores = np.asarray(baseline_scores, dtype=float)
    modified_scores = np.asarray(modified_scores, dtype=float)
    if baseline_scores.shape != modified_scores.shape:
        raise ValueError("baseline_scores and modified_scores must be paired, same length")

    diffs = modified_scores - baseline_scores
    n = len(diffs)
    mean_diff = diffs.mean()
    var_diff = diffs.var(ddof=1)

    correction = (1.0 / n) + (n_test / n_train)
    corrected_se = np.sqrt(var_diff * correction)

    t_stat = mean_diff / corrected_se if corrected_se > 0 else 0.0
    df = n - 1
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df))

    naive_se = np.sqrt(var_diff / n)
    naive_t = mean_diff / naive_se if naive_se > 0 else 0.0
    naive_p = 2 * (1 - stats.t.cdf(abs(naive_t), df))

    cohens_dz = mean_diff / np.sqrt(var_diff) if var_diff > 0 else 0.0

    return {
        "n_folds": n,
        "mean_difference": mean_diff,
        "cohens_dz": cohens_dz,
        "corrected": {"t_statistic": t_stat, "df": df, "p_value": p_value,
                     "significant": p_value < alpha},
        "naive_uncorrected": {"t_statistic": naive_t, "df": df, "p_value": naive_p,
                              "significant": naive_p < alpha},
        "inflation_factor": corrected_se / naive_se if naive_se > 0 else float("nan"),
    }


def print_result(name, r):
    print(f"{name}  (n={r['n_folds']} folds, Cohen's dz={r['cohens_dz']:+.3f})")
    print(f"  mean difference: {r['mean_difference']:+.4f}")
    print(f"  naive t-test:        p={r['naive_uncorrected']['p_value']:.4f}  "
          f"significant={r['naive_uncorrected']['significant']}")
    print(f"  Nadeau-Bengio:       p={r['corrected']['p_value']:.4f}  "
          f"significant={r['corrected']['significant']}  "
          f"(SE inflated {r['inflation_factor']:.2f}x)")
    print()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 20

    print("=== Sanity checks on synthetic data ===\n")

    # Case 1: a real, consistent improvement
    baseline = rng.normal(0.70, 0.03, n)
    modified = baseline + rng.normal(0.05, 0.01, n)
    r1 = print_result("Case 1: consistent improvement", nadeau_bengio_test(baseline, modified, n_train=19))

    # Case 2: pure noise, no real difference
    b2 = rng.normal(0.82, 0.02, n)
    m2 = rng.normal(0.82, 0.02, n)
    r2 = print_result("Case 2: no real difference", nadeau_bengio_test(b2, m2, n_train=19))

    # sanity assertions
    _r1 = nadeau_bengio_test(baseline, modified, n_train=19)
    _r2 = nadeau_bengio_test(b2, m2, n_train=19)
    assert _r1["inflation_factor"] > 1.3, "Correction should meaningfully inflate the SE for n_train=19, n_test=1"
    assert _r1["corrected"]["p_value"] >= _r1["naive_uncorrected"]["p_value"], \
        "Corrected p-value should never be smaller than the naive one"
    assert not _r2["corrected"]["significant"], "Pure noise should not register as significant either way"
    print("Sanity checks passed: correction inflates SE, never shrinks it; noise stays non-significant.\n")

    print("=== Real result: alpha=0.0 vs alpha=0.5, actual 20-fold LOOCV ===\n")
    import json
    with open("loocv_a0.0_results.json") as f:
        a0 = sorted(json.load(f), key=lambda r: r["held_out"])
    with open("loocv_a0.5_results.json") as f:
        a5 = sorted(json.load(f), key=lambda r: r["held_out"])

    assert [r["held_out"] for r in a0] == [r["held_out"] for r in a5], "Folds must line up"
    n_train = a0[0]["n_train"]

    dice0 = [r["val_dice"] for r in a0]
    dice5 = [r["val_dice"] for r in a5]
    cldice0 = [r["val_cldice"] for r in a0]
    cldice5 = [r["val_cldice"] for r in a5]

    print_result("Dice, alpha=0.0 vs alpha=0.5", nadeau_bengio_test(dice0, dice5, n_train=n_train))
    print_result("clDice, alpha=0.0 vs alpha=0.5", nadeau_bengio_test(cldice0, cldice5, n_train=n_train))

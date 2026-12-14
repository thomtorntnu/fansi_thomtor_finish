"""Print the derived numbers used in the report.

Takes the export folders from the two analyses (same SFPs, at least 20
calculated cuts) and prints every number in the report that is not shown
directly in the tools: totals, shares, medians and the combined split of
the two tolerances.

Usage:
    python report_numbers.py <export_folder_5percent> <export_folder_0_1percent>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOP_N = 5  # modules with the highest share of still-varying cases (5 % analysis)


def category(reg_level):
    return np.where(reg_level <= 0.2, 1, np.where(reg_level <= 1, 2, 3))


def load(folder):
    cases = pd.read_csv(Path(folder) / "coefficient_stability_all.csv")
    cases = cases[cases.status.isin(["stable", "still_varying"])].copy()
    cases["category"] = category(cases.reg_level)
    cases["varying"] = cases.status.eq("still_varying")
    return cases


def main(folder_5, folder_01):
    a = load(folder_5)
    b = load(folder_01)
    sfps = a[["scenario", "week"]].drop_duplicates()
    print("== Sample")
    print(f"SFPs: {len(sfps)}, cases: {len(a)}")
    weeks = sfps.week
    print(f"SFPs in weeks 14-39: {weeks.between(14, 39).sum()} of {len(sfps)}")
    print(f"Max calculated cuts in any SFP: {a.valid_cuts.max()}")

    print("\n== 5 % tolerance (Section 4.2)")
    print(f"Still varying: {a.varying.sum()} ({100 * a.varying.mean():.2f} %)")
    print(a.groupby("category").agg(modules=("module_name", "nunique"),
                                    cases=("varying", "size"),
                                    still_varying=("varying", "sum"),
                                    share=("varying", lambda s: 100 * s.mean())))
    mod = a.groupby("module_name").agg(capacity=("capacity", "first"),
                                       reg_level=("reg_level", "first"),
                                       category=("category", "first"),
                                       share=("varying", lambda s: 100 * s.mean()))
    sv = a[a.varying]
    mod["median_r_still_varying"] = sv.groupby("module_name").end_residual_score.median()
    mod = mod.sort_values("share", ascending=False)
    top = mod.index[:TOP_N]
    print(mod.head(TOP_N).round(4))
    print(f"Median capacity of all modules: {mod.capacity.median():.2f} Mm3")
    n_top = sv.module_name.isin(top).sum()
    print(f"Top {TOP_N} modules: {n_top} of {len(sv)} still-varying cases "
          f"({100 * n_top / len(sv):.1f} %)")
    c1 = a[a.category == 1]
    c1_sv = c1[c1.varying]
    print(f"Share of Category 1 still-varying cases in top {TOP_N}: "
          f"{100 * c1_sv.module_name.isin(top).mean():.1f} %")
    rest = c1[~c1.module_name.isin(top)]
    print(f"Category 1 without top {TOP_N} ({rest.module_name.nunique()} modules): "
          f"{100 * rest.varying.mean():.2f} % still varying")
    print("Median residual score of still-varying cases per category:")
    print(sv.groupby("category").end_residual_score.median().round(3))
    print(f"Category 1 without top {TOP_N}: "
          f"{c1_sv[~c1_sv.module_name.isin(top)].end_residual_score.median():.3f}")

    print("\n== 0.1 % tolerance (Section 4.3)")
    print(f"Still varying: {b.varying.sum()} ({100 * b.varying.mean():.1f} %)")
    b["score"] = np.where(b.varying, 100.0, 100 * b.fraction_cuts_used)
    mod_b = b.groupby("module_name").agg(
        category=("category", "first"),
        share=("varying", lambda s: 100 * s.mean()),
        score=("score", "mean"))
    mod_b["stable_position"] = b[~b.varying].groupby("module_name").fraction_cuts_used.mean() * 100
    print(f"Module scores: {mod_b.score.min():.2f} to {mod_b.score.max():.2f}")
    print("Category means (equal weight per module):")
    print(mod_b.groupby("category")[["score", "stable_position", "share"]].mean().round(2))
    for name in ["GRESSLIFOSS", "HEGSETFOSS"]:
        print(f"{name}: {mod_b.loc[name, 'share']:.1f} % still varying at 0.1 %, "
              f"{mod.loc[name, 'share']:.1f} % at 5 %")

    print("\n== Combined split (Section 5.1)")
    key = ["module_id", "scenario", "week"]
    m = a[key + ["varying"]].merge(b[key + ["varying"]], on=key, suffixes=("_5", "_01"))
    n = len(m)
    stable_01 = (~m.varying_01).sum()
    between = (~m.varying_5 & m.varying_01).sum()
    above = m.varying_5.sum()
    print(f"Stable at 0.1 %: {stable_01} ({100 * stable_01 / n:.1f} %)")
    print(f"Stable at 5 % but not 0.1 %: {between} ({100 * between / n:.1f} %)")
    print(f"Still varying at 5 %: {above} ({100 * above / n:.1f} %)")

    print("\n== Normalization example (Section 3.4)")
    base = a.groupby("module_name").module_baseline.first().sort_values()
    print(f"Smallest: {base.index[0]} {base.iloc[0]:.2f}, largest: {base.index[-1]} "
          f"{base.iloc[-1]:.2f} kEUR/Mm3, ratio {base.iloc[-1] / base.iloc[0]:.1f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

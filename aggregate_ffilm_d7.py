#!/usr/bin/env python3
"""Aggregate d=7 FFiLM/CoGATE/Concat across 3 seeds with paired stats.

All result files use the same nested format:
  {method: {cfg_key: {mean, std}}}
where method includes Oracle, CoGATE-zero, CoGATE-fs, Concat-zero, Concat-fs
(for results_d7_s{seed}.json) and Oracle, FFiLM-zero, FFiLM-fs
(for results_d7_ffilm_s{seed}.json).
"""
import json, os, numpy as np

SEEDS = [42, 123, 456]


def axes(k): return len(k.split(","))


def total_ratio(d, method, ax=None):
    keys = [k for k in d["Oracle"] if ax is None or axes(k) == ax]
    orc = sum(d["Oracle"][k]["mean"] for k in keys)
    m = sum(d[method][k]["mean"] for k in keys)
    return 100.0 * m / max(orc, 1.0)


def per_config(d, method, ax=None):
    keys = sorted(k for k in d["Oracle"] if ax is None or axes(k) == ax)
    return [(k, 100.0 * d[method][k]["mean"] / max(d["Oracle"][k]["mean"], 1.0))
            for k in keys]


def fmt(xs):
    xs = np.array(xs)
    return f"{xs.mean():5.1f}±{xs.std():.1f}"


def main():
    d7_list = [json.load(open(f"results/results_d7_s{s}.json")) for s in SEEDS
               if os.path.exists(f"results/results_d7_s{s}.json")]
    ff_list = [json.load(open(f"results/results_d7_ffilm_s{s}.json")) for s in SEEDS
               if os.path.exists(f"results/results_d7_ffilm_s{s}.json")]

    print("="*74)
    print(f"  d=7 aggregate  (d7 seeds: {len(d7_list)},  ffilm seeds: {len(ff_list)})")
    print("="*74)

    print(f"\n== Total-ratio %oracle (mean±std over seeds) ==")
    print(f"{'method':15s}  {'all':>12s}  {'2-ax':>12s}  {'3-ax':>12s}")
    table = []
    plans = [("CoGATE-zero", d7_list), ("Concat-zero", d7_list),
             ("FFiLM-zero",  ff_list),
             ("CoGATE-fs",   d7_list), ("Concat-fs",   d7_list),
             ("FFiLM-fs",    ff_list)]
    for method, lst in plans:
        if not lst: continue
        all_s = [total_ratio(d, method) for d in lst]
        a2_s = [total_ratio(d, method, 2) for d in lst]
        a3_s = [total_ratio(d, method, 3) for d in lst]
        print(f"{method:15s}  {fmt(all_s):>12s}  {fmt(a2_s):>12s}  {fmt(a3_s):>12s}")
        table.append((method, all_s, a2_s, a3_s))

    # Paired per-config stats if all seeds available
    if len(d7_list) == len(ff_list) and len(d7_list) >= 1:
        print(f"\n== Paired per-config %oracle (matched by seed and config) ==")
        # For each seed, each config present in both files
        zero_cg, zero_ff, zero_cc = [], [], []
        zero_cg_2, zero_ff_2, zero_cc_2 = [], [], []
        zero_cg_3, zero_ff_3, zero_cc_3 = [], [], []
        fs_cg, fs_ff, fs_cc = [], [], []
        fs_cg_2, fs_ff_2, fs_cc_2 = [], [], []
        fs_cg_3, fs_ff_3, fs_cc_3 = [], [], []
        for d7, ff in zip(d7_list, ff_list):
            common = sorted(set(d7["Oracle"]) & set(ff["Oracle"]))
            for k in common:
                orc = d7["Oracle"][k]["mean"]
                cg_z = 100.0 * d7["CoGATE-zero"][k]["mean"] / max(orc, 1.0)
                cc_z = 100.0 * d7["Concat-zero"][k]["mean"] / max(orc, 1.0)
                cg_f = 100.0 * d7["CoGATE-fs"][k]["mean"]   / max(orc, 1.0)
                cc_f = 100.0 * d7["Concat-fs"][k]["mean"]   / max(orc, 1.0)
                orc_ff = ff["Oracle"][k]["mean"]
                ff_z = 100.0 * ff["FFiLM-zero"][k]["mean"]  / max(orc_ff, 1.0)
                ff_f = 100.0 * ff["FFiLM-fs"][k]["mean"]    / max(orc_ff, 1.0)
                zero_cg.append(cg_z); zero_cc.append(cc_z); zero_ff.append(ff_z)
                fs_cg.append(cg_f); fs_cc.append(cc_f); fs_ff.append(ff_f)
                if axes(k) == 2:
                    zero_cg_2.append(cg_z); zero_cc_2.append(cc_z); zero_ff_2.append(ff_z)
                    fs_cg_2.append(cg_f);   fs_cc_2.append(cc_f);   fs_ff_2.append(ff_f)
                elif axes(k) == 3:
                    zero_cg_3.append(cg_z); zero_cc_3.append(cc_z); zero_ff_3.append(ff_z)
                    fs_cg_3.append(cg_f);   fs_cc_3.append(cc_f);   fs_ff_3.append(ff_f)

        try:
            from scipy import stats as st
        except Exception:
            st = None

        def paired(A, B, tag):
            A, B = np.array(A), np.array(B)
            diff = A - B
            rng = np.random.default_rng(0)
            boots = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(20000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            if st is not None:
                t, p = st.ttest_rel(A, B); tp = f"t={t:+.2f}  p={p:.3g}"
            else:
                tp = "(scipy missing)"
            print(f"    {tag:28s} n={len(A):3d}  mean_diff={diff.mean():+5.1f}pp  "
                  f"95%CI=[{lo:+5.1f},{hi:+5.1f}]  {tp}")

        print("\n  -- Zero-shot --")
        for ab_name, A, B in [
            ("CoGATE - FFiLM [all]",  zero_cg, zero_ff),
            ("CoGATE - FFiLM [2ax]",  zero_cg_2, zero_ff_2),
            ("CoGATE - FFiLM [3ax]",  zero_cg_3, zero_ff_3),
            ("FFiLM  - Concat [all]", zero_ff, zero_cc),
            ("FFiLM  - Concat [2ax]", zero_ff_2, zero_cc_2),
            ("FFiLM  - Concat [3ax]", zero_ff_3, zero_cc_3),
        ]:
            paired(A, B, ab_name)

        print("\n  -- Few-shot --")
        for ab_name, A, B in [
            ("CoGATE - FFiLM [all]", fs_cg, fs_ff),
            ("CoGATE - FFiLM [2ax]", fs_cg_2, fs_ff_2),
            ("CoGATE - FFiLM [3ax]", fs_cg_3, fs_ff_3),
        ]:
            paired(A, B, ab_name)

    # Save
    summary = {"table": table}
    with open("results/d7_ffilm_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved → results/d7_ffilm_summary.json")


if __name__ == "__main__":
    main()

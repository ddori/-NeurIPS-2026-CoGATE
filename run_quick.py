#!/usr/bin/env python3
"""
TIDE Quick Feasibility Run - 1 seed, all 6 envs.
Fair comparison: ALL methods get same few-shot data for calibration.
Data efficiency curve: 1, 3, 5, 10, 20 episodes.
"""
import os, sys, io, time, json, warnings, copy, traceback
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")  # SB3 PPO+MlpPolicy is faster on CPU

LOG = open("run_log_quick.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG)
    LOG.flush()

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("experts", exist_ok=True)

from src.configs import ENV_CONFIGS
from src.envs import env_dims, train_expert, eval_ppo, collect_demos
from src.models import TIDEPolicy, ConcatPolicy, PlainPolicy, HyperNetPolicy
from src.training import (train_bc, train_tide_twophase, calibrate_env_module,
                          calibrate_tide_fast, fewshot_finetune, calibrate_affine)
from src.analysis import tic_check, affine_analysis

log(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))


def mk_fn(model, method, theta_val, tnorm, lo, hi):
    """Create policy function. cond=True for models that take (s, t)."""
    cond = method in ("TIDE", "Concat-theta", "Concat", "HyperNet")
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            if cond:
                tn = (theta_val - tnorm[0]) / tnorm[1]
                t = torch.FloatTensor([[tn]]).to(DEVICE)
                a = model(s, t)
            else:
                a = model(s)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn


def eval_policy_fn(fn, cfg, val, n_ep=20, max_steps=1000):
    from src.envs import make_env
    env = make_env(cfg, val)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(max_steps):
            a = fn(o)
            o, r, d, tr, _ = env.step(a)
            ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))


def run_env_quick(ek, cfg):
    log(f"\n{'='*60}")
    log(f"  {ek}: {cfg['desc']}")
    log(f"{'='*60}")
    od, ad, lo, hi = env_dims(cfg)
    log(f"  obs={od} act={ad}")

    # Phase 1: Experts
    log(f"\n  [1] PPO Experts")
    all_train = [cfg["src"]] + cfg["train_thetas"]
    all_test = cfg["test_thetas"]
    all_thetas = list(set(all_train + all_test))

    experts = {}
    expert_perf = {}
    for v in sorted(all_thetas, key=lambda x: abs(x)):
        ppo = train_expert(cfg, v, PPO_DEVICE)
        mu, sd = eval_ppo(ppo, cfg, v, n_ep=20)
        experts[v] = ppo
        expert_perf[v] = (mu, sd)
        ok = "OK" if mu > cfg["min_good_return"] else "WEAK"
        log(f"    theta={v:.3f} -> {mu:.1f}+/-{sd:.1f} [{ok}]")

    # Phase 2: TIC & Affine
    log(f"\n  [2] TIC & Affine")
    tic = {"score": None, "satisfied": None, "n": 0}

    if cfg["cat"] == "classic":
        tic = tic_check(cfg, n_states=20)
        label = "SATISFIED" if tic.get("satisfied") else "VIOLATED"
        log(f"    TIC={tic['score']:.4f} ({label})")
    elif cfg["tic_expected"] and cfg["param_name"] == "gravity":
        tic = {"score": 0.0, "satisfied": True}
        log(f"    TIC=analytical (gravity, M(q) invariant)")
    else:
        tic = {"score": 1.0, "satisfied": False}
        log(f"    TIC=violated ({cfg['param_name']})")

    ppo_src = experts[cfg["src"]]
    affine_res = {}
    for tv in cfg["train_thetas"][:1] + cfg["test_thetas"][:1]:
        ar = affine_analysis(cfg, ppo_src, tv, n_states=30, K=4, H=20)
        affine_res[tv] = ar
        if "error" not in ar:
            log(f"    Affine theta={tv:.2f} -> R2={ar['r2']:.3f} Ord={ar['ordinal']:.0%}")

    # Phase 3: Collect demos & train
    log(f"\n  [3] Training (1 seed, quick)")
    all_S, all_A, all_T = [], [], []
    for v in all_train:
        ss, aa = collect_demos(experts[v], cfg, v, n_ep=50)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.full(len(ss), v))
    log(f"    Demos: {sum(len(s) for s in all_S)} samples from {len(all_train)} thetas")

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    theta_raw = np.concatenate(all_T)
    tnorm = (float(theta_raw.mean()), float(theta_raw.std()) + 1e-8)
    T_all = torch.FloatTensor((theta_raw - tnorm[0]) / tnorm[1]).unsqueeze(-1).to(DEVICE)

    S_src = torch.FloatTensor(all_S[0]).to(DEVICE)
    A_src = torch.FloatTensor(all_A[0]).to(DEVICE)
    T_src = torch.full((len(all_S[0]), 1),
                       (cfg["src"] - tnorm[0]) / tnorm[1], device=DEVICE)

    EP = 200

    log(f"    Plain...", end=" ")
    plain = PlainPolicy(od, ad).to(DEVICE)
    l = train_bc(plain, S_src, A_src, T_src, n_epochs=EP, cond=False, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    DomainRand...", end=" ")
    dr = PlainPolicy(od, ad).to(DEVICE)
    l = train_bc(dr, S_all, A_all, T_all, n_epochs=EP, cond=False, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    Concat-theta...", end=" ")
    concat = ConcatPolicy(od, ad).to(DEVICE)
    l = train_bc(concat, S_all, A_all, T_all, n_epochs=EP, cond=True, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    HyperNet...", end=" ")
    hyper = HyperNetPolicy(od, ad).to(DEVICE)
    l = train_bc(hyper, S_all, A_all, T_all, n_epochs=EP, cond=True, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    TIDE (2-phase)...", end=" ")
    tide = TIDEPolicy(od, ad).to(DEVICE)
    l = train_tide_twophase(tide, S_src, A_src, T_src, S_all, A_all, T_all,
                            ep_body=120, ep_env=120, ep_joint=60,
                            bs=512, lr=1e-3, device=DEVICE)
    log(f"loss={l:.6f}")

    # Phase 4: Zero-shot evaluation (no target data)
    log(f"\n  [4] Zero-shot Evaluation")
    eval_thetas = [cfg["src"]] + cfg["test_thetas"]
    R = {}

    log(f"    Oracle...", end=" ")
    for v in eval_thetas:
        R.setdefault("Oracle-PPO", {})[v] = eval_ppo(experts[v], cfg, v, n_ep=20)
    log("done")

    log(f"    ZeroShot...", end=" ")
    for v in eval_thetas:
        R.setdefault("ZeroShot", {})[v] = eval_ppo(ppo_src, cfg, v, n_ep=20)
    log("done")

    for mname, model, method_key in [
        ("Plain", plain, "Plain"),
        ("DomainRand", dr, "Plain"),
        ("Concat-theta", concat, "Concat-theta"),
        ("HyperNet", hyper, "HyperNet"),
        ("TIDE-0", tide, "TIDE"),
    ]:
        log(f"    {mname}...", end=" ")
        for v in eval_thetas:
            fn = mk_fn(model, method_key, v, tnorm, lo, hi)
            R.setdefault(mname, {})[v] = eval_policy_fn(fn, cfg, v)
        log("done")

    # Phase 5: Fair few-shot evaluation (ALL methods get same data, same budget)
    FS_EPOCHS = 30  # SAME budget for ALL methods -- fairness
    log(f"\n  [5] Few-shot Evaluation (20 episodes, {FS_EPOCHS} epochs, ALL methods)")

    # Count params
    n_tide_fast = tide.n_fast_adapt()
    n_tide_total = sum(p.numel() for p in tide.parameters())
    n_concat_total = sum(p.numel() for p in concat.parameters())
    log(f"    TIDE fast-adapt params: {n_tide_fast} ({100*n_tide_fast/n_tide_total:.1f}% of {n_tide_total})")
    log(f"    Baseline full params: {n_concat_total}")

    # Collect few-shot data for each test theta
    fs_data = {}
    for v in eval_thetas:
        ss, aa = collect_demos(experts[v], cfg, v, n_ep=20)
        fs_data[v] = (ss, aa)

    # TIDE few-shot (v2: only ~1.5K params, body 100% frozen)
    log(f"    TIDE...", end=" ")
    for v in eval_thetas:
        ss, aa = fs_data[v]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn_v = (v - tnorm[0]) / tnorm[1]
        Tf = torch.full((len(ss), 1), tn_v, device=DEVICE)
        fm = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                 lr=5e-3, device=DEVICE)
        fn = mk_fn(fm, "TIDE", v, tnorm, lo, hi)
        R.setdefault("TIDE", {})[v] = eval_policy_fn(fn, cfg, v)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # TIDE-affine: literal affine calibration (2*ad params, closed-form)
    log(f"    TIDE-affine...", end=" ")
    for v in eval_thetas:
        ss, aa = fs_data[v]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn_v = (v - tnorm[0]) / tnorm[1]
        Tf = torch.full((len(ss), 1), tn_v, device=DEVICE)
        fm, alpha, beta = calibrate_affine(tide, Sf, Af, Tf, cond=True, device=DEVICE)
        fn = mk_fn(fm, "TIDE", v, tnorm, lo, hi)
        R.setdefault("TIDE-affine", {})[v] = eval_policy_fn(fn, cfg, v)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log(f"done (2*{ad}={2*ad} params)")

    # Also run TIDE with full env module for comparison
    log(f"    TIDE-full...", end=" ")
    for v in eval_thetas:
        ss, aa = fs_data[v]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn_v = (v - tnorm[0]) / tnorm[1]
        Tf = torch.full((len(ss), 1), tn_v, device=DEVICE)
        fm = calibrate_env_module(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                  lr_env=1e-3, lr_body=1e-5, device=DEVICE)
        fn = mk_fn(fm, "TIDE", v, tnorm, lo, hi)
        R.setdefault("TIDE-full", {})[v] = eval_policy_fn(fn, cfg, v)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # Baseline few-shot: same 20 episodes, same epoch budget, generic fine-tune
    for mname, model, cond in [
        ("Concat+FS", concat, True),
        ("HyperNet+FS", hyper, True),
        ("DomainRand+FS", dr, False),
        ("Plain+FS", plain, False),
    ]:
        log(f"    {mname}...", end=" ")
        for v in eval_thetas:
            ss, aa = fs_data[v]
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            tn_v = (v - tnorm[0]) / tnorm[1]
            Tf = torch.full((len(ss), 1), tn_v, device=DEVICE)
            fm = fewshot_finetune(model, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                  lr=1e-3, cond=cond, device=DEVICE)
            fn = mk_fn(fm, mname.split("+")[0], v, tnorm, lo, hi)
            R.setdefault(mname, {})[v] = eval_policy_fn(fn, cfg, v)
            del fm, Sf, Af, Tf
        torch.cuda.empty_cache()
        log("done")

    # Phase 6: Data efficiency curve (TIDE vs baselines)
    log(f"\n  [6] Data Efficiency (episodes: 1,3,5,10,20, {FS_EPOCHS} epochs)")
    eff_eps = [1, 3, 5, 10, 20]
    data_eff = {n: {} for n in eff_eps}

    for n_fs in eff_eps:
        log(f"    n={n_fs}...", end=" ")
        tide_scores = []
        affine_scores = []
        concat_scores = []
        hyper_scores = []
        for v in cfg["test_thetas"]:
            ss, aa = collect_demos(experts[v], cfg, v, n_ep=n_fs)
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            tn_v = (v - tnorm[0]) / tnorm[1]
            Tf = torch.full((len(ss), 1), tn_v, device=DEVICE)

            # TIDE fast calibration (~10K params)
            fm_t = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                       lr=5e-3, device=DEVICE)
            fn_t = mk_fn(fm_t, "TIDE", v, tnorm, lo, hi)
            mu_t, _ = eval_policy_fn(fn_t, cfg, v)
            tide_scores.append(mu_t)

            # TIDE-affine (2*ad params, closed-form)
            fm_a, _, _ = calibrate_affine(tide, Sf, Af, Tf, cond=True, device=DEVICE)
            fn_a = mk_fn(fm_a, "TIDE", v, tnorm, lo, hi)
            mu_a, _ = eval_policy_fn(fn_a, cfg, v)
            affine_scores.append(mu_a)

            # Concat+FS (~240K params, same budget)
            fm_c = fewshot_finetune(concat, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                    lr=1e-3, cond=True, device=DEVICE)
            fn_c = mk_fn(fm_c, "Concat-theta", v, tnorm, lo, hi)
            mu_c, _ = eval_policy_fn(fn_c, cfg, v)
            concat_scores.append(mu_c)

            # HyperNet+FS (~240K params, same budget)
            fm_h = fewshot_finetune(hyper, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                    lr=1e-3, cond=True, device=DEVICE)
            fn_h = mk_fn(fm_h, "HyperNet", v, tnorm, lo, hi)
            mu_h, _ = eval_policy_fn(fn_h, cfg, v)
            hyper_scores.append(mu_h)

            del fm_t, fm_a, fm_c, fm_h, Sf, Af, Tf
        torch.cuda.empty_cache()

        data_eff[n_fs] = {
            "TIDE": float(np.mean(tide_scores)),
            "TIDE-affine": float(np.mean(affine_scores)),
            "Concat+FS": float(np.mean(concat_scores)),
            "HyperNet+FS": float(np.mean(hyper_scores)),
        }
        log(f"TIDE={np.mean(tide_scores):.1f} Affine={np.mean(affine_scores):.1f} Concat={np.mean(concat_scores):.1f} Hyper={np.mean(hyper_scores):.1f}")

    # Print zero-shot table
    log(f"\n  === ZERO-SHOT RESULTS ===")
    morder_zs = ["Oracle-PPO","ZeroShot","Plain","DomainRand","Concat-theta","HyperNet","TIDE-0"]
    log(f"  {'Method':<16}", end="")
    for v in eval_thetas:
        log(f" {'t='+str(round(v,2)):>10}", end="")
    log(f" {'Avg-Test':>10}")
    log(f"  {'-'*85}")
    for m in morder_zs:
        if m not in R: continue
        log(f"  {m:<16}", end="")
        for v in eval_thetas:
            mu, sd = R[m].get(v, (0,0))
            log(f" {mu:>7.1f}+/-{sd:<2.0f}", end="")
        tavg = np.mean([R[m][v][0] for v in cfg["test_thetas"] if v in R[m]])
        log(f" {tavg:>8.1f}")

    # Print few-shot table (FAIR comparison)
    log(f"\n  === FEW-SHOT RESULTS (20 ep, {FS_EPOCHS} epochs, FAIR) ===")
    morder_fs = ["Oracle-PPO","TIDE","TIDE-affine","TIDE-full","Concat+FS","HyperNet+FS","DomainRand+FS","Plain+FS"]
    log(f"  {'Method':<16}", end="")
    for v in eval_thetas:
        log(f" {'t='+str(round(v,2)):>10}", end="")
    log(f" {'Avg-Test':>10}")
    log(f"  {'-'*85}")
    for m in morder_fs:
        if m not in R: continue
        log(f"  {m:<16}", end="")
        for v in eval_thetas:
            mu, sd = R[m].get(v, (0,0))
            log(f" {mu:>7.1f}+/-{sd:<2.0f}", end="")
        tavg = np.mean([R[m][v][0] for v in cfg["test_thetas"] if v in R[m]])
        star = " <--" if m == "TIDE" else ""
        log(f" {tavg:>8.1f}{star}")

    # Data efficiency table
    log(f"\n  === DATA EFFICIENCY (Avg-Test, {FS_EPOCHS} epochs) ===")
    log(f"  {'Eps':<6} {'TIDE':>8} {'Affine':>8} {'Concat':>8} {'Hyper':>8} {'Aff-Con':>8} {'#params':>12}")
    log(f"  {'-'*62}")
    for n_fs in eff_eps:
        t = data_eff[n_fs]["TIDE"]
        a = data_eff[n_fs].get("TIDE-affine", 0)
        c = data_eff[n_fs]["Concat+FS"]
        h = data_eff[n_fs]["HyperNet+FS"]
        log(f"  {n_fs:<6} {t:>8.1f} {a:>8.1f} {c:>8.1f} {h:>8.1f} {a-c:>+8.1f} {2*ad:>5}v{sum(p.numel() for p in concat.parameters()):>6}")

    # Key check
    tide_avg = np.mean([R["TIDE"][v][0] for v in cfg["test_thetas"]])
    tide_full_avg = np.mean([R["TIDE-full"][v][0] for v in cfg["test_thetas"]])
    concat_fs_avg = np.mean([R["Concat+FS"][v][0] for v in cfg["test_thetas"]])
    hyper_fs_avg = np.mean([R["HyperNet+FS"][v][0] for v in cfg["test_thetas"]])
    orc_avg = np.mean([R["Oracle-PPO"][v][0] for v in cfg["test_thetas"]])
    is_tic = tic.get("satisfied", False)

    log(f"\n  KEY: TIDE={tide_avg:.1f} TIDE-full={tide_full_avg:.1f} Concat+FS={concat_fs_avg:.1f} HyperNet+FS={hyper_fs_avg:.1f} Oracle={orc_avg:.1f}")
    if is_tic:
        if tide_avg > concat_fs_avg and tide_avg > hyper_fs_avg:
            log(f"  >>> PASS: TIDE wins FAIR few-shot comparison (only {n_tide_fast} params)!")
        else:
            log(f"  >>> FAIL: TIDE does NOT win fair comparison. Needs investigation.")
    else:
        log(f"  >>> Non-TIC control env (TIDE advantage not expected)")

    # Cleanup
    del S_all, A_all, T_all, S_src, A_src, T_src
    torch.cuda.empty_cache()

    return dict(tic=tic, affine=affine_res, methods=R,
                expert_perf=expert_perf, tnorm=tnorm, data_eff=data_eff)


def main():
    log("=" * 60)
    log("  TIDE Quick Feasibility - 1 seed, 6 envs, FAIR comparison")
    log("=" * 60)
    t0 = time.time()

    # Run TIC environments first (our main thesis), then Non-TIC
    tic_first = sorted(ENV_CONFIGS.items(), key=lambda x: (not x[1].get("tic_expected", False), x[0]))
    results = {}
    for ek, cfg in tic_first:
        try:
            results[ek] = run_env_quick(ek, cfg)
        except Exception as e:
            log(f"\n  ERROR {ek}: {e}")
            log(traceback.format_exc())
            with open("experiment_failures.md", "a", encoding="utf-8") as ff:
                ff.write(f"\n---\n\n## [AUTO] {ek} at {time.strftime('%Y-%m-%d %H:%M')}\n\n")
                ff.write(f"```\n{traceback.format_exc()}\n```\n")

    elapsed = time.time() - t0
    log(f"\n{'='*60}")
    log(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log(f"{'='*60}")

    # Summary
    log(f"\n  === FEASIBILITY SUMMARY ===")
    tic_pass = 0; tic_total = 0
    for ek, res in results.items():
        is_tic = res["tic"].get("satisfied", False)
        R = res["methods"]
        tvs = ENV_CONFIGS[ek]["test_thetas"]
        tide_v = np.mean([R["TIDE"][v][0] for v in tvs if v in R.get("TIDE",{})])
        tide_f = np.mean([R["TIDE-full"][v][0] for v in tvs if v in R.get("TIDE-full",{})])
        cfs = np.mean([R["Concat+FS"][v][0] for v in tvs if v in R.get("Concat+FS",{})])
        hfs = np.mean([R["HyperNet+FS"][v][0] for v in tvs if v in R.get("HyperNet+FS",{})])
        orc = np.mean([R["Oracle-PPO"][v][0] for v in tvs if v in R.get("Oracle-PPO",{})])
        tag = "TIC" if is_tic else "NON"
        win = "PASS" if (tide_v > cfs and tide_v > hfs) or not is_tic else "FAIL"
        if is_tic:
            tic_total += 1
            if tide_v > cfs and tide_v > hfs: tic_pass += 1
        log(f"  [{tag}] {ek}: TIDE={tide_v:.0f} TIDE-full={tide_f:.0f} Concat+FS={cfs:.0f} HyperNet+FS={hfs:.0f} Oracle={orc:.0f} [{win}]")

    log(f"\n  TIC environments: {tic_pass}/{tic_total} passed (FAIR few-shot)")
    if tic_pass < tic_total:
        log(f"  ACTION NEEDED: {tic_total - tic_pass} TIC envs failed.")

    # Save results JSON
    def _s(v):
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.floating,)): return float(v)
        if isinstance(v, np.ndarray): return v.tolist()
        return str(v)
    jout = {}
    for k, v in results.items():
        jout[k] = {
            "tic": {kk: _s(vv) for kk, vv in v["tic"].items()},
            "affine": {str(tv): {kk: _s(vv) for kk, vv in r.items() if kk not in ("Qs","Qt")}
                      for tv, r in v["affine"].items()},
            "methods": {m: {str(vv): {"mean": float(d[0]), "std": float(d[1])} for vv, d in res.items()}
                       for m, res in v["methods"].items()},
            "data_eff": v.get("data_eff", {}),
        }
    with open("results/results_quick.json", "w") as f:
        json.dump(jout, f, indent=2)
    log(f"  Saved results/results_quick.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"\nFATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.flush(); LOG.close()

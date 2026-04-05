"""TIC diagnostic and affine Q-value analysis."""
import numpy as np
from scipy import stats
from .envs import make_env, env_dims, set_state


def compute_B(cfg, state, val, eps=1e-4):
    env = make_env(cfg, val)
    od, ad, lo, hi = env_dims(cfg)
    a0 = np.zeros(ad)
    B = np.zeros((od, ad))
    for i in range(ad):
        ap = a0.copy(); ap[i] = eps
        am = a0.copy(); am[i] = -eps
        env.reset(); set_state(env, state, cfg)
        op, *_ = env.step(np.clip(ap, lo, hi))
        env.reset(); set_state(env, state, cfg)
        om, *_ = env.step(np.clip(am, lo, hi))
        B[:, i] = (op - om) / (2*eps)
    env.close()
    return B


def tic_check(cfg, n_states=30):
    states_data = []
    env = make_env(cfg, cfg["src"])
    for _ in range(10):
        o, _ = env.reset()
        for _ in range(200):
            a = env.action_space.sample()
            o2, _, d, tr, _ = env.step(a)
            states_data.append(o.copy()); o = o2
            if d or tr: break
            if len(states_data) >= n_states: break
        if len(states_data) >= n_states: break
    env.close()
    states_data = np.array(states_data[:n_states])

    vals = [cfg["src"]] + cfg["train_thetas"][:3]
    Bs = {v: [] for v in vals}
    for v in vals:
        for s in states_data:
            try: Bs[v].append(compute_B(cfg, s, v))
            except: pass

    src_Bs = Bs[cfg["src"]]
    changes = []
    for v in vals[1:]:
        for i in range(min(len(src_Bs), len(Bs[v]))):
            ns = np.linalg.norm(src_Bs[i])
            if ns > 1e-10:
                changes.append(np.linalg.norm(Bs[v][i] - src_Bs[i]) / ns)
    score = np.mean(changes) if changes else None
    return dict(score=score, satisfied=score is not None and score < 0.05, n=len(changes))


def mc_return(cfg, state, action, val, ppo, H=50, gamma=0.99):
    env = make_env(cfg, val)
    env.reset(); set_state(env, state, cfg)
    G = 0.0; o = state.copy()
    for t in range(H):
        a = action if t == 0 else ppo.predict(o, deterministic=True)[0]
        try:
            o2, r, d, tr, _ = env.step(a)
            G += gamma**t * r; o = o2
            if d or tr: break
        except: break
    env.close()
    return G


def affine_analysis(cfg, ppo_src, target_val, n_states=40, K=5, H=25):
    states_data = []
    env = make_env(cfg, cfg["src"])
    for _ in range(10):
        o, _ = env.reset()
        for _ in range(200):
            a = env.action_space.sample()
            o2, _, d, tr, _ = env.step(a)
            states_data.append(o.copy()); o = o2
            if d or tr: break
            if len(states_data) >= n_states: break
        if len(states_data) >= n_states: break
    env.close()
    states_data = states_data[:n_states]

    od, ad, lo, hi = env_dims(cfg)
    Qs, Qt = [], []
    groups = []; idx = 0
    for s in states_data:
        ea = ppo_src.predict(np.array(s), deterministic=True)[0]
        acts = [ea.copy()]
        for _ in range(K-1):
            acts.append(np.clip(ea + np.random.normal(0, 0.3, ad), lo, hi))
        gs = idx
        for a in acts:
            qs = mc_return(cfg, s, a, cfg["src"], ppo_src, H)
            qt = mc_return(cfg, s, a, target_val, ppo_src, H)
            Qs.append(qs); Qt.append(qt); idx += 1
        groups.append((gs, idx))

    Qs, Qt = np.array(Qs), np.array(Qt)
    if len(Qs) < 20: return dict(error="too few")
    slope, intercept, rval, *_ = stats.linregress(Qs, Qt)
    r2 = rval**2
    pres = tot = 0
    for gs, ge in groups:
        for i in range(gs, ge):
            for j in range(i+1, ge):
                ds = Qs[i]-Qs[j]; dt = Qt[i]-Qt[j]
                if abs(ds) > 1e-6:
                    tot += 1
                    if np.sign(ds) == np.sign(dt): pres += 1
    return dict(alpha=slope, beta=intercept, r2=r2,
                ordinal=pres/tot if tot else 0, n=len(Qs), Qs=Qs, Qt=Qt)

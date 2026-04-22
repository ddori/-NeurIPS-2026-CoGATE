# Author Response to Reviewer 3 (Score: 6)

We thank the reviewer for their thorough and constructive feedback. We address each concern below and highlight **three new experiments** added in revision: (1) MLP gate ablation, (2) extrapolation beyond training range, and (3) dedicated HalfCheetah-5D multi-seed validation.

---

## W1. Limited novelty — combination of known components

We respectfully disagree that the contribution is "obvious." While LoRA, multiplicative gating, and per-dimension factorization exist individually, their combination for compositional physics transfer yields two novel insights that, to our knowledge, have not been previously identified:

1. **The CP decomposition connection.** We formalize *when* factored gates should work: the multiplicative separability residual ε_mult directly connects the gate structure to CP tensor decomposition of oracle policy perturbations. This is not a post-hoc observation — it provides a principled criterion (ε_mult << ε_sep) that explains why multiplicative gates succeed where additive ones fail. The empirical gap (ε_mult ∈ [0.04, 0.34] vs. ε_sep > 2) is a 5–60× difference that quantitatively validates this theoretical framework.

2. **The rank-dependent crossover.** Our ablation reveals that factored gates are *worse* than joint gates at low rank (r=4) but become decisively better at higher rank (r=8), with a +16pp gain vs. -6pp for additive gates. This interaction between factored structure and adapter capacity is a non-obvious empirical finding with practical implications for architecture design.

3. **Policy diversity as a predictor.** We identify *when* compositional gating helps (balance-free environments with diverse optimal policies) vs. when it does not (balance-dominated environments). This honest characterization of applicability is itself a contribution — it prevents practitioners from applying the method blindly.

The MLP gate ablation (new, Table 6) further demonstrates that the factored linear design is not a trivial choice: replacing per-dimension sigmoids with 2-layer MLPs (10–12.5× more gate parameters) yields no improvement, confirming that the *factored structure*, not the per-factor function class, is the key design decision.

## W2. Zero-shot advantage is environment-dependent

We agree and have been transparent about this from the start (Section 5.1, Table 5). Our position is:

- **On balance-free environments** (HalfCheetah, Ant), CoGATE provides a clear and statistically significant zero-shot advantage: 73.2±2.2% vs. Concat 38.5±2.5% on HalfCheetah (new multi-seed, Table 12); 89.9% vs. 67.1% on Ant.
- **DR comparison context.** DR uses RL training (2–4M env steps with reward signal), while CoGATE uses BC (no reward). These are fundamentally different paradigms. The relevant comparison is CoGATE vs. Concat (both BC-based), where CoGATE wins on HalfCheetah and Ant. We include DR as a strong RL reference, not as a direct competitor — and note that CoGATE+few-shot outperforms DR+LoRA on 3/4 environments in the adaptation setting.
- **Policy diversity** identifies when to use CoGATE, preventing blind application.

## W3. Separability assumption is circular

The reviewer raises a fair point about the n=4 limitation. We clarify:

- Policy diversity is intended as a **practical heuristic**, not a formal guarantee — we state this explicitly (Table 5 caption: "suggestive but not statistically conclusive").
- Computing policy diversity does **not** require oracle policies for the target combinations. It requires only the single-axis training policies (which CoGATE needs anyway) — diversity is measured between these 2d+1 training policies, not test-time oracles.
- In practice, users can estimate diversity cheaply from the training set they already have, making the heuristic genuinely useful without circular computation.

## W4. BC baseline is a weak foundation

Our contribution is the **adaptation architecture** (factored gates + LoRA), not the learning algorithm. BC is chosen to isolate this contribution: any improvement in the base learning algorithm (DAgger, diffusion policy, etc.) would benefit CoGATE equally. The factored gate structure is orthogonal to the imitation learning method used.

Comparing against MAML/PEARL would conflate the architecture contribution with the RL-vs-BC distinction. MAML/PEARL require online interaction with the target environment during meta-test, while CoGATE operates in the offline setting (no target-env interaction for zero-shot, only 20 demonstration episodes for few-shot).

## W5. Prop. 1 is not a proper generalization bound

We accept this critique. In the revision, we have renamed Prop. 1 from "Compositional generalization bound" to **"Compositional error decomposition"** throughout the paper. It decomposes the zero-shot approximation error into interpretable components (ε_mult, ε_rank), which we believe is still valuable — it formalizes *why* factored gates generalize and provides empirically verifiable quantities — but we agree it should not be called a "bound" in the PAC-learning sense.

## W6. Narrow evaluation domain

We acknowledge this limitation (Discussion, Section 6). MuJoCo locomotion is the standard benchmark for physics transfer in RL, and our d=5 and d=7 evaluations cover a wider parameter space than most prior work. Extension to manipulation, vision-based policies, and real robots is future work, as stated.

## W7. 3-axis combination failure

Three points:

1. **Few-shot recovers fully.** Even on the hardest 3-axis configs, CoGATE few-shot achieves 100.5±1.3% oracle (new multi-seed, Table 12). The factored structure provides a good initialization for adaptation even when zero-shot is imperfect.
2. **CoGATE still beats Concat by 5×.** On 3-axis, CoGATE zero-shot is 61.2% vs. Concat's 12.4% (multi-seed). The degradation is graceful, not catastrophic.
3. **Extrapolation experiment (new, Table 7)** shows that CoGATE handles out-of-distribution physics values without collapse, while Concat produces negative returns on 2/9 extrapolation configs. This addresses a complementary concern about robustness.

---

## Responses to Questions

**Q1 (Non-separable environment).** This is an interesting direction. Our ε_mult measurements already quantify non-separability: values range from 0.04 (nearly separable, Hopper) to 0.34 (less separable, Ant). The 3-axis degradation (61% → 12% advantage over Concat) provides empirical evidence of graceful degradation under increasing interaction order. Constructing a fully synthetic non-separable environment is interesting future work.

**Q2 (Why not train on all 243 configs?)** Cost. Training 243 oracle PPOs requires 243M env steps (22× our 11M budget). At d=7, it becomes 2,187 configs (2.2B steps). At d=10, it is 59,049 configs — clearly intractable. The linear scaling (2d+1) is not just theoretical elegance; it is a practical necessity for high-dimensional parameter spaces.

**Q3 (Continuous parameter ranges?)** **Yes — we now test this directly.** The new extrapolation experiment (Table 7) evaluates CoGATE on physics values *outside* the training range (e.g., gravity=-4 and -18 vs. training range [-14, -6]). The factored sigmoid gates naturally interpolate and extrapolate along each axis. CoGATE achieves >100% oracle on 4/9 extrapolation configs and never collapses, while Concat fails catastrophically on 2/9 configs.

**Q4 (Oracle policy quality?)** BC quality is indeed upper-bounded by oracle quality. For Ant, we use 2M PPO steps (vs. 1M for others) precisely because convergence is harder. We note that BC errors from suboptimal oracles affect *all* BC-based methods equally (CoGATE, Concat, LoRA), so the *relative* comparison remains valid.

---

## Summary of Revisions

| Change | Addresses |
|--------|-----------|
| MLP gate ablation (Table 6) | W1, S3 |
| Extrapolation experiment (Table 7) | Q3, W7 |
| HC-5D multi-seed (Table 12) | W2, minor |
| Prop. 1 renamed to "error decomposition" | W5 |
| Discussion updated with extrapolation reference | W7 |

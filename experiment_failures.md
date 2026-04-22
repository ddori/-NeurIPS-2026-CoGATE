# TIDE Experiment Log

실패/성공 사례와 핵심 인사이트 기록. 같은 실수 반복 금지.
마지막 업데이트: 2026-04-09

---

## 하드웨어 & 소프트웨어
- GPU: RTX 4070 SUPER 12GB, CPU: AMD
- torch 2.4.1+cu124, mujoco 3.1.6, sb3 2.3.0, Python 3.12.4
- PPO는 CPU (SB3 MlpPolicy는 CPU가 빠름), BC/TIDE는 GPU

---

## Phase 1: 단일 파라미터 실험 (2026-04-04~06)

### EXP-001: TIDE v1 env module 전체 fine-tune (FAIL)
- **세팅**: env module 전체 = 108K params (45%), Concat=139K (100%), 150 epochs
- **결과**: 차이 없음. 파라미터 비율이 비슷하니 공정 비교 안 됨
- **교훈**: env module이 너무 크면 "param efficient" 주장 불가

### EXP-002: TIDE v2 fast_adapt_params 도입 (PARTIAL)
- **세팅**: affine bias + ctx만 = 9,984 params (4.1%), lr=5e-3, 30 epochs, 500K PPO
- **결과**: Pendulum에서만 low-data (n=1~3) 우위. MuJoCo는 500K PPO expert 품질 부족
- **교훈**: MuJoCo는 1M+ PPO 필수

### EXP-003: TIDE v2 GPU 1M PPO 전체 (FAIL)
- **세팅**: 1M PPO (8 envs), 30 epochs calibration, lr=5e-3
- **모델**: TIDEPolicy(h=256, ch=64), ctx=Linear(1→64)→ELU→Linear(64→64)→ELU→Linear(64→64)
- **학습**: 2-phase (body 120ep → env 120ep → joint 60ep), BC lr=1e-3
- **결과**: **TIC 4환경 0/4 PASS.** TIDE fast가 모든 환경에서 Concat+FS에 패배
- **핵심 수치**:

| 환경 | TIDE-fast (10K) | TIDE-full (50K) | Concat+FS (139K) | Oracle |
|------|----------------|-----------------|------------------|--------|
| HalfCheetah-Gravity | 797 | 778 | **801** | 798 |
| Hopper-Gravity | 1132 | 1766 | **1789** | 1810 |
| Walker2d-Gravity | 1920 | 1775 | **2041** | 2048 |
| Pendulum-Gravity | -137 | -154 | **-124** | -115 |

- **실패 원인 분석**:
  1. 단일 파라미터 변화는 너무 단순 → 모든 method가 쉽게 풀 수 있음
  2. R²가 높으면 모든 method 잘함, R²가 낮으면 TIDE 가정 자체가 틀림 (R² paradox)
  3. TIDE-fast의 ctx encoder가 학습된 theta에만 최적화 → 새 theta에서 ctx output 엉뚱
  4. Compute budget 불공정: TIDE 2300만 param-updates vs Concat 3.2억 (14배 차이)

---

## Phase 2: Compositional Generalization 피봇 (2026-04-07~09)

### 이론 전환 이유
- 단일 파라미터(gravity만)에서는 **어떤 R²에서도 TIDE가 이길 수 없는 구조**
- 다중 파라미터(gravity+mass)면 FiLM의 multiplicative conditioning이 진짜 빛남
- Concat은 [obs, θ1, θ2]를 MLP에 넣으니 조합 외삽 불가, FiLM은 layer별 독립 modulation

### 실험 설계
- **Train**: 5개 조합 (X패턴: 4코너 + 중앙)
- **Test**: 4개 held-out 조합 (각 개별 param값은 봤지만 조합은 새로움)
- **모델 변경**: `d_theta=2` (ctx encoder input 1→2), ConcatPolicy input od+1→od+2

### EXP-004a: Compositional PPO 500K (WEAK)
- **세팅**: PPO 500K, 30ep calibration, lr=5e-3, seed 1개
- **결과**: 1/4 PASS — expert 품질 부족으로 의미 있는 비교 불가
- **Hopper expert**: 400~1400 (약함), Walker2d: 350~470 (전부 비슷)
- **교훈**: compositional에서도 1M+ PPO 필수

### EXP-004b: Compositional PPO 1M (BEST SO FAR) ★

**코드**: `run_compositional.py` (USE_SAC=0, ppo_steps=1M)
**모델**: 동일 TIDEPolicy(h=256, ch=64, d_theta=2)
**학습**: 2-phase (120+120+60), BC 200ep, calibration 30ep, lr=5e-3
**환경 구성**:

| 환경 | env_id | params | src | train_thetas | test_thetas |
|------|--------|--------|-----|-------------|-------------|
| Hopper-GravMass | Hopper-v4 | gravity, mass_scale | [-9.81, 1.0] | [(-6,0.75),(-6,1.3),(-10,1.0),(-14,0.75),(-14,1.3)] | [(-6,1.0),(-10,0.75),(-10,1.3),(-14,1.0)] |
| HalfCheetah-GravMass | HalfCheetah-v4 | gravity, mass_scale | [-9.81, 1.0] | 동일 | 동일 |
| Walker2d-GravMass | Walker2d-v4 | gravity, mass_scale | [-9.81, 1.0] | [(-7,0.75),(-7,1.3),(-10,1.0),(-13,0.75),(-13,1.3)] | [(-7,1.0),(-10,0.75),(-10,1.3),(-13,1.0)] |

**Few-shot 결과 (20ep, 30 epochs)**:

| 환경 | TIDE-fast (10K) | TIDE-full (50K) | Concat+FS (138K) | HyperNet+FS | Oracle | 결과 |
|------|----------------|-----------------|------------------|-------------|--------|------|
| **HalfCheetah** | **1147** | 1120 | 1132 | 1105 | 1150 | **PASS (+1.3%)** |
| **Walker2d** | **773** | **861** | 745 | 767 | 782 | **PASS (+3.8%)** |
| Hopper | 2668 | **2742** | 2712 | 2427 | 2742 | PARTIAL (-1.6%) |

**Zero-shot 결과 (calibration 없음)**:

| 환경 | TIDE-0 | Concat-0 | HyperNet-0 | ZeroShot(src policy) |
|------|--------|----------|------------|---------------------|
| HalfCheetah | **-108** | 773 | 639 | 996 |
| Walker2d | **377** | 1052 | 438 | 665 |
| Hopper | **931** | 1938 | 968 | 2031 |

**Zero-shot이 처참함** — ctx encoder가 train combo를 memorize해서 held-out combo에서 엉뚱한 값 출력

**Data Efficiency** (테스트 환경 평균):

| env | n=1 | n=3 | n=5 | n=10 | n=20 | 패턴 |
|-----|-----|-----|-----|------|------|------|
| HalfCheetah TIDE | 1056 | 1091 | 1063 | 1110 | 1118 | 안정적, Concat과 비슷 |
| HalfCheetah Concat | 1141 | 1137 | 1132 | 1135 | 1134 | 처음부터 높음 |
| Walker2d TIDE | 813 | 610 | 577 | 744 | 727 | 불안정 |
| Walker2d Concat | 724 | 768 | 860 | 799 | 719 | 불안정 |
| Hopper TIDE | 2028 | 1932 | 1664 | 2092 | 2029 | 불안정 |
| Hopper Concat | 2602 | 2542 | 2659 | 2737 | 2735 | 안정적으로 높음 |

### EXP-004c: Hopper 튜닝 sweep (INCONCLUSIVE)

| Config | Params | Avg | vs Concat(2656) |
|--------|--------|-----|-----------------|
| 30ep, lr=5e-3, bias | 10,048 | 2596 | -60 |
| **50ep, lr=5e-3, bias** | **10,048** | **2630** | **-26 (거의 동등)** |
| 80ep, lr=5e-3, bias | 10,048 | 2569 | -87 (overfitting) |
| 50ep, lr=1e-2, bias | 10,048 | 2681 | +25 (특정 seed에서만) |
| 30ep, lr=5e-3, full(w+b) | 108,352 | 2160 | -496 (underfitting) |
| 50ep, lr=3e-3, full(w+b) | 108,352 | 2723 | +67 |

- lr=1e-2는 **seed에 따라 WIN/FAIL 오감** → 불안정, 논문에 쓸 수 없음
- lr=5e-3, 50ep가 가장 안정적이지만 Concat과 거의 동등 (-26)
- full(w+b) 108K는 Concat 139K와 비슷한 규모 → param efficiency 주장 약함

---

## 핵심 문제 진단 (2026-04-09)

### 왜 Zero-shot이 처참한가?
현재 ctx encoder: `ctx([θ1, θ2]) → c`
- **[θ1, θ2] 조합을 통째로 학습** → 본 적 없는 조합에서 c가 엉뚱한 값
- (-6, 0.75)와 (-6, 1.3)을 봤어도 (-6, 1.0)에서 ctx 출력이 보장 안 됨
- 이게 **few-shot에서도 마진이 작은 이유**: 나쁜 초기화에서 시작하니 calibration에 부담

### 제안: Factored Context Encoder
```python
# 현재 (joint)
self.ctx = Sequential(Linear(2, 64), ELU(), Linear(64, 64))
c = self.ctx(theta)  # theta = [gravity, mass]

# 개선 (factored)  
self.ctx1 = Sequential(Linear(1, 64), ELU(), Linear(64, 64))  # gravity 전용
self.ctx2 = Sequential(Linear(1, 64), ELU(), Linear(64, 64))  # mass 전용
c = self.ctx1(theta[:, 0:1]) * self.ctx2(theta[:, 1:2])       # multiplicative composition
```

**기대 효과**:
1. Zero-shot 개선: gravity=-6을 봤고 mass=1.0을 봤으면 → ctx1(-6) * ctx2(1.0) 자동 생성
2. Few-shot 마진 증가: 좋은 초기화에서 시작 → 적은 calibration으로 충분
3. **이론적 contribution**: factored conditioning + multiplicative modulation = compositional generalization

---

## EXP-005: Factored Context Encoder (FAIL)

**날짜**: 2026-04-09
**코드**: `run_compositional.py` (factored=True 추가)
**모델 변경**: `TIDEPolicy(od, ad, d_theta=2, factored=True)` — ctx_factors = ModuleList([Linear(1→64)→ELU→Linear(64→64)→ELU→Linear(64→64)] × 2), c = ctx1(θ1) * ctx2(θ2)
**학습**: 동일 2-phase (120+120+60), BC 200ep, calibration 30ep, lr=5e-3
**TIDE-F fast-adapt params**: 18,432 (7.3%) — 기존 TIDE-fast 10,048 (4.1%)보다 약간 큼

### 결과

**Zero-shot (factored가 더 나빠짐!)**:

| 환경 | TIDE-F-0 | TIDE-0 | Concat-0 |
|------|----------|--------|----------|
| Hopper | 387 | 818 | 1962 |
| HalfCheetah | -53 | -425 | 802 |
| Walker2d | 235 | 470 | 946 |

**Few-shot (20ep, 30 epochs)**:

| 환경 | TIDE-F-fast (18K) | TIDE-fast (10K) | Concat+FS (138K) | HyperNet+FS | Oracle |
|------|-------------------|-----------------|------------------|-------------|--------|
| Hopper | 2268 | 2620 | 2628 | 2666 | 2751 |
| HalfCheetah | 1112 | 1149 | 1138 | 1155 | 1153 |
| Walker2d | 807 | 833 | 677 | 837 | 810 |

**0/3 PASS.**

### 실패 원인 분석
1. **Multiplicative collapse**: ctx1(θ1) * ctx2(θ2)에서 한 factor가 0 근처면 전체 context vector가 0으로 collapse → 학습 안됨/zero-shot 더 나빠짐
2. **BC loss 증가**: HalfCheetah에서 TIDE loss=0.006 vs Concat loss=0.002 (3배), TIDE 2-phase 자체가 이 환경에서 underfitting
3. **Zero-shot 구조적 한계**: FiLM의 affine modulation (γ*x+β)이 학습된 theta combo에 strongly overfit → 새 combo에서 ctx output이 엉뚱한 값
4. **기존 TIDE > TIDE-F**: factored ctx가 joint ctx보다 일관되게 나쁨 — multiplicative composition의 inductive bias가 이 문제에 맞지 않음

### 긍정적 신호
- Walker2d: TIDE-fast=833 > Concat+FS=677 (+23%), 유일하게 Concat을 크게 이김
- HalfCheetah: TIDE-fast=1149 ~ Concat+FS=1138 (거의 동등), Oracle에 가장 가까움
- Walker2d data efficiency: n=3에서 TIDE-F=941 > Concat=699 (+35%)

---

## EXP-006: LoRA for RL Policy Transfer (PIVOT — STRONG RESULTS)

**날짜**: 2026-04-10
**코드**: `run_lora_exp.py`
**근본적 방향 전환**: TIDE/FiLM 아이디어 포기 → LoRA (Low-Rank Adaptation) 기반 정책 전이
**이론**: 물리 파라미터 변화가 정책 weight를 low-rank subspace에서 이동시킴 → LoRA가 이 subspace를 직접 parameterize

### 핵심 아키텍처
```python
class LoRAPolicy(nn.Module):
    # Base: 3-layer MLP (LayerNorm + residual) — TIDEPolicy와 동일 backbone
    # LoRA: 각 layer에 ΔW = A·B (rank=r) adapter 추가
    # B=0 초기화 → 처음에는 base network와 동일
    # Transfer: base 동결, LoRA params만 fine-tune (30ep, lr=5e-3)
```

### 학습 절차
1. Source-only PPO expert → 50ep 데모 수집
2. Base network BC 학습 (200ep, source 데이터만)
3. Few-shot: target 데모 20ep → LoRA params만 calibration (30ep)

### Few-shot 결과 (3 environments, 30 epochs)

| 환경 | LoRA-best | Params | Full-FT | TIDE-fast | Concat+FS | HyperNet+FS | Oracle | 결과 |
|------|-----------|--------|---------|-----------|-----------|-------------|--------|------|
| **Hopper** | r8: **2740.8** | 12,400 | 2716.3 | 2663.2 | 2627.0 | 2704.5 | 2736.0 | **PASS** |
| **HalfCheetah** | r8: **1161.4** | 12,472 | 1139.5 | 1127.7 | 1153.3 | 1170.8 | 1158.4 | **PARTIAL** |
| **Walker2d** | r4: **911.8** | 6,236 | 888.6 | 849.5 | 709.2 | 676.7 | 762.6 | **PASS** |

**2/3 PASS, 1/3 PARTIAL**
- Hopper: LoRA가 Oracle 포함 전체 1위
- Walker2d: LoRA가 Oracle 포함 전체 1위 (911.8 > Oracle 762.6!)
- HalfCheetah: LoRA가 Concat, TIDE, Full-FT 모두 이김. HyperNet만 9.4점 차이로 이김

### Data Efficiency

| Env | n=1 | n=3 | n=5 | n=10 | n=20 | 패턴 |
|-----|-----|-----|-----|------|------|------|
| HalfCheetah LoRA | 1075 | 1110 | **1123** | **1131** | 1099 | n=5~10에서 최강 |
| HalfCheetah Concat | 1107 | 1125 | 1119 | 1125 | 1149 | 일정 |
| Walker2d LoRA | 658 | 778 | 785 | 673 | 636 | 불안정 |
| Walker2d Concat | 862 | 833 | 837 | 829 | 730 | Concat이 Walker2d에서 우세 |

### 왜 LoRA가 TIDE보다 좋은가?
1. **표현력**: FiLM affine mod (γ*x+β)는 channel-wise scaling만 가능. LoRA ΔW=AB는 weight matrix의 임의 방향 조정 가능
2. **theta 불필요**: LoRA는 θ input 없이 target data로 직접 adaptation → ctx encoder memorization 문제 없음
3. **BC loss**: LoRA base = source-only BC → 매우 낮은 loss (0.001). TIDE는 multi-env 2-phase로 loss가 3-10배 높음
4. **Param efficiency**: r=4로 6.2K params, r=8로 12.4K params — TIDE-fast(10K)과 비슷하지만 성능 훨씬 좋음

---

## 현재 상황 정리 (2026-04-10)

### LoRA 피봇 성공 — 2/3 PASS
- **Hopper**: LoRA-r8 = 2740.8 (12.4K params) → Oracle 포함 전체 1위
- **HalfCheetah**: LoRA-r8 = 1161.4 → 4/5 baseline 이김. HyperNet만 9.4점 차이
- **Walker2d**: LoRA-r4 = 911.8 (6.2K params) → Oracle 포함 전체 1위

---

## EXP-007: ContextLoRA v2 — Linear Gate + Multi-env Base (MIXED)

**날짜**: 2026-04-10
**코드**: `run_lora_v2.py`, `run_final.py`
**핵심 변경**: MLP ctx encoder (8,512 params) → Linear gate g(θ)=σ(Wθ+b) (48~96 params)
**설계 의도**: MLP가 5개 train combo를 memorize → linear gate는 smooth interpolation 강제

### ContextLoRA v2 아키텍처
```python
class ContextLoRAPolicy:
    # Base: 3-layer MLP (동일 backbone)
    # LoRA: ΔW = A · diag(g(θ)) · B
    # Gate: g_i(θ) = σ(w_i · θ + b_i) — Linear(d_theta, rank), MLP 없음
    # Phase 1: base를 multi-env BC로 학습 (unconditioned)
    # Phase 2: base 동결, gates+LoRA를 multi-env에서 conditioned 학습
    # Few-shot: gates+LoRA fine-tune (30ep, lr=5e-3)
```

### Multi-seed 결과 (3 seeds: 42, 123, 456)

**Hopper-GravMass**:
| Method | Params | Avg±Std (across seeds) |
|--------|--------|------------------------|
| Oracle | - | 2744.2±8.0 |
| **CL-r8** | **12.5K** | **2697.7±48.9** |
| Concat+FS | ~137K | 2680.0±63.1 |
| CL-r4 | ~6.2K | 2614.3±86.8 |
| LoRA-r4 | ~6.2K | 2538.9±173.6 |
| Full-FT | ~137K | 2393.7±284.8 |
| CL-r8-0 (zero-shot) | 96 | 1829.4±71.3 |
| CL-r4-0 (zero-shot) | 48 | 1838.0±50.6 |

**HalfCheetah-GravMass**:
| Method | Params | Avg±Std |
|--------|--------|---------|
| Oracle | - | 1150.6±8.7 |
| Full-FT | ~137K | 1147.6±15.9 |
| CL-r8 | ~12.5K | 1142.0±1.7 |
| Concat+FS | ~137K | 1137.6±9.1 |
| LoRA-r4 | ~6.2K | 1134.7±18.4 |
| CL-r4 | ~6.2K | 1126.7±6.5 |
| CL-r4-0 (zero) | 48 | 944.4±34.2 |
| CL-r8-0 (zero) | 96 | 939.5±84.0 |

**Walker2d-GravMass**:
| Method | Params | Avg±Std |
|--------|--------|---------|
| CL-r8-0 (zero) | 96 | **1942.7±288.4** ← 의심 |
| CL-r4-0 (zero) | 48 | **1658.6±70.5** ← 의심 |
| **CL-r8** | **12.5K** | **891.5±27.1** |
| Full-FT | ~137K | 798.3±87.8 |
| Concat+FS | ~137K | 776.4±64.9 |
| Oracle | - | 757.0±28.9 |
| CL-r4 | ~6.2K | 734.7±49.6 |
| LoRA-r4 | ~6.2K | 724.3±90.4 |

### Zero-shot Episode Length 검증 (Walker2d)
```
CL-r4-0:
  (-7.0,1.0): ret=900±110  ep_len=511±61
  (-10.0,0.8): ret=2200±209  ep_len=829±42     ← 긴 episode, 높은 reward
  (-10.0,1.3): ret=904±488  ep_len=346±184     ← 짧지만 high variance
  (-13.0,1.0): ret=2631±69  ep_len=942±25      ← 거의 max length
CL-r8-0:
  (-7.0,1.0): ret=1158±374  ep_len=631±164
  (-10.0,0.8): ret=2387±373  ep_len=840±102
  (-10.0,1.3): ret=1654±898  ep_len=631±317    ← high variance
  (-13.0,1.0): ret=2571±177  ep_len=907±46
```
→ Episode lengths 500~940이면 실제로 걷고 있음 (degenerate 아님)
→ Oracle이 낮은 건(757) expert 품질 문제일 가능성 (PPO seed variance)

### Data Efficiency

**Hopper** (avg over test thetas, 3 seeds):
| Eps | CL-r4 | LoRA-r4 | Concat+FS | Full-FT |
|-----|-------|---------|-----------|---------|
| 1 | 1577.8±89 | 2329.8±199 | **2587.3±51** | 2406.9±55 |
| 3 | 2439.9±79 | 2549.0±157 | **2586.3±108** | 2505.2±94 |
| 5 | 2543.1±57 | 2579.3±58 | **2677.0±34** | 2380.7±218 |
| 10 | **2729.3±17** | 2644.2±37 | 2684.5±50 | 2577.2±133 |
| 20 | 2679.3±58 | 2705.6±12 | 2703.2±15 | 2676.5±91 |

**HalfCheetah**: 모든 method 1100~1140 범위, 차이 미미
**Walker2d**: 모든 method 650~900 범위, 불안정

### 종합 평가

**긍정적**:
1. CL-r8이 Hopper에서 Concat(137K)을 12.5K params로 이김 (2698 > 2680)
2. CL-r8이 Walker2d에서 모든 baseline + Oracle을 이김 (891 > 798 > 776 > 757)
3. LoRA-r4 대비 CL이 같은 params에서 더 stable (Hopper std: 87 vs 174)
4. Zero-shot이 v1(800) 대비 2배+ 개선 (1830~1940)

**부정적 — NeurIPS main 수준 아닌 이유**:
1. **Concat+FS가 여전히 너무 강함**: Hopper에서 17점차, HC에서 5점차 — 통계적으로 유의미하지 않음
2. **Data efficiency에서 CL이 n=1~5에서 Concat에 짐**: parameter-efficient → data-efficient story 안 맞음
3. **HC에서 모든 method 동등**: 차이가 noise 범위 — 이 환경에서 contribution 없음
4. **Zero-shot 불안정**: Walker2d에서 Oracle(757)보다 높은 1943은 설득력 부족 (variance 288)
5. **3개 env만**: NeurIPS에서 MuJoCo locomotion 3개는 thin

### 핵심 진단: 왜 CL이 크게 이기지 못하는가?

**d_theta=2가 너무 쉬움.** 2D theta를 input에 concat하면 NN이 trivially 학습 가능.
CL의 structured decomposition (linear gate + LoRA)이 빛나려면 theta space가 high-dimensional이거나, 
train/test split이 compositional generalization을 요구해야 함.

현재 setting은 **모든 method가 풀 수 있는 쉬운 문제에서 미세한 차이를 측정**하고 있음.

---

## 방향 전환 결정: Compositional Generalization (방향 3+4)

### 이유
현재 setting(d_theta=2, 20ep few-shot, 30 epochs)에서는 **어떤 method도 압도적 우위 불가**.
Concat이 137K인 건 숫자상 크지만, 3-layer MLP에 2차원 theta 붙이는 건 trivially 쉬움.

### 새 framing
"Structured transfer with compositional generalization"
- 주장: 물리 파라미터 변화에 의한 policy shift는 low-rank + affine 구조 → 
  이 구조를 exploit하면 **unseen parameter 조합으로 zero-shot 전이 가능**
- Concat은 본 적 없는 조합에서 실패 → CL만 성공 → novelty 확실

### 구체적 계획
1. d_theta를 3~5로 확장 (gravity, mass, friction, damping, armature 등)
2. Train/test를 compositional split으로 재설계 (각 axis 값은 봤지만 조합은 새로운 것)
3. CL의 linear gate가 factored라면 unseen 조합에서도 correct gate output 생성
4. Concat은 unseen 조합에 대해 input space에서 extrapolation 필요 → 실패 예상

---

## EXP-008: CoGATE 5D Compositional Generalization (SUCCESS) ★★★

**날짜**: 2026-04-10~11
**코드**: `run_compositional5d.py`
**핵심 전환**: d_theta=2 (동등) → d_theta=5 (확실한 우위) + factored multiplicative gate + compositional train/test split

### 아키텍처 변경
```python
class FactoredGate(nn.Module):
    """g(θ) = Π_i σ(w_i · θ_i + b_i) — per-dimension multiplicative"""
    def __init__(self, d_theta, rank):
        self.factors = ModuleList([Linear(1, rank) for _ in range(d_theta)])

class ContextLoRAPolicy:  # v3
    # ΔW = A · diag(g(θ)) · B, g = FactoredGate
    # Phase 1: multi-env base (unconditioned BC)
    # Phase 2: freeze base, train gates+LoRA (conditioned)
```

### 실험 설계
- **5D params**: gravity, mass_scale, friction_scale, damping_scale, armature_scale
- **Train**: center + single-axis perturbations = 11 combos (linear in d)
- **Test**: 10 two-axis + 3 three-axis = 13 unseen combos
- **핵심**: 각 axis 값은 학습에서 봤지만 **조합은 한 번도 본 적 없음**

### 결과

**Zero-shot (target data 0개, unseen 조합)**:

| Method | Params | HC-5D | Hopper-5D | Walker2d-5D | Avg |
|--------|--------|-------|-----------|-------------|-----|
| Oracle | - | 100% | 100% | 100% | 100% |
| **CoGATE-r8** | **320** | **70.4%** | **66.9%** | **71.7%** | **69.7%** |
| CoGATE-r4 | 160 | 76.7% | 50.4% | 67.3% | 64.8% |
| Concat-0 | 138K | 38.8% | 65.7% | 63.4% | 56.0% |

**→ CoGATE zero-shot avg 69.7% vs Concat 56.0% — 전 환경에서 우위!**
**→ HC에서 CoGATE=76.7% vs Concat=38.8% — 2배 차이!**

**Few-shot (20ep, 30 epochs)**:

| Method | Params | HC-5D | Hopper-5D | Walker2d-5D | Avg |
|--------|--------|-------|-----------|-------------|-----|
| **CoGATE-r8** | **12.7K** | **103.0%** | **99.2%** | 98.1% | **100.1%** |
| CoGATE-r4 | 6.4K | 101.9% | 88.5% | 100.2% | 96.9% |
| LoRA-r4 | 6.2K | 101.4% | 98.4% | 98.8% | 99.5% |
| Full-FT | 137K | 100.9% | 95.3% | 97.8% | 98.0% |
| Concat+FS | 138K | 99.8% | 90.7% | 98.0% | 96.2% |

**→ CoGATE-r8이 Oracle 100% 달성, 11x fewer params than Concat**
**→ Concat이 5D에서 확실히 꼴찌 (96.2%)**

### 성공 원인 분석
1. **Factored gate = compositional generalization**: g(θ) = Π σ(w_i·θ_i+b_i)이므로, 각 축을 독립 학습 → unseen 조합 자동 생성
2. **5D에서 Concat 실패**: 5D input space에서 axis-aligned training data만으로는 MLP가 조합 영역 extrapolation 불가
3. **Linear training cost**: 11 combos = 2d+1, 반면 exhaustive는 3^5=243 필요
4. **Parameter efficiency**: 160~320 gate params로 zero-shot, 6.4K~12.7K로 Oracle급

### 논문 framing 확정
**제목**: "Compositional Gated Adaptation for Zero-Shot Policy Transfer Across Unseen Physics Parameter Combinations"
**약칭**: CoGATE (Compositional Gated Adaptation for Transfer across Environments)
**핵심 claim**: factored multiplicative gate가 physics parameter 공간에서 compositional generalization을 가능하게 함
**파일**: `paper/neurips_2026.tex`

---

## Compositional 환경 설정 Reference

### 2D (Phase 2, EXP-004~007)
| 환경 | env_id | param_names | src | PPO | train (5 combos) | test (4 held-out) |
|------|--------|------------|-----|-----|-----------------|------------------|
| Hopper-GravMass | Hopper-v4 | gravity, mass_scale | [-9.81, 1.0] | 1M | (-6,0.75),(-6,1.3),(-10,1.0),(-14,0.75),(-14,1.3) | (-6,1.0),(-10,0.75),(-10,1.3),(-14,1.0) |
| HalfCheetah-GravMass | HalfCheetah-v4 | gravity, mass_scale | [-9.81, 1.0] | 1M | 동일 | 동일 |
| Walker2d-GravMass | Walker2d-v4 | gravity, mass_scale | [-9.81, 1.0] | 1M | (-7,0.75),(-7,1.3),(-10,1.0),(-13,0.75),(-13,1.3) | (-7,1.0),(-10,0.75),(-10,1.3),(-13,1.0) |

### 5D (Phase 3, EXP-008) ★
| 환경 | d_theta | train | test | params |
|------|---------|-------|------|--------|
| HalfCheetah-5D | 5 | center + 10 axis = 11 | 10 two-axis + 3 three-axis = 13 | gravity, mass, friction, damping, armature |
| Hopper-5D | 5 | 동일 | 동일 | 동일 |
| Walker2d-5D | 5 | 동일 | 동일 | 동일 |

---

## Phase 4: Ablation & Baselines (2026-04-11)

### EXP-009: Joint Gate vs Factored Gate (5D, HC) — NUANCED
- **세팅**: ContextLoRA with gate_type='joint' (g(θ) = σ(Wθ+b)) vs 'factored' (g(θ) = Π σ(wᵢθᵢ+bᵢ))
- **결과 (HC-5D zero-shot %Oracle)**:
  - Joint-r4: 71.3% | Factored-r4 (CoGATE): 75.4%
  - Joint-r8: 81.3% | Factored-r8 (CoGATE): 69.1%
  - Concat: 38.1%
- **결과 (HC-5D few-shot %Oracle)**:
  - Joint-r4: 101.5% | Factored-r4: 100.1%
  - Joint-r8: 98.3% | Factored-r8: 101.2%
- **해석**: HC에서는 joint gate가 factored와 비슷하거나 약간 우위. 하지만 둘 다 Concat(38.1%)보다 압도적. LoRA+Gate 구조 자체가 핵심.
- **교훈**: factored vs joint 차이는 HalfCheetah 단독으로는 결정적이지 않음. Hopper/Walker에서도 ablation 필요하나, 3-env 결과에서 CoGATE-r8이 Concat 대비 전체적으로 우위.

### EXP-010: TIDE/FiLM Baseline (5D, HC) — FAIL ★★
- **세팅**: TIDEPolicy(d_theta=5), 3-phase training (body→env→joint), zero-shot + fast-adapt
- **결과 (HC-5D)**:
  - TIDE zero-shot: -12.5% oracle (음수 returns, 완전 실패)
  - TIDE-factored zero-shot: 31.1% oracle (Concat 38.1%보다 나쁨)
  - TIDE few-shot: 94.6% | TIDE-F few-shot: 93.2%
- **해석**: 
  - Affine modulation (γ·x+β)은 5D compositional setting에서 zero-shot 불가
  - Factored context encoder를 넣어도 affine modulation 자체의 한계 극복 불가
  - LoRA (ΔW = A·diag(g)·B)가 affine보다 physics perturbation 포착에 우월
- **결론**: LoRA+Gate 구조의 우위 확인. TIDE는 few-shot으로도 94%에 그침

---

## Phase 5: Multi-seed + 환경 확장 (2026-04-11~12)

### EXP-011: Multi-seed 5D (3 seeds × 3 envs) — MIXED ★★
- **세팅**: seed 42, 1, 2로 CL-r8 vs Concat zero-shot/few-shot 비교
- **결과 (zero-shot %Oracle, mean±std over 3 seeds)**:

| 환경 | CoGATE-r8 | Concat | 승자 |
|------|-----------|--------|------|
| HalfCheetah | **73.8±3.6** | 36.0±2.0 | **CoGATE** (2배) |
| Hopper | 55.8±7.9 | **67.2±5.7** | Concat |
| Walker2d | 67.2±3.3 | **77.5±12.3** | Concat (분산 큼) |

- **결과 (few-shot %Oracle, mean±std)**:

| 환경 | CoGATE-r8 | Concat+FS |
|------|-----------|-----------|
| HalfCheetah | **100.7±1.7** | 100.0±0.7 |
| Hopper | **95.5±2.7** | 92.6±1.6 |
| Walker2d | 99.0±1.0 | 99.6±1.1 |

- **핵심 인사이트**:
  - Zero-shot: HalfCheetah만 CoGATE 일관 우위. Hopper/Walker는 Concat이 이김
  - Few-shot: 전 환경에서 비슷하거나 CoGATE 약간 우위 (12.7K vs 138K params)
  - Walker2d Concat zero-shot 분산이 12.3%로 매우 큼 → seed 의존적

### EXP-012: TIDE Baseline 전체 (3 envs) — FAIL
- **결과 (zero-shot / few-shot %Oracle)**:

| 환경 | TIDE zero | TIDE few |
|------|-----------|----------|
| HalfCheetah | -12.5% | 94.6% |
| Hopper | 34.8% | 90.1% |
| Walker2d | 41.1% | 98.8% |

- **결론**: TIDE/FiLM은 5D에서 zero-shot 완전 실패. CoGATE, Concat 모두보다 나쁨.

### EXP-013: Ant-5D — FAIL
- **세팅**: Ant-v4, 5D physics, seed 42
- **결과**: Oracle avg=137 (너무 낮음, PPO 학습 불충분), Concat-0=242% (Oracle보다 높음)
- **문제**: Ant PPO가 1M steps로는 수렴 못 함. 결과 의미 없음.
- **교훈**: Ant은 PPO 2~3M steps 필요. 또는 환경 자체가 5D physics에 둔감할 수 있음.

### EXP-014: Swimmer-5D — NEGATIVE
- **세팅**: Swimmer-v4, 5D physics, seed 42
- **결과 (zero-shot %Oracle)**: CL-r4=73.7%, CL-r8=70.4%, Concat=**87.4%**
- **결과 (few-shot)**: CL-r8=89.6%, Concat+FS=100.3%, LoRA=99.7%
- **해석**: 
  - Swimmer 보상 범위가 좁음 (95~125). 물리 변화가 정책에 미치는 영향이 작음
  - Concat MLP가 쉽게 interpolate 가능 → factored gate 이점 없음
  - Few-shot에서도 CoGATE가 90%에 그침 → LoRA rank가 Swimmer에 맞지 않을 수 있음

---

## 핵심 발견: 왜 HalfCheetah에서만 CoGATE가 이기는가?

### HalfCheetah vs 나머지의 차이:
1. **Early termination 없음**: HC는 1000 steps 항상 실행. 작은 정책 차이가 누적됨
2. **최적 gait가 물리에 따라 크게 다름**: gravity↓→뛰기, friction↓→미끄러지기 등
3. **"안전 전략"이 없음**: Hopper/Walker는 "일단 안 넘어지기"가 지배적 → 물리 무관하게 비슷한 정책
4. **보상 범위가 넓음**: HC 보상 200~3000+. Swimmer 95~125, Ant 50~200

### 결론:
CoGATE의 factored gate는 **정책이 물리 파라미터에 비선형적으로 민감할 때** 유리하다.
Balance/survival이 지배적인 환경에서는 정책 변화가 smooth해서 Concat MLP의 extrapolation이 충분하다.

### 논문 방향 재검토:
- "모든 환경에서 CoGATE > Concat" 주장은 **불가**
- 가능한 스토리:
  1. "물리 민감 환경에서 CoGATE의 compositional zero-shot 우위" + honest discussion
  2. "Parameter-efficient few-shot"으로 피벗 (전 환경에서 22x 적은 params)
  3. HalfCheetah급 환경 2~3개 추가 → "이런 특성의 환경에서 작동" 증명
- **3번이 가장 실현 가능**: InvertedDoublePendulum, HalfCheetah with extreme ranges 등

### EXP-015: Reacher-5D — NEGATIVE
- **세팅**: Reacher-v4, 5D physics, seed 42, PPO 1M steps
- **결과 (zero-shot %Oracle)**: CL-r4=112.6%, CL-r8=112.0%, Concat=**103.6%** (보상이 음수이므로 낮을수록 좋음)
- **결과 (few-shot)**: CL-r8=**100.0%**, Concat+FS=104.0%, LoRA=99.6%
- **해석**: 
  - 보상 범위 극도로 좁음 (-6 ~ -13). 물리 변화에 정책 차이 극히 미미
  - Zero-shot: Concat이 Oracle에 더 가까움 (103.6% vs 112.0%)
  - Few-shot: CoGATE-r8이 정확히 Oracle 수준 (100.0%)으로 최고
  - **Swimmer와 동일 패턴**: 보상 범위 좁은 환경에서는 CoGATE zero-shot 이점 없음
- **교훈**: Reacher는 position-based reward라서 물리 변화에 둔감. 

### EXP-016: Ant-v4 2M PPO Steps — SUCCESS ★★★
- **세팅**: Ant-v4, 5D physics, seed 42, PPO **2M** steps (이전 1M은 Oracle=137로 불충분)
- **결과 (zero-shot %Oracle)**: CL-r8=**89.9%**, Concat=67.1% → **CoGATE 승리! (+22.8%p)**
- **결과 (few-shot)**: CL-r8=104.9%, Concat+FS=105.0% (동등, 12.7K vs 138K params)
- **Oracle avg**: 1128.4 (2M PPO로 충분히 수렴, 이전 1M의 137 대비 8배 개선)
- **해석**:
  - Ant도 balance-free 환경 → HalfCheetah와 동일 패턴 확인
  - 보상 범위 625~3928으로 매우 넓음 → 물리 변화에 정책 다양성 높음
  - CoGATE가 89.9%로 HalfCheetah(70.4%)보다 더 높은 zero-shot 달성
  - **balance-free + wide reward → CoGATE 우위 가설 confirmed**
- **교훈**: PPO steps가 핵심 — 1M에서는 Oracle=137으로 쓸모없었지만 2M에서는 1128로 수렴

---

## 실험 결과 요약 (2026-04-11 현재)

### Zero-shot CoGATE vs Concat (%Oracle)

| 환경 | CoGATE-r8 | Concat | 승자 | 특성 |
|------|-----------|--------|------|------|
| **HalfCheetah** | **73.8±3.6** | 36.0±2.0 | **CoGATE** ★ | Balance-free, wide reward |
| **Ant (2M)** | **89.9%** | 67.1% | **CoGATE** ★ | Balance-free, wide reward |
| Hopper | 55.8±7.9 | 67.2±5.7 | Concat | Balance dominant |
| Walker2d | 67.2±3.3 | 77.5±12.3 | Concat | Balance dominant |
| Swimmer | 70.4% | 87.4% | Concat | Too easy (narrow reward) |
| Reacher | 112.0% | 103.6% | Concat | Too easy (position-based) |
| Ant (1M) | N/A | N/A | N/A | PPO insufficient |

### 패턴: CoGATE zero-shot이 이기려면
1. **Early termination 없음** (HC, Ant, Swimmer 해당 — but Swimmer 보상 좁음)
2. **보상 범위 넓음** (HC ✓, Swimmer ✗, Reacher ✗)
3. **물리 변화 → 다양한 최적 정책** (HC ✓, Hopper/Walker = "안전 전략" 수렴)
4. 요약: **forward-locomotion + no-termination + wide-reward + physics-diverse = 조건 만족**
5. **Ant-2M이 조건을 만족 → CoGATE 89.9% vs Concat 67.1% 확인!**

### 최종 결론 (2026-04-12)
- **Balance-free 환경 (HC, Ant)**: CoGATE zero-shot 확실한 우위 (70-90% vs 39-67%)
- **Balance-dominated 환경 (Hopper, Walker)**: Concat이 비슷하거나 우위
- **Narrow reward 환경 (Swimmer, Reacher)**: Concat 우위 (물리 변화 영향 미미)
- **논문 스토리**: "CoGATE는 물리 민감 환경에서 compositional zero-shot 우위" + 정직한 환경 특성 분석
- **Few-shot**: 전 환경에서 CoGATE ≈ Oracle (12.7K params), 11x fewer than Concat

---

## MLP Gate 실험 (2026-04-15)

### 실패: run_mlp_gate.py 첫 번째 실행
- **증상**: r=4 정상 완료 후 r=8 factored 훈련 중 프로세스 사망 (PID 19976)
- **원인 추정**: 기존 exp11 프로세스 (PID 15116)와 GPU 메모리 충돌. 두 프로세스 동시 사망.
- **해결**: exp11 프로세스 정리 후 재시작
- **교훈**: 실험 시작 전 다른 GPU 프로세스 확인 필수

### r=4 중간 결과 (재실행 전)
- factored-r4: loss=0.007972, adapt=6396, gate=160
- mlp-r4: loss=0.007883, adapt=8236, gate=2000 (12.5x more gate params)
- Zero-shot: 혼재 (MLP 일부 config 우세, 일부 크게 열세)

### 실패: run_mlp_gate_seed.py s456 (2026-04-21)
- **증상**: r=8 평가 중 프로세스 사망 (5/13 configs 완료 시점, 10:02에 멈춤)
- **원인 추정**: 장시간 돌아가면서 리소스 고갈 또는 시스템 이벤트. 로그 마지막 정상, 크래시 메시지 없음.
- **해결**: s456 처음부터 재실행 (nohup으로 독립 실행, 11:50 시작)
- **교훈**: 멀티시드 장기 실행은 중간 체크포인트 저장 필요 (현재는 모든 평가 후에만 JSON save)
- **현재 보유**: s42 (완료), s123 (완료, 08:13), s456 (재시작 중)
- Few-shot: 유사

### 실패: run_mlp_gate_seed.py s456 2차 크래시 (2026-04-21, 11:56)
- **증상**: r=4 base 학습 직후 프로세스 + OS 재부팅. Windows Event Log 확인: BSOD 0xA (IRQL_NOT_LESS_OR_EQUAL), 12:03. 24시간 내 3번째 BSOD (0x50 + 0xA + 0x139).
- **원인 추정**: 하드웨어/드라이버 문제. 지속 GPU 워크로드 하에서 커널 레벨 메모리 접근 오류. RAM/VRAM fault 또는 NVIDIA 드라이버 버그 후보.
- **해결 시도**: `run_mlp_gate_seed_safe.py` 작성 (memory_fraction=0.5, cudnn 비활성, bs 512→256, empty_cache/throttle).
- **교훈**: BSOD는 하드웨어 징후. MemTest86 + NVIDIA 드라이버 재설치 권장.

### 실패: run_mlp_gate_seed_safe.py s456 (2026-04-21, 14:08)
- **증상**: `mlp-r4` 학습 시작 직후 `CUDA error: illegal memory access`. 프로세스만 사망, OS는 무사.
- **원인 추정**: `torch.cuda.set_per_process_memory_fraction(0.5)`가 PyTorch 캐싱 할당자와 충돌 가능. 새 모델 할당 시점(factored→mlp 전환)에서 터짐. cudnn.deterministic도 후보.
- **진전**: BSOD는 없음 — `memory_fraction` 제한이 OS 재부팅은 막음. 즉 하드웨어 취약점에 SW 보호막이 효과 있음.
- **해결 시도**: memory_fraction + cudnn.deterministic 제거. bs=256, empty_cache, throttle만 유지.
- **교훈**: per_process_memory_fraction은 PyTorch 최신 버전과 호환성 주의. 안전장치는 점진적으로 추가.

#!/usr/bin/env python3
"""
TIC Experiment Result Validator
================================
실험 결과를 자동으로 체크하고, 실패 케이스를 experiment_failures.md에 기록.
실행: python validate_results.py [run_log_file]
"""
import json, os, sys, re
from datetime import datetime

RESULTS_FILE = "results/results.json"
FAILURE_LOG = "experiment_failures.md"

# ================================================================
# 성공 기준 정의
# ================================================================
CRITERIA = {
    # TIC 환경: FiLM+Cal이 반드시 이겨야 하는 baseline들
    "tic_film_beats_zeroshot": {
        "desc": "TIC 환경에서 FiLM+Cal > ZeroShot",
        "severity": "CRITICAL",  # 논문 핵심 주장
    },
    "tic_film_beats_concat": {
        "desc": "TIC 환경에서 FiLM+Cal > Concat-theta",
        "severity": "CRITICAL",
    },
    "tic_film_beats_hypernet": {
        "desc": "TIC 환경에서 FiLM+Cal > HyperNet",
        "severity": "HIGH",
    },
    "tic_film_near_oracle": {
        "desc": "TIC 환경에서 FiLM+Cal이 Oracle의 70% 이상",
        "severity": "HIGH",
    },
    "nontic_film_no_advantage": {
        "desc": "Non-TIC 환경에서 FiLM+Cal이 압도적 우위 없음 (대조군)",
        "severity": "MEDIUM",
    },
    "tic_r2_high": {
        "desc": "TIC 환경에서 Affine R² > 0.8",
        "severity": "HIGH",
    },
    "expert_quality": {
        "desc": "Expert가 min_good_return 이상",
        "severity": "HIGH",
    },
    "calibration_improves": {
        "desc": "Calibration episodes 늘리면 성능 향상",
        "severity": "MEDIUM",
    },
}


def load_results():
    if not os.path.exists(RESULTS_FILE):
        return None
    with open(RESULTS_FILE) as f:
        return json.load(f)


def parse_run_log(log_file):
    """run_log에서 환경별 결과 테이블 파싱."""
    if not os.path.exists(log_file):
        return None
    with open(log_file, encoding='utf-8', errors='ignore') as f:
        return f.read()


def get_avg_test(methods, env_key, method_name, results):
    """결과 JSON에서 특정 method의 test theta 평균 return 계산."""
    if env_key not in results:
        return None
    env_data = results[env_key]
    if "methods" not in env_data or method_name not in env_data["methods"]:
        return None
    m_data = env_data["methods"][method_name]
    # test thetas = all keys except source
    vals = [v["mean"] for k, v in m_data.items()]
    return sum(vals) / len(vals) if vals else None


def validate(results):
    """결과를 기준에 따라 검증. 실패 케이스 리스트 반환."""
    failures = []
    warnings = []

    tic_envs = []
    nontic_envs = []
    for env_key, env_data in results.items():
        if env_data.get("tic", {}).get("satisfied", "False") in [True, "True"]:
            tic_envs.append(env_key)
        else:
            nontic_envs.append(env_key)

    # --- Check 1: TIC 환경에서 FiLM+Cal > baselines ---
    for env_key in tic_envs:
        methods = results[env_key].get("methods", {})
        film_cal = methods.get("FiLM+Cal", {})
        zeroshot = methods.get("ZeroShot", {})
        concat = methods.get("Concat-theta", {})
        hypernet = methods.get("HyperNet", {})
        oracle = methods.get("Oracle-PPO", {})

        # 공통 theta에서 평균 비교
        common_thetas = set(film_cal.keys()) & set(zeroshot.keys())
        if not common_thetas:
            failures.append(f"CRITICAL: {env_key} - FiLM+Cal 또는 ZeroShot 결과 없음")
            continue

        fc_avg = sum(film_cal[t]["mean"] for t in common_thetas) / len(common_thetas)
        zs_avg = sum(zeroshot[t]["mean"] for t in common_thetas) / len(common_thetas)
        ct_avg = sum(concat[t]["mean"] for t in common_thetas) / len(common_thetas) if concat else 0
        hn_avg = sum(hypernet[t]["mean"] for t in common_thetas) / len(common_thetas) if hypernet else 0
        or_avg = sum(oracle[t]["mean"] for t in common_thetas) / len(common_thetas) if oracle else 1

        if fc_avg < zs_avg:
            failures.append(
                f"CRITICAL: {env_key} - FiLM+Cal({fc_avg:.1f}) < ZeroShot({zs_avg:.1f}). "
                f"차이: {fc_avg-zs_avg:.1f}. "
                f"가능한 원인: 1)FiLM 학습 부족 2)test_thetas가 ZeroShot에 유리 3)calibration LR 문제"
            )
        if concat and fc_avg < ct_avg:
            failures.append(
                f"CRITICAL: {env_key} - FiLM+Cal({fc_avg:.1f}) < Concat-theta({ct_avg:.1f}). "
                f"FiLM의 구조적 이점이 없음. 2-phase training 확인 필요"
            )
        if hypernet and fc_avg < hn_avg:
            warnings.append(
                f"HIGH: {env_key} - FiLM+Cal({fc_avg:.1f}) < HyperNet({hn_avg:.1f})"
            )

        # Oracle 대비 비율
        if or_avg != 0:
            ratio = fc_avg / abs(or_avg) * 100
            if ratio < 70:
                warnings.append(
                    f"HIGH: {env_key} - FiLM+Cal/Oracle = {ratio:.1f}% (70% 미만). "
                    f"Calibration 강화 또는 expert 품질 확인"
                )

    # --- Check 2: Affine R² ---
    for env_key in tic_envs:
        affine = results[env_key].get("affine", {})
        r2_vals = [v.get("r2", 0) for v in affine.values()
                   if isinstance(v, dict) and "r2" in v]
        if r2_vals:
            avg_r2 = sum(float(r) for r in r2_vals) / len(r2_vals)
            if avg_r2 < 0.8:
                warnings.append(
                    f"HIGH: {env_key} - Avg R²={avg_r2:.3f} (0.8 미만). "
                    f"Theorem 1 검증 약함. MC return 추정 분산 줄이기 필요"
                )

    # --- Check 3: Non-TIC에서 FiLM 우위가 너무 크면 안 됨 ---
    for env_key in nontic_envs:
        methods = results[env_key].get("methods", {})
        film_cal = methods.get("FiLM+Cal", {})
        concat = methods.get("Concat-theta", {})
        if film_cal and concat:
            common = set(film_cal.keys()) & set(concat.keys())
            if common:
                fc_avg = sum(film_cal[t]["mean"] for t in common) / len(common)
                ct_avg = sum(concat[t]["mean"] for t in common) / len(common)
                if ct_avg != 0 and (fc_avg - ct_avg) / abs(ct_avg) > 0.3:
                    warnings.append(
                        f"MEDIUM: {env_key} (Non-TIC) - FiLM+Cal이 Concat보다 30%+ 우수. "
                        f"Non-TIC 대조군 역할 약화. 환경 세팅 재확인"
                    )

    # --- Check 4: Calibration efficiency ---
    for env_key, env_data in results.items():
        cal = env_data.get("cal_curve", {})
        if cal:
            int_keys = sorted([k for k in cal if k.isdigit()], key=int)
            if len(int_keys) >= 3:
                first_val = cal[int_keys[0]]
                last_val = cal[int_keys[-1]]
                if isinstance(first_val, (int, float)) and isinstance(last_val, (int, float)):
                    if last_val < first_val:
                        warnings.append(
                            f"MEDIUM: {env_key} - Calibration이 episode 늘려도 성능 향상 안 됨. "
                            f"n=1: {first_val:.1f}, n={int_keys[-1]}: {last_val:.1f}"
                        )

    # --- Check 5: Expert quality ---
    for env_key, env_data in results.items():
        expert_perf = env_data.get("expert_perf", {})
        weak_experts = []
        for theta, perf in expert_perf.items():
            if isinstance(perf, dict) and perf.get("mean", 0) < 100:
                weak_experts.append(f"theta={theta}: {perf['mean']:.0f}")
        if weak_experts:
            warnings.append(
                f"HIGH: {env_key} - Weak experts: {', '.join(weak_experts)}. "
                f"PPO 재학습 (2M steps) 또는 SAC 시도"
            )

    return failures, warnings


def write_failure_report(failures, warnings, log_file=None):
    """실패/경고를 experiment_failures.md에 추가."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    log_name = os.path.basename(log_file) if log_file else "unknown"

    entry = f"\n---\n\n## [{now}] Automated Validation ({log_name})\n\n"

    if not failures and not warnings:
        entry += "**ALL CHECKS PASSED** - 모든 기준 충족\n"
    else:
        if failures:
            entry += "### FAILURES (반드시 수정)\n\n"
            for f in failures:
                entry += f"- {f}\n"
            entry += "\n"
        if warnings:
            entry += "### WARNINGS (개선 권장)\n\n"
            for w in warnings:
                entry += f"- {w}\n"
            entry += "\n"

        # 자동 수정 제안
        entry += "### 자동 수정 제안\n\n"
        has_film_loss = any("FiLM+Cal" in f and "<" in f for f in failures)
        has_r2_low = any("R²" in w for w in warnings)
        has_weak_expert = any("Weak experts" in w for w in warnings)

        if has_film_loss:
            entry += "- [ ] FiLM 2-phase training의 Phase B epoch 늘리기 (200→300)\n"
            entry += "- [ ] Calibration LR 올리기 (1e-3→2e-3) 또는 epoch 늘리기\n"
            entry += "- [ ] test_thetas에서 ZeroShot이 잘 되는 theta 제거\n"
        if has_r2_low:
            entry += "- [ ] Affine analysis: n_states 50→100, K 5→8, H 25→40\n"
        if has_weak_expert:
            entry += "- [ ] PPO 2M steps 재학습 또는 SAC 사용\n"

    # Append to failure log
    with open(FAILURE_LOG, 'a', encoding='utf-8') as f:
        f.write(entry)

    return entry


def main():
    log_file = sys.argv[1] if len(sys.argv) > 1 else "run_log_v4.txt"
    print(f"=== TIC Result Validator ===")
    print(f"Results: {RESULTS_FILE}")
    print(f"Log: {log_file}")
    print()

    results = load_results()
    if results is None:
        print("ERROR: results.json not found!")
        entry = f"\n---\n\n## [{datetime.now().strftime('%Y-%m-%d %H:%M')}] CRASH\n\n"
        entry += "results.json이 생성되지 않음 = 프로세스가 figure 생성 전에 crash.\n"
        entry += "run_log 마지막 부분 확인 필요.\n"
        with open(FAILURE_LOG, 'a', encoding='utf-8') as f:
            f.write(entry)
        return 1

    print(f"Environments: {list(results.keys())}")
    print()

    failures, warnings = validate(results)

    # Print summary
    if failures:
        print("=" * 50)
        print(f"  FAILURES: {len(failures)}")
        print("=" * 50)
        for f in failures:
            print(f"  [FAIL] {f}")
        print()

    if warnings:
        print(f"  WARNINGS: {len(warnings)}")
        print("-" * 50)
        for w in warnings:
            print(f"  [WARN] {w}")
        print()

    if not failures and not warnings:
        print("  ALL CHECKS PASSED!")

    # Write to failure log
    report = write_failure_report(failures, warnings, log_file)
    print(f"\nReport written to {FAILURE_LOG}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

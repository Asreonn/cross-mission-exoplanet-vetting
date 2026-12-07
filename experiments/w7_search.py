#!/usr/bin/env python3
"""W7 -- Optuna TPE hyper-parameter search over the LightGBM meta-model.

Objective (scalarised so the ROC guardrail cannot be traded away):
    score = R@P0.99 + 0.25 * PR-AUC - 10 * max(0, baseline_auc - 0.002 - auc)

Search: 40 TPE trials at 2 seeds (42, 1337), then the top 3 at 3 seeds. Writes the
full harness record to experiments/reports/w7_hyperparameter.json and keeps a
crash-recoverable trial log in _w7_progress.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "harness"))
from harness import Harness, baseline, evaluate, lgbm_factory  # noqa: E402

OUT = REPO / "experiments" / "reports"
PROGRESS = OUT / "_w7_progress.json"
FINAL_JSON = OUT / "w7_hyperparameter.json"

SEARCH_SEEDS = (42, 1337)
FINAL_SEEDS = (42, 1337, 2023)
BASE_AUC = 0.9807
GUARD_TOL = 0.002
N_TRIALS = 40
TIMEOUT_S = 3300

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest(trial: optuna.Trial) -> dict:
    return dict(
        num_leaves=trial.suggest_categorical("num_leaves", [7, 15, 31, 63]),
        max_depth=trial.suggest_categorical("max_depth", [3, 4, 5, 6, 8, -1]),
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.08, log=True),
        n_estimators=trial.suggest_categorical("n_estimators", [600, 1000, 1500, 2500]),
        min_child_samples=trial.suggest_categorical("min_child_samples", [5, 10, 20, 40, 80]),
        subsample=trial.suggest_categorical("subsample", [0.6, 0.7, 0.8, 0.9, 1.0]),
        colsample_bytree=trial.suggest_categorical("colsample_bytree", [0.5, 0.6, 0.8, 1.0]),
        reg_alpha=trial.suggest_categorical("reg_alpha", [0, 0.05, 0.5, 5]),
        reg_lambda=trial.suggest_categorical("reg_lambda", [0, 0.1, 1, 10]),
        class_weight=trial.suggest_categorical("class_weight", ["balanced", "none"]),
    )


def to_factory(params: dict):
    p = dict(params)
    cw = p.pop("class_weight")
    return lgbm_factory(**p, class_weight=None if cw == "none" else cw)


def pooled_mean(per_seed: list, metric: str) -> float:
    vals = [row[metric] for run in per_seed for row in run if row["scope"] == "ALL"]
    return float(np.mean(vals))


def score_config(h: Harness, params: dict, seeds) -> dict:
    factory = to_factory(params)
    per_seed = []
    for s in seeds:
        per_seed.append(evaluate(h.frame, h.oof(factory, s), with_ci=False))
    r99 = pooled_mean(per_seed, "recall_at_p990")
    pr = pooled_mean(per_seed, "pr_auc")
    auc = pooled_mean(per_seed, "roc_auc")
    pen = 10.0 * max(0.0, BASE_AUC - GUARD_TOL - auc)
    return {
        "params": params,
        "seeds": list(seeds),
        "r99": r99,
        "pr_auc": pr,
        "roc_auc": auc,
        "guard_penalty": pen,
        "score": r99 + 0.25 * pr - pen,
    }


def main() -> None:
    t_start = time.time()
    h = Harness()
    print(f"rows={len(h.frame)} features={len(h.feature_names)}", flush=True)

    print("== baseline @ 3 seeds ==", flush=True)
    base = baseline(h, seeds=FINAL_SEEDS)
    base_spread = base["seed_spread"]["ALL.recall_at_p990"]
    print(f"baseline R@P99 mean={base_spread['mean']:.4f} std={base_spread['std']:.4f}",
          flush=True)

    trials_log: list[dict] = []
    if PROGRESS.exists():
        trials_log = json.loads(PROGRESS.read_text()).get("trials", [])

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        t0 = time.time()
        rec = score_config(h, params, SEARCH_SEEDS)
        rec["trial"] = trial.number
        rec["elapsed_s"] = round(time.time() - t0, 1)
        trials_log.append(rec)
        PROGRESS.write_text(json.dumps(
            {"baseline_spread": base_spread, "trials": trials_log}, indent=2, default=float))
        print(f"trial {trial.number:02d} score={rec['score']:.4f} r99={rec['r99']:.4f} "
              f"pr={rec['pr_auc']:.4f} auc={rec['roc_auc']:.4f} ({rec['elapsed_s']}s)",
              flush=True)
        return rec["score"]

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=10)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({
        "num_leaves": 15, "max_depth": 5, "learning_rate": 0.015,
        "n_estimators": 1500, "min_child_samples": 10, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_alpha": 0.05, "reg_lambda": 0.1,
        "class_weight": "balanced",
    })
    study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT_S)

    print(f"\nsearch done: {len(study.trials)} trials in "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)

    # rank unique configs by search score, take top 3
    ranked = sorted(trials_log, key=lambda r: r["score"], reverse=True)
    top, seen = [], set()
    for r in ranked:
        key = json.dumps(r["params"], sort_keys=True)
        if key not in seen:
            seen.add(key)
            top.append(r)
        if len(top) == 3:
            break

    print("\n== top-3 @ 3 seeds ==", flush=True)
    for i, r in enumerate(top):
        name = f"w7_top{i + 1}"
        h.run(name, to_factory(r["params"]), seeds=FINAL_SEEDS, with_ci=True,
              note=json.dumps(r["params"]))
        top[i]["final_name"] = name
        top[i]["final"] = h.results[-1]["metrics_mean_vector"]
        top[i]["final_seed_spread"] = h.results[-1]["seed_spread"]

    h.save(FINAL_JSON)
    payload = json.loads(FINAL_JSON.read_text())
    payload["search"] = {
        "sampler": "optuna TPE seed=42 n_startup=10",
        "search_seeds": list(SEARCH_SEEDS),
        "final_seeds": list(FINAL_SEEDS),
        "objective": "r99 + 0.25*pr_auc - 10*max(0, 0.9807-0.002-roc_auc)",
        "n_trials_requested": N_TRIALS,
        "n_trials_done": len(study.trials),
        "baseline_spread": base_spread,
        "trials": trials_log,
        "top3": top,
    }
    FINAL_JSON.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nsaved {FINAL_JSON}", flush=True)
    print(h.table().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

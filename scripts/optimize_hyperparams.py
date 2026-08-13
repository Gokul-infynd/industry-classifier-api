"""
Bayesian hyperparameter search (Optuna, TPE sampler) over
(top_k_keywords, top_k_vector, min_match_score, non_curated_discount),
run separately for mpnet and gte-base against the cache built by
build_optimization_cache.py. Pure replay -- no model calls, no Qdrant
queries -- so each trial is near-instant and we can afford hundreds of them.

Replay logic is an exact match of TaxonomyVectorService.classify() in
main.py: per-keyword min-score filter -> dedup by sub_industry -> rank-decay
-> aggregate by sub_industry -> highest score wins. Scored against sector-
level ground truth (accuracy = fraction of the 21 test cases where the
predicted sector matches).
"""

import json

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

with open("/tmp/optimization_cache.json") as f:
    CACHE = json.load(f)

CURRENT_DEFAULTS = {"top_k_keywords": 20, "top_k_vector": 12, "min_match_score": 0.42, "non_curated_discount": 0.5}


def classify_one(model_hits_per_keyword, weights, top_k_keywords, top_k_vector, min_match_score, non_curated_discount):
    n = min(top_k_keywords, len(weights))
    sub_scores = {}
    sub_best = {}

    for i in range(n):
        weight = weights[i]
        hits = model_hits_per_keyword[i][:top_k_vector]

        deduped, seen = [], set()
        for hit in hits:
            if hit["score"] < min_match_score:
                continue
            sub = hit["sub_industry"]
            if sub in seen:
                continue
            seen.add(sub)
            deduped.append(hit)

        for rank, hit in enumerate(deduped, start=1):
            sub = hit["sub_industry"]
            discount = 1.0 if hit.get("curated", True) else non_curated_discount
            contrib = hit["score"] * weight * discount / rank
            sub_scores[sub] = sub_scores.get(sub, 0.0) + contrib
            if sub not in sub_best or hit["score"] > sub_best[sub]["_score"]:
                sub_best[sub] = {"sector": hit["sector"], "_score": hit["score"]}

    if not sub_scores:
        return "Unknown"
    best_sub = max(sub_scores.items(), key=lambda kv: kv[1])[0]
    return sub_best[best_sub]["sector"] or "Unknown"


def score_config(model_name, top_k_keywords, top_k_vector, min_match_score, non_curated_discount):
    correct = 0
    for name, case in CACHE.items():
        hits_per_kw = case["models"][model_name]
        weights = case["weights"]
        pred = classify_one(hits_per_kw, weights, top_k_keywords, top_k_vector, min_match_score, non_curated_discount)
        if pred == case["ground_truth"]:
            correct += 1
    return correct / len(CACHE)


def optimize_model(model_name, n_trials=200):
    def objective(trial):
        top_k_keywords = trial.suggest_int("top_k_keywords", 5, 40)
        top_k_vector = trial.suggest_int("top_k_vector", 3, 25)
        min_match_score = trial.suggest_float("min_match_score", 0.25, 0.60)
        non_curated_discount = trial.suggest_float("non_curated_discount", 0.1, 1.0)
        return score_config(model_name, top_k_keywords, top_k_vector, min_match_score, non_curated_discount)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


def main():
    print(f"Cache: {len(CACHE)} test cases\n")

    for model_name in ("mpnet", "gte-base", "industry-clf"):
        baseline = score_config(model_name, **CURRENT_DEFAULTS)
        print(f"=== {model_name} ===")
        print(f"  Baseline (current defaults {CURRENT_DEFAULTS}): {baseline:.3f} ({round(baseline*len(CACHE))}/{len(CACHE)})")

        study = optimize_model(model_name, n_trials=200)
        print(f"  Best found: {study.best_value:.3f} ({round(study.best_value*len(CACHE))}/{len(CACHE)})")
        print(f"  Best params: {study.best_params}")

        # Show which cases flip between baseline and best config
        best = study.best_params
        print("  Per-case diff (baseline -> best):")
        for name, case in CACHE.items():
            gt = case["ground_truth"]
            base_pred = classify_one(case["models"][model_name], case["weights"], **CURRENT_DEFAULTS)
            best_pred = classify_one(case["models"][model_name], case["weights"],
                                      best["top_k_keywords"], best["top_k_vector"],
                                      best["min_match_score"], best["non_curated_discount"])
            if base_pred != best_pred:
                marker_base = "OK" if base_pred == gt else "X"
                marker_best = "OK" if best_pred == gt else "X"
                print(f"    {name[:50]:<50} gt={gt!r:30} base=[{marker_base}]{base_pred!r:25} best=[{marker_best}]{best_pred!r}")
        print()


if __name__ == "__main__":
    main()

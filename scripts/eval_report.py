"""
Build the evaluation report from responses_all.json.

Because the DB labels are LLM-generated against a *different, more granular*
taxonomy than ours, a plain exact-match accuracy would be meaningless and
unfair. The report therefore measures:

  1. SECTOR accuracy  -- map each LLM industry to one of our 20 sectors
     (exact industry-name match against the clean taxonomy first, else the
     sector of the most-similar taxonomy industry by embedding), then compare
     to our predicted sector.
  2. INDUSTRY semantic similarity -- cosine between the LLM industry label
     and our predicted industry (same taxonomy problem, softer metric).
  3. SUB-INDUSTRY semantic similarity -- cosine between the LLM sub_industry
     and our predicted sub_industry; also exact-match rate as a bonus.
  4. Per-sector breakdown + worst matches + per-company verdicts CSV.

Writes:
  evaluation/report.md            human-readable report
  evaluation/report.json          machine-readable metrics
  evaluation/verdicts.csv         one row per company (LLM vs ours)
"""
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
TAXONOMY = os.path.join(BASE_DIR, "dataset", "master_taxonomy_unique.csv")

CURATED = "all-mpnet-base-v2"  # same model the API uses
MODEL = None


def embed(texts):
    global MODEL
    if MODEL is None:
        MODEL = SentenceTransformer(os.path.join(BASE_DIR, "models", CURATED))
    return MODEL.encode(list(texts), batch_size=256, show_progress_bar=False)


def load_taxonomy_sector_map():
    """LLM industry -> our sector, via exact industry-name match against the
    clean taxonomy; fallback = sector of most-similar taxonomy industry."""
    import csv as _csv
    industry_to_sectors = defaultdict(Counter)
    industry_rows = {}
    with open(TAXONOMY, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            ind = (row.get("industry") or "").strip()
            sec = (row.get("sector") or "").strip()
            if ind and sec:
                industry_to_sectors[ind.lower()].update([sec])
                industry_rows.setdefault(ind.lower(), []).append((ind, sec))
    return {k: v.most_common(1)[0][0] for k, v in industry_to_sectors.items()}, industry_rows


def main():
    with open(os.path.join(EVAL_DIR, "responses_all.json"), encoding="utf-8") as f:
        results = json.load(f)

    ok = [r for r in results if r.get("prediction", {}).get("sector")]
    print(f"Total results: {len(results)}, with sector: {len(ok)}")

    # ---- build LLM-industry -> sector map ----
    exact_map, industry_rows = load_taxonomy_sector_map()
    llm_industries = sorted({r["llm_industry"] for r in ok})
    llm_sec_exact = {i: exact_map.get(i.lower()) for i in llm_industries}
    missing = [i for i in llm_industries if not llm_sec_exact.get(i)]
    print(f"LLM industries: {len(llm_industries)}, exact-mapped: {len(llm_industries) - len(missing)}, missing: {missing}")

    # embed-based fallback for missing industries: nearest taxonomy industry's sector
    if missing:
        tax_inds = sorted({ind for inds in industry_rows.values() for ind, _ in inds})
        tax_vecs = embed(tax_inds)
        miss_vecs = embed(missing)
        for i, v in zip(missing, miss_vecs):
            sims = (tax_vecs @ v) / (np.linalg.norm(tax_vecs, axis=1) * np.linalg.norm(v) + 1e-9)
            best = int(np.argmax(sims))
            llm_sec_exact[i] = exact_map.get(tax_inds[best].lower()) or "Unknown"
            print(f"  fallback map: {i!r} -> {llm_sec_exact[i]} (via {tax_inds[best]!r}, cos={sims[best]:.3f})")

    # ---- per-row metrics ----
    rows = []
    for r in ok:
        pred = r["prediction"]
        llm_ind, llm_sub = r["llm_industry"], r["llm_sub_industry"]
        llm_sec = llm_sec_exact.get(llm_ind, "Unknown")
        rows.append({
            "domain": r["domain"], "company": r["company_name"],
            "llm_industry": llm_ind, "llm_sub_industry": llm_sub,
            "llm_sector_mapped": llm_sec,
            "pred_sector": pred["sector"], "pred_industry": pred["industry"],
            "pred_sub_industry": pred["sub_industry"],
            "confidence": pred.get("confidence"), "ambiguous": pred.get("ambiguous"),
            "sector_match": llm_sec == pred["sector"],
            "error": pred.get("error"),
        })

    # ---- embeddings for semantic comparison ----
    ind_pairs = [(r["llm_industry"], r["pred_industry"]) for r in rows]
    sub_pairs = [(r["llm_sub_industry"], r["pred_sub_industry"]) for r in rows]
    all_a = [a for a, _ in ind_pairs] + [a for a, _ in sub_pairs]
    all_b = [b for _, b in ind_pairs] + [b for _, b in sub_pairs]
    va = embed(all_a)
    vb = embed(all_b)
    n = len(ind_pairs)
    ind_cos = [(va[i] @ vb[i]) / (np.linalg.norm(va[i]) * np.linalg.norm(vb[i]) + 1e-9) for i in range(n)]
    sub_cos = [(va[n + i] @ vb[n + i]) / (np.linalg.norm(va[n + i]) * np.linalg.norm(vb[n + i]) + 1e-9) for i in range(n)]
    for i, r in enumerate(rows):
        r["industry_cosine"] = round(float(ind_cos[i]), 4)
        r["sub_industry_cosine"] = round(float(sub_cos[i]), 4)
        r["sub_industry_exact"] = r["llm_sub_industry"].strip().lower() == r["pred_sub_industry"].strip().lower()

    # ---- aggregate metrics ----
    n = len(rows)
    sector_acc = sum(1 for r in rows if r["sector_match"]) / n
    ind_mean = float(np.mean(ind_cos))
    sub_mean = float(np.mean(sub_cos))
    sub_exact = sum(1 for r in rows if r["sub_industry_exact"]) / n
    ind_ge065 = sum(1 for c in ind_cos if c >= 0.65) / n
    sub_ge060 = sum(1 for c in sub_cos if c >= 0.60) / n

    # per-LLM-industry sector accuracy
    by_ind = defaultdict(list)
    for r in rows:
        by_ind[r["llm_industry"]].append(r["sector_match"])
    ind_breakdown = {k: (sum(v), len(v)) for k, v in by_ind.items()}

    # sector confusion
    confusion = Counter((r["llm_sector_mapped"], r["pred_sector"]) for r in rows if not r["sector_match"])

    # worst matches
    worst = sorted(rows, key=lambda r: r["sub_industry_cosine"])[:10]
    best = sorted(rows, key=lambda r: -r["sub_industry_cosine"])[:10]

    # ---- write files ----
    metrics = {
        "n_companies": n,
        "sector_accuracy": round(sector_acc, 4),
        "industry_cosine_mean": round(ind_mean, 4),
        "sub_industry_cosine_mean": round(sub_mean, 4),
        "sub_industry_exact_match_rate": round(sub_exact, 4),
        "industry_cosine_ge_0.65": round(ind_ge065, 4),
        "sub_industry_cosine_ge_0.60": round(sub_ge060, 4),
        "ambiguous_share": round(sum(1 for r in rows if r["ambiguous"]) / n, 4),
        "per_llm_industry_sector_accuracy": {k: round(a / c, 3) for k, (a, c) in ind_breakdown.items()},
        "sector_confusion_top": [{"llm_sector": a, "pred_sector": b, "count": c}
                                 for (a, b), c in confusion.most_common(10)],
    }
    with open(os.path.join(EVAL_DIR, "report.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)

    with open(os.path.join(EVAL_DIR, "verdicts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- markdown report ----
    lines = []
    A = lines.append
    A("# Live evaluation report — industry classifier vs DB LLM labels\n")
    A(f"- Companies evaluated: **{n}** (from `company_profile_35k`, joined to `company_profile` for text)")
    A(f"- API: `https://aiproxy.infynd.com/classify/bulk`, batch size 10")
    A(f"- DB labels are LLM-generated against a **different, more granular taxonomy**; "
      "plain exact-match accuracy is not a fair metric, so the report measures "
      "sector accuracy (LLM industry mapped into our 20 sectors) plus semantic "
      "similarity at industry and sub-industry level.\n")
    A("## Headline numbers\n")
    A(f"| Metric | Value |")
    A(f"|---|---|")
    A(f"| **Sector accuracy** (LLM industry mapped → our sector) | **{sector_acc:.1%}** |")
    A(f"| Industry semantic similarity (mean cosine) | {ind_mean:.3f} |")
    A(f"| Sub-industry semantic similarity (mean cosine) | {sub_mean:.3f} |")
    A(f"| Sub-industry exact match rate | {sub_exact:.1%} |")
    A(f"| Industry cosine ≥ 0.65 | {ind_ge065:.1%} |")
    A(f"| Sub-industry cosine ≥ 0.60 | {sub_ge060:.1%} |")
    A(f"| Predictions flagged `ambiguous` | {metrics['ambiguous_share']:.1%} |")
    A("")
    A("## Sector accuracy by LLM industry\n")
    A("| LLM industry | correct / total | accuracy |")
    A("|---|---|---|")
    for k, (a, c) in sorted(ind_breakdown.items(), key=lambda kv: -kv[1][1]):
        A(f"| {k} | {a}/{c} | {a / c:.0%} |")
    A("")
    A("## Sector confusion (LLM-mapped sector → our predicted sector)\n")
    A("| LLM sector | Our sector | count |")
    A("|---|---|---|")
    for (a, b), c in confusion.most_common(12):
        A(f"| {a} | {b} | {c} |")
    A("")
    A("## Best sub-industry semantic matches\n")
    A("| domain | LLM sub-industry | Our sub-industry | cosine |")
    A("|---|---|---|---|")
    for r in best[:10]:
        A(f"| {r['domain']} | {r['llm_sub_industry']} | {r['pred_sub_industry']} | {r['sub_industry_cosine']} |")
    A("")
    A("## Worst sub-industry semantic matches\n")
    A("| domain | LLM sub-industry | Our sub-industry | cosine | LLM industry | Our sector |")
    A("|---|---|---|---|---|---|")
    for r in worst[:10]:
        A(f"| {r['domain']} | {r['llm_sub_industry']} | {r['pred_sub_industry']} | {r['sub_industry_cosine']} "
          f"| {r['llm_industry']} | {r['pred_sector']} |")
    A("")
    A("## Methodology & caveats\n")
    A("- DB `industry`/`sub_industry` were generated by an LLM (not from our pipeline) "
      "and use a different label set, so cosine similarity is the primary comparison; "
      "sector accuracy uses our best-effort mapping of each LLM industry into the 20-sector vocabulary.")
    A("- `ambiguous` predictions (winner margin < 5%) are provisional by design; "
      "they should be reviewed before being treated as errors.")
    A("- Full per-company data: `verdicts.csv`; raw API responses: `responses/batch_*.json`.")

    with open(os.path.join(EVAL_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nReport written: {os.path.join(EVAL_DIR, 'report.md')}")
    print(f"Sector accuracy: {sector_acc:.1%} | ind cosine {ind_mean:.3f} | sub cosine {sub_mean:.3f} | sub exact {sub_exact:.1%}")


if __name__ == "__main__":
    main()

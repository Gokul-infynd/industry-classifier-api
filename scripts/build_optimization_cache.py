"""
Precomputes everything needed for hyperparameter search so the optimizer
loop itself is pure Python replay (no model calls, no Qdrant queries):

For each test case: extract keywords once (generous top_k=40, model-
independent since it's spaCy/NER based). For each model (mpnet, gte-base)
and each keyword: query Qdrant once with a generous limit (25) and cache
the raw hits (sub_industry/industry/sector/curated/score). Optimization
trials then just slice/filter this cached data for different
(top_k_keywords, top_k_vector, min_match_score, non_curated_discount)
combinations -- the same replay logic as TaxonomyVectorService.classify(),
just operating on cached hits instead of live queries.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from main import KeywordExtractor, QDRANT_HOST, QDRANT_PORT

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPNET_PATH = os.path.join(BASE_DIR, "models", "all-mpnet-base-v2")
GTE_PATH = os.path.join(BASE_DIR, "models", "thenlper_gte-base")

MPNET_COLLECTION = "industry_classifier_taxonomy"
GTE_COLLECTION = "compare_gte_base_temp"

MAX_KEYWORDS = 40
MAX_VECTOR_HITS = 25

GROUND_TRUTH = {
    "Tryfan (expect Luxury Real Estate)": "Real Estate",
    "Clay GTM SaaS (expect IT/Data, not Clay & Clay Products)": "Information Technology",
    "CNC Manufacturing (expect Precision Engineering)": "Manufacturing & Industrials",
    "Swiss Banking (expect Financial Services/Private Banking)": "Financial Services",
    "Italian Restaurant (expect Hospitality/Restaurants)": "Hospitality",
    "Law Firm (expect Professional Services/Legal)": "Professional Services",
    "Healthcare Clinic": "Healthcare",
    "E-commerce Fashion Retail": "Retail",
    "Cloud DevOps Platform": "Information Technology",
    "Automotive Dealership": "Automotive",
    "Renewable Energy Solar": "Manufacturing & Industrials",
    "K-12 Private School": "Education",
    "Nonprofit Charity": "Public Sector & Government",
    "Construction Company": "Construction & Materials",
    "Freight Logistics": "Transportation & Logistics",
    "Agriculture Farming": "Agriculture & Farming",
    "Media Publishing": "Media, Publishing & Entertainment",
    "Fitness Gym": "Healthcare",  # was "Hospitality" -- wrong label; gyms live under Healthcare after the dataset cleanup
    "Insurance Provider": "Financial Services",
    "Commercial Real Estate": "Real Estate",
    "Veterinary Clinic": "Healthcare",
}


def main():
    with open("/tmp/model_compare_cases.json") as f:
        cases = json.load(f)

    missing = set(cases) - set(GROUND_TRUTH)
    if missing:
        raise SystemExit(f"Missing ground truth for: {missing}")

    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    extractor = KeywordExtractor()

    print("Loading mpnet...")
    mpnet = SentenceTransformer(MPNET_PATH)
    print("Loading gte-base...")
    gte = SentenceTransformer(GTE_PATH)

    cache = {}
    for name, content in cases.items():
        print(f"Processing: {name}")
        kws = extractor.extract(content, top_k=MAX_KEYWORDS)  # [(phrase, weight), ...] already sorted desc
        keywords = [kw for kw, _ in kws]
        weights = [w for _, w in kws]

        case_cache = {"ground_truth": GROUND_TRUTH[name], "keywords": keywords, "weights": weights, "models": {}}

        for model_name, model, collection in [("mpnet", mpnet, MPNET_COLLECTION), ("gte-base", gte, GTE_COLLECTION)]:
            vectors = model.encode(keywords).tolist() if keywords else []
            per_keyword_hits = []
            for vector in vectors:
                hits = qdrant.query_points(collection_name=collection, query=vector, limit=MAX_VECTOR_HITS).points
                per_keyword_hits.append([
                    {
                        "score": hit.score,
                        "sub_industry": hit.payload.get("sub_industry", ""),
                        "industry": hit.payload.get("industry", ""),
                        "sector": hit.payload.get("sector", ""),
                        "curated": hit.payload.get("curated", True),
                    }
                    for hit in hits
                ])
            case_cache["models"][model_name] = per_keyword_hits

        cache[name] = case_cache

    out_path = "/tmp/optimization_cache.json"
    with open(out_path, "w") as f:
        json.dump(cache, f)
    print(f"\nCache written to {out_path} ({len(cache)} cases)")


if __name__ == "__main__":
    main()

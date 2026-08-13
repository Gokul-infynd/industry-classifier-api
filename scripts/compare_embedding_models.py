"""
One-off comparison: all-mpnet-base-v2 (current production model) vs.
thenlper/gte-base (candidate). Builds a temporary Qdrant collection with the
candidate model's embeddings of the same taxonomy CSV (cosine scores aren't
comparable across different embedding spaces, so each model needs its own
index), classifies the same test contents through both using the identical
scoring logic (per-keyword dedup + rank-decay + MIN_MATCH_SCORE floor), and
prints them side by side. Does not touch production; cleans up after itself.
"""

import csv
import json
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from main import KeywordExtractor, QDRANT_HOST, QDRANT_PORT, TAXONOMY_CSV_PATH, TOP_K_KEYWORDS, TOP_K_VECTOR_MATCHES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPNET_PATH = os.path.join(BASE_DIR, "models", "all-mpnet-base-v2")
GTE_PATH = os.path.join(BASE_DIR, "models", "thenlper_gte-base")
MPNET_COLLECTION = "industry_classifier_taxonomy"  # existing production collection, read-only here
GTE_TEMP_COLLECTION = "compare_gte_base_temp"

NON_CURATED_DISCOUNT = 0.5
MIN_MATCH_SCORE = 0.42


def index_taxonomy(qdrant: QdrantClient, model: SentenceTransformer, collection_name: str):
    if qdrant.collection_exists(collection_name):
        qdrant.delete_collection(collection_name)
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=model.get_sentence_embedding_dimension(), distance=Distance.COSINE),
    )
    records = []
    with open(TAXONOMY_CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sub = (row.get("sub_industry") or "").strip()
            ind = (row.get("industry") or "").strip()
            sec = (row.get("sector") or "").strip()
            sic_desc = (row.get("sic_description") or "").strip()
            name = sub or ind or sec
            if not name:
                continue
            embed_text = f"{name}: {sic_desc}" if sic_desc else name
            records.append({"embed_text": embed_text, "sub_industry": sub, "industry": ind, "sector": sec, "curated": bool(sic_desc)})

    batch_size = 256
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        vectors = model.encode([r["embed_text"] for r in batch]).tolist()
        points = [
            PointStruct(id=uuid.uuid4().hex, vector=v, payload={k: r[k] for k in ("sub_industry", "industry", "sector", "curated")})
            for r, v in zip(batch, vectors)
        ]
        qdrant.upsert(collection_name=collection_name, points=points)
    return len(records)


def classify(qdrant: QdrantClient, model: SentenceTransformer, collection_name: str, keyword_scores: List[Tuple[str, float]], top_k: int) -> Dict[str, str]:
    if not keyword_scores:
        return {"sector": "Unknown", "industry": "Unknown", "sub_industry": "Unknown"}
    keywords = [kw for kw, _ in keyword_scores]
    vectors = model.encode(keywords).tolist()

    sub_scores: Dict[str, float] = {}
    sub_best: Dict[str, Dict[str, Any]] = {}
    for (_, weight), vector in zip(keyword_scores, vectors):
        hits = qdrant.query_points(collection_name=collection_name, query=vector, limit=top_k).points
        deduped, seen = [], set()
        for hit in hits:
            if hit.score < MIN_MATCH_SCORE:
                continue
            sub = hit.payload.get("sub_industry", "")
            if sub in seen:
                continue
            seen.add(sub)
            deduped.append(hit)
        for rank, hit in enumerate(deduped, start=1):
            sub = hit.payload.get("sub_industry", "")
            discount = 1.0 if hit.payload.get("curated", True) else NON_CURATED_DISCOUNT
            contrib = hit.score * weight * discount / rank
            sub_scores[sub] = sub_scores.get(sub, 0.0) + contrib
            if sub not in sub_best or hit.score > sub_best[sub]["_score"]:
                sub_best[sub] = {**hit.payload, "_score": hit.score}

    if not sub_scores:
        return {"sector": "Unknown", "industry": "Unknown", "sub_industry": "Unknown"}
    best_sub = max(sub_scores.items(), key=lambda kv: kv[1])[0]
    p = sub_best[best_sub]
    return {"sector": p.get("sector") or "Unknown", "industry": p.get("industry") or "Unknown", "sub_industry": best_sub or "Unknown"}


def main():
    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    print("Loading mpnet (production)...")
    mpnet = SentenceTransformer(MPNET_PATH)
    print("Loading gte-base (candidate)...")
    gte = SentenceTransformer(GTE_PATH)

    print(f"Indexing taxonomy with gte-base into temp collection '{GTE_TEMP_COLLECTION}'...")
    t0 = time.time()
    n = index_taxonomy(qdrant, gte, GTE_TEMP_COLLECTION)
    print(f"Indexed {n} rows in {time.time()-t0:.1f}s")

    extractor = KeywordExtractor()

    with open("/tmp/model_compare_cases.json") as f:
        cases = json.load(f)

    for name, content in cases.items():
        kws = extractor.extract(content, top_k=TOP_K_KEYWORDS)
        mpnet_result = classify(qdrant, mpnet, MPNET_COLLECTION, kws, TOP_K_VECTOR_MATCHES)
        gte_result = classify(qdrant, gte, GTE_TEMP_COLLECTION, kws, TOP_K_VECTOR_MATCHES)
        print(f"\n=== {name} ===")
        print(f"  mpnet   : {mpnet_result}")
        print(f"  gte-base: {gte_result}")

    print(f"\nCleaning up temp collection '{GTE_TEMP_COLLECTION}'...")
    qdrant.delete_collection(GTE_TEMP_COLLECTION)
    print("Done.")


if __name__ == "__main__":
    main()

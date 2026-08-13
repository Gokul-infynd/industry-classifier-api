"""
Indexes the taxonomy CSV with sampathkethineedi/industry-classification's
pooled embeddings into a temp Qdrant collection, then extends
/tmp/optimization_cache.json with this model's per-keyword hits for all 21
benchmark cases (reusing the keywords/weights already cached -- keyword
extraction is model-independent).
"""

import csv
import json
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from industry_classifier_embedder import MeanPoolingEmbedder
from main import QDRANT_HOST, QDRANT_PORT, TAXONOMY_CSV_PATH

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sampathkethineedi_industry-classification")
COLLECTION = "compare_industry_clf_temp"
MAX_VECTOR_HITS = 25


def index_taxonomy(qdrant, model, collection_name):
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

    batch_size = 64
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        vectors = model.encode([r["embed_text"] for r in batch])
        points = [
            PointStruct(id=uuid.uuid4().hex, vector=v, payload={k: r[k] for k in ("sub_industry", "industry", "sector", "curated")})
            for r, v in zip(batch, vectors)
        ]
        qdrant.upsert(collection_name=collection_name, points=points)
        if i % 640 == 0:
            print(f"  {i}/{len(records)}")
    return len(records)


def main():
    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    print("Loading sampathkethineedi/industry-classification (base, mean-pooled)...")
    model = MeanPoolingEmbedder(MODEL_PATH)

    print(f"Indexing taxonomy into '{COLLECTION}'...")
    t0 = time.time()
    n = index_taxonomy(qdrant, model, COLLECTION)
    print(f"Indexed {n} rows in {time.time()-t0:.1f}s")

    with open("/tmp/optimization_cache.json") as f:
        cache = json.load(f)

    for name, case in cache.items():
        keywords = case["keywords"]
        vectors = model.encode(keywords) if keywords else []
        per_keyword_hits = []
        for vector in vectors:
            hits = qdrant.query_points(collection_name=COLLECTION, query=vector, limit=MAX_VECTOR_HITS).points
            per_keyword_hits.append([
                {"score": hit.score, "sub_industry": hit.payload.get("sub_industry", ""),
                 "industry": hit.payload.get("industry", ""), "sector": hit.payload.get("sector", ""),
                 "curated": hit.payload.get("curated", True)}
                for hit in hits
            ])
        case["models"]["industry-clf"] = per_keyword_hits
        print(f"  cached: {name}")

    with open("/tmp/optimization_cache.json", "w") as f:
        json.dump(cache, f)
    print("\nExtended /tmp/optimization_cache.json with 'industry-clf' model.")


if __name__ == "__main__":
    main()

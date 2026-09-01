"""
Rebuild the Qdrant taxonomy collection from an enriched taxonomy CSV.

Deletes the existing collection (so stale/dirty rows can't linger) and
reindexes it using the exact same logic as main.py's
TaxonomyVectorService._index_taxonomy_csv -- both paths share
main.taxonomy_point_specs(), so the live startup indexer and this script can
never drift apart.

Each taxonomy row becomes 1 anchor point (`f"{sub_industry}: {sic_description}"`,
curated = has description) PLUS one point per stored keyword phrase (bare
phrase, curated = True) -- so a keyword-enriched row maps to ~21 points. All
points share the row's payload; `point_type` ("anchor"|"keyword") distinguishes
them for later per-type weighting.

Usage:
    .venv/bin/python scripts/reindex_taxonomy.py [path/to/enriched.csv]

Default: dataset/master_taxonomy_enriched.csv (the LLM-cleaned + keyword-
enriched source of truth produced by scripts/enrich_taxonomy_llm.py).
"""

import csv
import os
import sys
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from main import (  # noqa: E402
    MODEL_CACHE_DIR,
    QDRANT_COLLECTION,
    QDRANT_HOST,
    QDRANT_PORT,
    EMBEDDING_MODEL,
    taxonomy_point_specs,
)

ENRICHED_CSV = os.path.join(BASE_DIR, "dataset", "master_taxonomy_enriched.csv")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else ENRICHED_CSV
    if not os.path.exists(csv_path):
        raise SystemExit(f"Enriched CSV not found: {csv_path}")

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    specs = taxonomy_point_specs(rows)
    n_anchors = sum(1 for s in specs if s["point_type"] == "anchor")
    n_keywords = len(specs) - n_anchors

    print(f"Loaded {len(rows)} rows from {os.path.basename(csv_path)}")
    print(f"  -> {len(specs)} points ({n_anchors} anchors + {n_keywords} keyword points)")

    print(f"Loading {EMBEDDING_MODEL}...")
    local_path = os.path.join(MODEL_CACHE_DIR, EMBEDDING_MODEL.replace("/", "_"))
    model = SentenceTransformer(local_path)

    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    print(f"Dropping collection '{QDRANT_COLLECTION}'...")
    if qdrant.collection_exists(QDRANT_COLLECTION):
        qdrant.delete_collection(QDRANT_COLLECTION)

    print(f"Creating collection '{QDRANT_COLLECTION}'...")
    qdrant.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=model.get_embedding_dimension(), distance=Distance.COSINE),
    )

    print(f"Indexing {len(specs)} points...")
    batch_size = 256
    for i in range(0, len(specs), batch_size):
        batch = specs[i:i + batch_size]
        vectors = model.encode([s["embed_text"] for s in batch]).tolist()
        points = [
            PointStruct(
                id=uuid.uuid4().hex, vector=v,
                payload={
                    "sub_industry": s["sub_industry"], "industry": s["industry"],
                    "sector": s["sector"], "curated": s["curated"],
                    "sic_code": s["sic_code"], "sic_description": s["sic_description"],
                    "point_type": s["point_type"],
                },
            )
            for s, v in zip(batch, vectors)
        ]
        qdrant.upsert(collection_name=QDRANT_COLLECTION, points=points)
        print(f"  {min(i + batch_size, len(specs))}/{len(specs)}")

    info = qdrant.get_collection(QDRANT_COLLECTION)
    print(f"\nDone. Collection '{QDRANT_COLLECTION}' now has {info.points_count} points.")


if __name__ == "__main__":
    main()

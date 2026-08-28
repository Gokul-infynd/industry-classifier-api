"""
Rebuild the Qdrant taxonomy collection from a cleaned taxonomy CSV.

Deletes the existing collection (so stale/dirty rows can't linger) and
reindexes it using the same indexing logic as main.py's
TaxonomyVectorService._index_taxonomy_csv, pointed at the cleaned file.

Usage:
    .venv/bin/python scripts/reindex_taxonomy.py [path/to/cleaned.csv]

Default: dataset/master_taxonomy_unique.csv (the canonical source of truth,
which scripts/clean_taxonomy.py regenerates as master_taxonomy_clean.csv --
copy that over the canonical file after running the cleanup).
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
)

CLEAN_CSV = os.path.join(BASE_DIR, "dataset", "master_taxonomy_unique.csv")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CLEAN_CSV
    if not os.path.exists(csv_path):
        raise SystemExit(f"Clean CSV not found: {csv_path}")

    records = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sub = (row.get("sub_industry") or "").strip()
            ind = (row.get("industry") or "").strip()
            sec = (row.get("sector") or "").strip()
            sic_desc = (row.get("sic_description") or "").strip()
            name = sub or ind or sec
            if not name:
                continue
            embed_text = f"{name}: {sic_desc}" if sic_desc else name
            records.append({
                "embed_text": embed_text, "sub_industry": sub, "industry": ind,
                "sector": sec, "curated": bool(sic_desc),
                "sic_code": (row.get("sic_code") or "").strip(),
                "sic_description": sic_desc,
            })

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

    print(f"Indexing {len(records)} rows...")
    batch_size = 256
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        vectors = model.encode([r["embed_text"] for r in batch]).tolist()
        points = [
            PointStruct(
                id=uuid.uuid4().hex, vector=v,
                payload={
                    "sub_industry": r["sub_industry"], "industry": r["industry"],
                    "sector": r["sector"], "curated": r["curated"],
                    "sic_code": r["sic_code"], "sic_description": r["sic_description"],
                },
            )
            for r, v in zip(batch, vectors)
        ]
        qdrant.upsert(collection_name=QDRANT_COLLECTION, points=points)
        print(f"  {min(i + batch_size, len(records))}/{len(records)}")

    info = qdrant.get_collection(QDRANT_COLLECTION)
    print(f"\nDone. Collection '{QDRANT_COLLECTION}' now has {info.points_count} points.")


if __name__ == "__main__":
    main()

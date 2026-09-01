"""
Benchmark: does the keyword-point index (after) beat anchor-only (before)?

Compares classification quality across three Qdrant collections:
  before  = anchor-only points from master_taxonomy_unique.csv (old sectors, no keywords)
  anchor  = anchor-only points from master_taxonomy_enriched.csv (corrected sectors, no keywords)
  after   = live industry_classifier_taxonomy (corrected sectors + keyword points)

Runs the SAME 20 labeled content cases through the real KeywordExtractor +
TaxonomyVectorService scoring path (what /classify and /classify/bulk call),
against each collection, and reports sector/sub-industry accuracy, confidence,
ambiguity, and (for 'after') how much of the winning evidence came from keyword
points vs anchor points.
"""
import csv
import json
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as tax_main  # noqa: E402
from main import (  # noqa: E402
    KeywordExtractor,
    TaxonomyVectorService,
    TOP_K_KEYWORDS,
    taxonomy_point_specs,
)
from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_COL = tax_main.QDRANT_COLLECTION

# (content, expected_sector, expected_sub_industry)
CASES = [
    ("Our practice outsources insurance claims processing, reimbursement coordination, claim denial appeals and medical coding accuracy to a specialist billing company.",
     "Healthcare", "Medical Billing Service"),
    ("We manufacture wheelchairs, walking aids, patient lift systems and mobility scooters for medical use.",
     "Healthcare", "Mobility Equipment"),
    ("We provide irrigation system design, soil analysis testing and crop yield optimization for agricultural clients.",
     "Agriculture & Farming", "Agricultural Engineers"),
    ("Fine jewelry crafting, gemstone setting and custom gold ring production.",
     "Consumer Goods & Services", "Jewelry"),
    ("Aluminium stockholding and metal distribution services supplying sheet, plate and extrusion stock.",
     "Manufacturing & Industrials", "Aluminium Stockholders"),
    ("Stamp auctions, philatelic valuations and coin dealing.",
     "Retail", "Stamp and coin auctions, dealing and valuations"),
    ("British food wholesale, UK food distribution and wholesale tea and biscuits.",
     "Retail", "Wholesale British Food"),
    ("High pressure washing, driveway cleaning and building facade washing services.",
     "Professional Services", "Power/Pressure Washing Services"),
    ("We machine custom precision components, tool and die making, and CNC turning for industrial clients.",
     "Manufacturing & Industrials", "Precision Engineers"),
    ("A boutique law firm specializing in corporate mergers, acquisitions and commercial contracts.",
     "Professional Services", None),  # sector-level case (legal rows are fragmented)
    ("Boutique hotel offering conference facilities, wedding venue hire and guest accommodation.",
     "Hospitality", None),  # sector-level case (hotel rows are fragmented)
    ("Vehicle servicing, MOT testing and car repair workshop for all makes.",
     "Automotive", "Motor Vehicle Repair"),
    ("Physiotherapy and sports injury rehabilitation clinic.",
     "Healthcare", "Human Physiotherapy"),
    ("Chartered accountancy, tax preparation and bookkeeping for small businesses.",
     "Professional Services", "Chartered Accountancy & Business Advisory"),
    ("Turf and soil contracting, landscaping supplies and ground works for construction projects.",
     "Construction & Materials", "Turf & Soil Contractors & Supplies"),
    ("General and cosmetic dentistry practice offering teeth whitening and dental implants.",
     "Healthcare", "General Dentistry"),
    ("Electrical contractor offering domestic and commercial electrical installation services.",
     "Construction & Materials", "Electrician"),
    ("Digital marketing agency offering SEO, social media and content marketing services.",
     "Marketing & Advertising", "Digital Marketing"),
    ("We operate gravel pits, sand pits and mining of clays and kaolin.",
     "Construction & Materials", "Sand, Gravel & Other Construction Aggregates"),
    ("Family-run restaurant serving wood-fired sourdough pizza and Italian cuisine.",
     "Hospitality", "Sourdough Pizza"),
]


def build_anchor_only(name, csv_path, model, qdrant):
    if qdrant.collection_exists(name):
        qdrant.delete_collection(name)
    qdrant.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=model.get_embedding_dimension(), distance=Distance.COSINE),
    )
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    specs = [s for s in taxonomy_point_specs(rows) if s["point_type"] == "anchor"]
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
        qdrant.upsert(collection_name=name, points=points)
    print(f"[bench] built {name}: {len(specs)} anchor points from {os.path.basename(csv_path)}")


def main():
    extractor = KeywordExtractor()
    service = TaxonomyVectorService()
    qdrant = QdrantClient(host=tax_main.QDRANT_HOST, port=tax_main.QDRANT_PORT)
    model = service.model

    # build the two comparison collections
    build_anchor_only("cmp_before_anchor",
                      os.path.join(BASE, "dataset", "master_taxonomy_unique.csv"), model, qdrant)
    build_anchor_only("cmp_after_anchor",
                      os.path.join(BASE, "dataset", "master_taxonomy_enriched.csv"), model, qdrant)

    collections = [
        ("BEFORE (old sectors, anchors only)", "cmp_before_anchor"),
        ("ANCHOR (new sectors, anchors only)", "cmp_after_anchor"),
        ("AFTER (new sectors + keyword points)", LIVE_COL),
    ]

    results = {}
    for label, col in collections:
        tax_main.QDRANT_COLLECTION = col
        n = len(CASES)
        sec_ok = sub_ok = 0
        confs, margins, amb = [], [], 0
        kw_evidence = an_evidence = 0
        for content, exp_sec, exp_sub in CASES:
            kws = extractor.extract(content, top_k=TOP_K_KEYWORDS, domain=None)
            res = service.classify(kws, include_details=True)
            if res["sector"] == exp_sec:
                sec_ok += 1
            if exp_sub is not None and res["sub_industry"] == exp_sub:
                sub_ok += 1
            confs.append(res["confidence"])
            margins.append(res["winner_margin"])
            amb += 1 if res["ambiguous"] else 0
            for m in res.get("details", {}).get("top_matches", []):
                if m.get("point_type") == "keyword":
                    kw_evidence += 1
                else:
                    an_evidence += 1
        results[label] = {
            "sector_acc": sec_ok / n, "sub_acc": sub_ok / sum(1 for c in CASES if c[2]),
            "avg_conf": sum(confs) / n, "avg_margin": sum(margins) / n,
            "ambiguous": amb, "kw_evidence": kw_evidence, "anchor_evidence": an_evidence,
        }

    print("\n" + "=" * 88)
    print(f"{'index':52} {'sector%':>8} {'sub%':>6} {'conf':>6} {'margin':>7} {'amb':>4} {'kw/anchor evidence':>18}")
    print("=" * 88)
    for label, _ in collections:
        r = results[label]
        ev = f"{r['kw_evidence']}/{r['anchor_evidence']}" if "AFTER" in label else "-"
        print(f"{label:52} {r['sector_acc']*100:7.1f}% {r['sub_acc']*100:5.1f}% {r['avg_conf']:6.3f} {r['avg_margin']:7.3f} {r['ambiguous']:4d} {ev:>18}")
    print("=" * 88)

    # per-case detail for BEFORE vs AFTER
    print("\nPer-case (sector | sub_industry)  BEFORE -> AFTER")
    tax_main.QDRANT_COLLECTION = "cmp_before_anchor"
    before = []
    for content, _, _ in CASES:
        kws = extractor.extract(content, top_k=TOP_K_KEYWORDS, domain=None)
        before.append(service.classify(kws, include_details=False))
    tax_main.QDRANT_COLLECTION = LIVE_COL
    after = []
    for content, _, _ in CASES:
        kws = extractor.extract(content, top_k=TOP_K_KEYWORDS, domain=None)
        after.append(service.classify(kws, include_details=False))
    for i, ((content, exp_sec, exp_sub), b, a) in enumerate(zip(CASES, before, after)):
        mark = "OK " if a["sector"] == exp_sec else "XX "
        print(f"{mark}#{i+1:02d} exp={exp_sec:28} before={b['sector']:28} after={a['sector']:28} "
              f"(conf {a['confidence']:.2f}, {a['resolution']})")
    print("\n[done]")


if __name__ == "__main__":
    main()

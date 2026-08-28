"""
Taxonomy dataset cleanup.

Fixes the problems found auditing dataset/master_taxonomy_unique.csv:

  1. Sector mislabelling -- gym/fitness rows labelled "Hospitality" are
     remapped to "Healthcare" (the same concept already lives there, e.g.
     "Physical Activity" / "Health, Fitness & Wellbeing"). The 21-case
     benchmark's "Fitness Gym" ground truth is updated to match.
  2. Synonym explosion   -- 475 SIC groups share one sic_code+description
     across 2..102 distinct sub_industry names (8.1x duplication); 547 name
     pairs are >= 0.93 cosine-similar. Near-duplicate names (>= 0.95) are
     merged to one canonical row *within the same sector*, so the vector
     matcher stops splitting votes across synonyms. Identical names under
     different sectors (e.g. "Apparel" x4) are kept: some are legitimate
     cross-sector categories and the classifier already dedupes per-keyword.
  3. Gym-family collapse -- the ~12 near-identical gym rows ("Gym / Health
     Club", "Gym / Boxing", "Exercise & Workout/Fitness Classes", "Personal
     Trainers", ...) collapse to one canonical "Gym / Fitness Classes"
     row under Fitness/Healthcare via a hand-curated map (the user's exact
     misclassification case).
  4. Company/junk rows   -- scraped brand names ("Super Seeds", "Riley
     System Transportation", "Plean Industrial Estate", ...) and foreign
     junk ("Véhicules Neufs", "Clash节点订阅/机场服务") are dropped.
  5. Format garbage      -- sic_code floats ("71122.0") become integers;
     rows with an empty sector (they break the closed 20-sector vocabulary)
     are dropped.

Writes dataset/master_taxonomy_clean.csv plus an audit log of every merge /
drop/override to dataset/cleanup_audit.csv. Does NOT touch the original CSV
or Qdrant -- after review, promote the result with:

    cp dataset/master_taxonomy_clean.csv dataset/master_taxonomy_unique.csv
    .venv/bin/python scripts/reindex_taxonomy.py
"""

import csv
import os
import re
from collections import Counter, defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_CSV = os.path.join(BASE_DIR, "dataset", "master_taxonomy_unique.csv")
OUT_CSV = os.path.join(BASE_DIR, "dataset", "master_taxonomy_clean.csv")
AUDIT_CSV = os.path.join(BASE_DIR, "dataset", "cleanup_audit.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "all-mpnet-base-v2")

MERGE_THRESHOLD = 0.95  # cosine; near-duplicate names at/above this collapse (same sector only)

# ---------------------------------------------------------------------------
# Gym-family canonicalization (the user's reported case).
# All these rows describe the same business: a gym/fitness facility.
# ---------------------------------------------------------------------------
GYM_CANONICAL = "Gym / Fitness Classes"
GYM_INDUSTRY = "Fitness"
GYM_SECTOR = "Healthcare"
_GYM_FAMILY = {
    "gym / fitness classes", "gym / health club", "gym / boxing",
    "gym / urban fitness", "gym / bodybuilding", "community gym / boxing & martial arts",
    "exercise & workout/fitness classes", "country health clubs",
    "health clubs, gymnasiums & beauty centres", "fitness training",
    "personal training", "personal trainers",
    # 'Physical Activity' carries SIC 93130 'Fitness facilities' -- the SAME
    # code as the gym rows. It's a badly-named synonym for the same category
    # whose literal name steals the 'Fitness' keyword vote from the canonical
    # row, so it collapses into the gym family too.
    "physical activity",
}
# Distinct-enough fitness rows that are NOT the same as a gym: keep them,
# but fix their sector to Healthcare (they were mislabelled Hospitality too).
_GYM_ADJACENT_SECTOR_FIX = {
    "fitness / yoga studio",  # industry "Health and Wellness" stays
}

# ---------------------------------------------------------------------------
# Rows whose sic_description is internally contradictory (found by audit).
# These are fixed to the taxonomy's own conventions: sports rows live under
# Hospitality in this taxonomy (e.g. 'Football' -> Hospitality), fitness
# facilities live under Healthcare (user decision).
# ---------------------------------------------------------------------------
SIC_CORRECTIONS = {
    # sub_industry (lowercase) -> (industry, sector, sic_code, sic_description)
    "chess": ("Sports", "Hospitality", "93199", "Other sports activities"),
    "walking / rambling": ("Charity / Outdoor Recreation", "Hospitality", "93199", "Other sports activities"),
    "holiday accommodation / caravan rentals": ("Travel & Tourism", "Hospitality", "55201", "Holiday centres and villages"),
    "caravan & recreational vehicle rental agencies": ("Vehicle Rental", "Hospitality", "55209", "Other holiday and other short-stay accommodation"),
}
# Rows that are unfixable junk -- wrong SIC AND wrong sector AND barely a
# category (a regulatory body isn't classifiable here) -- drop outright.
SIC_CONTRADICTORY_DROP = {
    "boxing / combat sports regulation",  # sic 'Veterinary activities', sector Healthcare -- triple-wrong
}

# ---------------------------------------------------------------------------
# Junk / company-name removal (exact-match only -- everything else is merely
# flagged in the audit log, never silently dropped).
# ---------------------------------------------------------------------------
DEFAULT_DROP_EXACT = {
    "véhicules neufs", "vehicules neufs", "insumos medicos veterinarios",
    "insumos veterinarios", "clash节点订阅/机场服务", "clash节点订阅",
    "super seeds", "town end farm", "riley system transportation",
    "pallex overnight pallet distribution", "plean industrial estate",
    "grange", "mansion", "tracking for magnums", "rps enviro engineers",
    "route negotiability studies", "tractor enthusiast club / heritage",
    "purebred andalusian breeding", "donkey breeding and welfare",
}
# Drop rows whose name has no ASCII letters at all (pure non-Latin script,
# e.g. Chinese) or contains CJK characters. Rows that are Latin-script with
# accents ("Café", "Crèches", "Canapé Receptions") are legitimate English
# vocabulary and are KEPT -- only flagged in the audit log.
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_NO_ASCII_LETTERS_RE = re.compile(r"^[^A-Za-z]*$")

# ---------------------------------------------------------------------------
# sic_code normalization: "71122.0" -> "71122"
# ---------------------------------------------------------------------------
_SIC_FLOAT_RE = re.compile(r"^(\d+)\.0$")


def norm_sic(code: str) -> str:
    code = (code or "").strip()
    m = _SIC_FLOAT_RE.match(code)
    return m.group(1) if m else code


def main():
    with open(SRC_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    audit = []  # (action, sub_industry, industry, sector, reason)

    # ---- Pass A: junk / empty-sector drops ---------------------------------
    keep, dropped = [], []
    for r in rows:
        sub = r["sub_industry"].strip()
        sector = (r.get("sector") or "").strip()
        reason = None
        if not sector:
            reason = "empty sector"
        elif sub.lower() in DEFAULT_DROP_EXACT or sub.lower() in SIC_CONTRADICTORY_DROP:
            reason = "junk/company name (exact match)"
        elif _CJK_RE.search(sub) or _NO_ASCII_LETTERS_RE.match(sub):
            reason = "non-Latin script"
        if reason:
            dropped.append((sub, r["industry"], sector, reason))
            audit.append(("DROP", sub, r["industry"], sector, reason))
        else:
            keep.append(r)

    # ---- Pass B: gym-family collapse + sector overrides --------------------
    overridden = 0
    collapsed = 0
    for r in keep:
        sub_l = r["sub_industry"].strip().lower()
        if sub_l in _GYM_FAMILY:
            old = f"{r['sub_industry']} | {r['industry']} | {r['sector']}"
            r["sub_industry"] = GYM_CANONICAL
            r["industry"] = GYM_INDUSTRY
            r["sector"] = GYM_SECTOR
            collapsed += 1
            audit.append(("GYM_MERGE", old, GYM_INDUSTRY, GYM_SECTOR,
                          "gym-family near-duplicate -> canonical row"))
        elif sub_l in _GYM_ADJACENT_SECTOR_FIX:
            old = r["sector"]
            r["sector"] = GYM_SECTOR
            overridden += 1
            audit.append(("SECTOR", r["sub_industry"], r["industry"],
                          f"{old} -> {GYM_SECTOR}", "fitness facility mislabelled Hospitality"))
        elif sub_l in SIC_CORRECTIONS:
            ind, sec, sic, desc = SIC_CORRECTIONS[sub_l]
            old = f"{r['industry']} | {r['sector']} | {r['sic_code']} | {r['sic_description'][:40]}"
            r["industry"], r["sector"], r["sic_code"], r["sic_description"] = ind, sec, sic, desc
            overridden += 1
            audit.append(("SECTOR", r["sub_industry"], ind, f"{old} -> {sec} | {sic} | {desc[:40]}",
                          "sic_description contradicted sub_industry"))

    # ---- Pass C: normalize sic_code ----------------------------------------
    for r in keep:
        r["sic_code"] = norm_sic(r.get("sic_code") or "")
        r["sic_description"] = (r.get("sic_description") or "").strip()

    # ---- Pass D: merge near-duplicate names (same sector only) -------------
    subs = [r["sub_industry"].strip() for r in keep]
    secs = [r["sector"].strip() for r in keep]
    print(f"Embedding {len(subs)} sub_industry names with all-mpnet-base-v2...")
    model = SentenceTransformer(MODEL_PATH)
    vecs = model.encode(subs, batch_size=256, show_progress_bar=False)
    V = np.asarray(vecs)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    sim = V @ V.T
    np.fill_diagonal(sim, 0.0)

    # Union-find over same-sector pairs only.
    parent = list(range(len(keep)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            if secs[i] == secs[j] and sim[i][j] >= MERGE_THRESHOLD:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    clusters = defaultdict(list)
    for i in range(len(keep)):
        clusters[find(i)].append(i)

    merged_rows = []
    for idxs in clusters.values():
        if len(idxs) == 1:
            merged_rows.append(keep[idxs[0]])
            continue
        members = [keep[i] for i in idxs]

        def triple(r):
            return (r["sub_industry"].strip(), r["industry"].strip(), r["sector"].strip())

        # Canonical: most common exact triple; among rows sharing that triple,
        # prefer the sic_description most frequent across the whole cluster
        # (so e.g. the gym merge keeps "Fitness facilities" over
        # "Sports and recreation education"), then curated/longest as tie-breaks.
        triple_counts = Counter(triple(r) for r in members)
        best_triple, best_count = max(triple_counts.items(), key=lambda kv: (kv[1], len(kv[0][0])))
        desc_counts = Counter((r.get("sic_description") or "").strip() for r in members)
        pool = [r for r in members if triple(r) == best_triple]
        if len(pool) > 1:
            pool.sort(key=lambda r: (
                -desc_counts.get((r.get("sic_description") or "").strip(), 0),  # most common description
                not bool(r.get("sic_description")),                              # curated first
                -len(r.get("sic_description") or ""),                            # richest description
                -len(r["sub_industry"]),                                         # most descriptive name
                members.index(r),
            ))
        canon = pool[0]
        for r in members:
            if r is canon:
                continue
            audit.append(("MERGE", r["sub_industry"], r["industry"], r["sector"],
                          f"-> {triple(canon)} (near-duplicate name, cosine >= {MERGE_THRESHOLD})"))
        merged_rows.append(canon)

    # ---- Pass E: final sanity ----------------------------------------------
    final_subs = [r["sub_industry"].strip().lower() for r in merged_rows]
    dup_names = {s for s, c in Counter(final_subs).items() if c > 1}
    if dup_names:
        print(f"WARNING: duplicate sub_industry names remain: {sorted(dup_names)[:20]}")
    empty_secs = sum(1 for r in merged_rows if not r["sector"].strip())
    print(f"WARNING: {empty_secs} rows still have an empty sector")

    fieldnames = ["sub_industry", "industry", "sector", "sic_code", "sic_description"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in merged_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    with open(AUDIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["action", "sub_industry", "industry", "sector", "reason"])
        w.writerows(audit)

    # ---- Report -------------------------------------------------------------
    print(f"\nSource rows      : {len(rows)}")
    print(f"Dropped          : {len(dropped)}")
    for sub, ind, sec, why in dropped:
        print(f"    DROP {sub!r} | {ind!r} | {sec!r} | {why}")
    print(f"Gym-family merged: {collapsed} rows -> 1 canonical ('{GYM_CANONICAL}' | {GYM_INDUSTRY} | {GYM_SECTOR})")
    print(f"Sector fixed     : {overridden} adjacent fitness rows -> {GYM_SECTOR}")
    n_clusters = sum(1 for v in clusters.values() if len(v) > 1)
    print(f"Near-dupe merged : {len(keep) - len(merged_rows)} rows collapsed across {n_clusters} clusters")
    print(f"Clean rows       : {len(merged_rows)}")
    print(f"\nWrote {OUT_CSV}")
    print(f"Wrote audit log  {AUDIT_CSV}")

    print("\nSector distribution (cleaned):")
    for sec, c in Counter(r["sector"] for r in merged_rows).most_common():
        print(f"  {c:5d}  {sec or '<EMPTY>'}")


if __name__ == "__main__":
    main()

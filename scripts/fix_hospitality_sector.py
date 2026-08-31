"""
Fix the Hospitality sector assignments in master_taxonomy_unique.csv.

Method -- hybrid embedding + domain rules:
  1. Each Hospitality row (sub_industry + industry + SIC description) is
     embedded with the same all-mpnet-base-v2 model the classifier uses and
     matched against embedded prototypes of the 20 sectors; the best-matching
     sector is the proposal. The approach was validated against the file's
     own known-good sectors (Agriculture 100%, Telecom 100%, Real Estate 92%,
     Transportation 90% agreement) -- where the file is correct the model
     agrees, where it is noisy (Hospitality) the model disagrees.
  2. A curated override table fixes the cases where the model's low-margin
     proposal conflicts with domain knowledge (SIC code + this file's own
     conventions, e.g. sports *clubs* live under Public Sector & Government,
     travel agencies under Transportation & Logistics, schools under
     Education, breweries under Consumer Goods & Services).

Rows whose proposal (or override) is not Hospitality are moved to the target
sector; everything else stays Hospitality. The industry/sub_industry pairs
are untouched -- only the sector column changes.

Usage:
    .venv/bin/python scripts/fix_hospitality_sector.py [--apply]
Without --apply it only prints the planned changes; with --apply it rewrites
the CSV in place (backing up the original to *.bak_fix).
"""

import csv
import os
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "dataset", "master_taxonomy_unique.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "all-mpnet-base-v2")

SECTOR_ORDER = [
    "Agriculture & Farming", "Automotive", "Construction & Materials",
    "Consumer Goods & Services", "Education", "Financial Services",
    "Healthcare", "Hospitality", "Information Technology",
    "Manufacturing & Industrials", "Marketing & Advertising",
    "Media, Publishing & Entertainment", "Pharmaceuticals & Biotechnology",
    "Professional Services", "Public Sector & Government", "Real Estate",
    "Retail", "Telecommunications", "Transportation & Logistics",
    "Utilities & Energy",
]

SECTOR_PROTOTYPES = {
    "Agriculture & Farming": "agriculture, farming, crops, livestock, horticulture, fishing, forestry, agribusiness",
    "Automotive": "cars, vehicles, automobile manufacturing, dealerships, motor vehicles, auto parts and repair",
    "Construction & Materials": "construction, building, contracting, builders, materials, civil engineering, property development",
    "Consumer Goods & Services": "consumer products, household goods, personal care, beauty, clothing, food and drink products, wellness, consumer services",
    "Education": "schools, colleges, universities, training, courses, tutoring, childcare, education services",
    "Financial Services": "banking, insurance, investment, lending, accounting, financial services, wealth management",
    "Healthcare": "hospitals, clinics, doctors, medical services, health care, dentistry, care homes, wellness clinics",
    "Hospitality": "hotels, restaurants, bars, pubs, cafes, catering, food service, accommodation, events and function venues",
    "Information Technology": "software, IT services, technology, computer, data, analytics, cloud, web development",
    "Manufacturing & Industrials": "manufacturing, factories, industrial production, engineering, machinery, fabrication, materials processing",
    "Marketing & Advertising": "marketing, advertising, branding, media buying, public relations, market research, digital marketing",
    "Media, Publishing & Entertainment": "entertainment, media, publishing, arts, culture, museums, attractions, theme parks, cinemas, theatres, sports venues and events, leisure venues",
    "Pharmaceuticals & Biotechnology": "pharmaceuticals, drugs, biotechnology, medicines, clinical research, life sciences",
    "Professional Services": "consulting, legal, accounting, business services, professional advice, management consultancy, recruitment",
    "Public Sector & Government": "government, public services, clubs, associations, charities, community organizations, membership organizations, civic groups",
    "Real Estate": "real estate, property, estate agents, lettings, property management, commercial property",
    "Retail": "retail, shops, stores, ecommerce retail, supermarkets, wholesaling, consumer retail",
    "Telecommunications": "telecommunications, telecom, networks, internet service providers, mobile networks, broadband",
    "Transportation & Logistics": "transportation, logistics, freight, shipping, travel, transport, vehicle rental, tour operators, couriers, warehousing",
    "Utilities & Energy": "utilities, energy, electricity, gas, water, oil and gas, renewable energy, power generation",
}

# ---------------------------------------------------------------------------
# Curated overrides: (sub_industry, industry) -> sector.
# Applied on top of the embedding proposal where domain knowledge wins.
# ---------------------------------------------------------------------------
OVERRIDES = {
    # --- embedding wrongly MOVED these out of Hospitality: keep them --------
    ("Outdoor Food", "Food Delivery & Service"): "Hospitality",            # retail food stand (47290)
    ("Food Service", "Food Delivery & Service"): "Hospitality",            # other food services (56290)
    ("Venue", "Events Management"): "Hospitality",                          # function/events venue
    ("Camping Sites", "Travel & Leisure"): "Hospitality",                   # holiday accommodation (55300)
    ("Caravan/RV Parks", "Travel & Leisure"): "Hospitality",                # holiday accommodation (55300)

    # --- travel services the model kept in Hospitality: move to Transport ---
    ("Tour Operators", "Travel & Leisure"): "Transportation & Logistics",
    ("Travel Agent", "Travel & Leisure"): "Transportation & Logistics",
    ("Travel Agents & Holiday Companies", "Travel & Leisure"): "Transportation & Logistics",
    ("Coach Holidays", "Travel & Leisure"): "Transportation & Logistics",
    ("Tour & Sightseeing Excursions", "Travel & Leisure"): "Transportation & Logistics",
    ("Group Travel Organisation", "Group Travel / Tourism"): "Transportation & Logistics",
    ("Business Travel", "Travel & Leisure"): "Transportation & Logistics",
    ("Hotel Booking Agencies", "Travel & Leisure"): "Transportation & Logistics",
    ("Ticket Agencies", "Travel & Leisure"): "Transportation & Logistics",
    ("Visitor Centre", "Travel & Leisure"): "Transportation & Logistics",
    ("District Association / Touring Holidays", "Camping & Caravanning"): "Transportation & Logistics",
    ("Online Travel", "Travel & Leisure"): "Transportation & Logistics",
    ("Tourism", "Travel & Leisure"): "Transportation & Logistics",
    ("Tourist Information", "Travel & Leisure"): "Transportation & Logistics",
    ("Visitor Centres/Tourist Information Centers", "Travel & Leisure"): "Transportation & Logistics",
    ("Caravan & Recreational Vehicle Rental Agencies", "Vehicle Rental"): "Transportation & Logistics",

    # --- sports/leisure CLUBS: this file's convention -> Public Sector ------
    ("Snooker / Leisure", "Social Club"): "Public Sector & Government",
    ("Snooker and Pool Club", "Leisure"): "Public Sector & Government",
    ("Snooker Club / Games Centre", "Recreation"): "Public Sector & Government",
    ("Cue Sports / Snooker & Pool Club", "Leisure & Entertainment"): "Public Sector & Government",
    ("Snooker & Pool Club / Sports Bar", "Leisure & Entertainment"): "Public Sector & Government",
    ("Cricket", "Sports"): "Public Sector & Government",
    ("Rugby League", "Sports"): "Public Sector & Government",
    ("Pool / Billiards", "Sports"): "Public Sector & Government",
    ("Canoeing / Paddle Sport", "Sports"): "Public Sector & Government",
    ("Canoeing / Paddling", "Sports"): "Public Sector & Government",
    ("Cue Sports / Pool & Snooker", "Recreation"): "Public Sector & Government",
    ("Sailing, Cruising, Paddlesports, Motor Boating", "Water Sports / Yacht Club"): "Public Sector & Government",
    ("Canoeing and Kayaking", "Outdoor Recreation"): "Public Sector & Government",
    ("Canoeing and Outdoor Activities", "Outdoor Recreation"): "Public Sector & Government",
    ("Fishing Club", "Travel & Leisure"): "Public Sector & Government",
    ("Nudist Club", "Travel & Leisure"): "Public Sector & Government",
    ("Tourism Association", "Tourism"): "Public Sector & Government",
    ("Heritage Conservation", "Civic Society / Heritage"): "Public Sector & Government",

    # --- commercial leisure VENUES the model kept in Hospitality: Media -----
    ("Golf Club", "Golf"): "Media, Publishing & Entertainment",
    ("Golf Courses & Clubs", "Travel & Leisure"): "Media, Publishing & Entertainment",
    ("Golf Driving Ranges", "Travel & Leisure"): "Media, Publishing & Entertainment",
    ("Snooker and Pool Venue", "Cue Sports / Entertainment"): "Media, Publishing & Entertainment",
    ("Tourism, Leisure and Hospitality", "Tourism"): "Media, Publishing & Entertainment",
    ("Squash Courts", "Travel & Leisure"): "Media, Publishing & Entertainment",
    ("Tennis Courts", "Travel & Leisure"): "Media, Publishing & Entertainment",
    ("Recipes", "Food Delivery & Service"): "Media, Publishing & Entertainment",  # SIC 58110 book publishing

    # --- education / other ------------------------------------------------
    ("Holiday Clubs & Summer Camps", "Childcare"): "Education",
    ("Summer Camp", "Travel & Leisure"): "Education",
    ("Horse Riding School", "Travel & Leisure"): "Education",
    ("Catering & Hotel Management Schools", "Hospitality Management & Services"): "Education",
    ("Cookery & Culinary Schools", "Hospitality Management & Services"): "Education",
    ("Cookery Classes", "Hospitality Management & Services"): "Education",
    ("Cooking Instruction", "Hospitality Management & Services"): "Education",
    ("Children's Farm", "Travel & Leisure"): "Agriculture & Farming",
    ("Brewery Tours", "Travel & Leisure"): "Consumer Goods & Services",     # breweries live under Beverage Manufacturing
    ("Saunas", "Hospitality Management & Services"): "Consumer Goods & Services",   # wellness (Beauty & Spas)
    ("Spas", "Hospitality Management & Services"): "Consumer Goods & Services",
    ("Yoga Studios/Yoga Instructors", "Hospitality Management & Services"): "Consumer Goods & Services",
    ("Short-term rental / Airbnb analytics", "Data & Analytics"): "Information Technology",
    ("Esports Agency / Consultancy", "Esports"): "Media, Publishing & Entertainment",
    ("Sports Management & Promotion", "Travel & Leisure"): "Media, Publishing & Entertainment",

    # --- generic catch-all: keep (moving it would create the file's only
    # exact-duplicate triple -- Media already has a "Travel & Leisure" row) ---
    ("Travel & Leisure", "Travel & Leisure"): "Hospitality",
}

VALID = set(SECTOR_ORDER)


def main() -> int:
    apply = "--apply" in sys.argv
    model = SentenceTransformer(MODEL_PATH)
    sec_vecs = np.array(
        model.encode([SECTOR_PROTOTYPES[s] for s in SECTOR_ORDER], normalize_embeddings=True)
    )

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    hosp = [r for r in rows if r["sector"] == "Hospitality"]
    texts = [f"{r['sub_industry']} {r['industry']}. {r['sic_description']}" for r in hosp]
    vecs = np.array(model.encode(texts, batch_size=128, normalize_embeddings=True))
    sims = vecs @ sec_vecs.T

    # every override key must exist among Hospitality rows (fail on typos)
    keys = {(r["sub_industry"], r["industry"]) for r in hosp}
    missing = [k for k in OVERRIDES if k not in keys]
    if missing:
        print("FATAL: override keys not found in Hospitality rows:", missing)
        return 1

    changes, kept = [], 0
    for r, sim in zip(hosp, sims):
        best = int(np.argmax(sim))
        proposal = SECTOR_ORDER[best]
        key = (r["sub_industry"], r["industry"])
        target = OVERRIDES.get(key, proposal)
        if target not in VALID:
            print(f"FATAL: invalid target sector {target!r} for {key}")
            return 1
        if target != "Hospitality":
            changes.append((r["sub_industry"], r["industry"], target,
                            round(float(sim[best]), 3),
                            "override" if key in OVERRIDES else "embedding"))
            r["sector"] = target
        else:
            kept += 1

    print(f"Hospitality rows: {len(hosp)} -> keep {kept}, move {len(changes)}")
    print("\n=== MOVED (sub_industry | industry -> sector [source, sim]) ===")
    for sub, ind, sec, sim, src in sorted(changes, key=lambda c: c[2]):
        print(f"  {sub[:42]:42} | {ind[:34]:34} -> {sec[:34]:34} [{src}, {sim:.3f}]")

    # duplicate check on the resulting (sub_industry, industry, sector) triples
    triples = [(r["sub_industry"], r["industry"], r["sector"]) for r in rows]
    dups = {t for t in triples if triples.count(t) > 1}
    if dups:
        print(f"\nWARNING: {len(dups)} exact duplicate triples introduced:")
        for d in sorted(dups):
            print("  ", d)

    if apply:
        backup = CSV_PATH + ".bak_fix"
        os.replace(CSV_PATH, backup)
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nApplied. Original backed up to {os.path.basename(backup)}")
    else:
        print("\nDry run only. Re-run with --apply to write the CSV.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

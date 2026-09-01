# Industry Classifier API

A self-contained FastAPI service that classifies a piece of free-text company content — a scraped website, a business description, an "About Us" paragraph — into a **sector / industry / sub-industry** taxonomy. It does this without calling any external LLM: the entire pipeline is a local NLP + vector-search stack, single-file, and ready to run offline once its models are cached.

```
POST /classify
{ "content": "We manufacture custom sheet metal fabrication parts..." }

→ { "sector": "Manufacturing & Industrials",
    "industry": "Precision & Specialized Engineering",
    "sub_industry": "Precision Engineers" }
```

---

## Table of contents

- [How it works](#how-it-works)
  - [Stage 1 — Multi-signal keyword extraction](#stage-1--multi-signal-keyword-extraction)
  - [Stage 2 — Vector taxonomy matching](#stage-2--vector-taxonomy-matching)
- [Taxonomy data](#taxonomy-data)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Running it](#running-it)
  - [Local development](#local-development)
  - [Production (PM2)](#production-pm2)
  - [Qdrant (Docker Compose)](#qdrant-docker-compose)
- [Design principles](#design-principles)

---

## How it works

Classification happens in two decoupled stages: turn free text into a small set of **weighted keywords**, then turn those keywords into a **taxonomy decision** via embedding similarity search. Neither stage knows about the other's internals — the keyword extractor doesn't know about Qdrant, and the vector matcher doesn't know about spaCy. They communicate through one data structure: a ranked list of `(phrase, weight)` pairs.

```
┌──────────────────────┐      ┌───────────────────────────┐      ┌───────────────────────────┐
│   Raw content text   │ ───▶ │     Stage 1: Keyword      │ ───▶ │      Stage 2: Vector      │
│   (POST /classify)   │      │        Extraction         │      │     Taxonomy Matching     │
│                      │      │    (KeywordExtractor)     │      │  (TaxonomyVectorService)  │
└──────────────────────┘      └───────────────────────────┘      └───────────────────────────┘
            │                                                                  │
            ▼                                                                  ▼
[(phrase, weight), ...]                                     {sector, industry, sub_industry}
ranked, deduplicated,
brand-filtered
```

### Stage 1 — Multi-signal keyword extraction

Goal: given a blob of scraped web content (which is noisy — navigation menus, footers, cookie banners, repeated brand mentions), produce a short, ranked list of phrases that actually describe what the business *does*.

A single spaCy parse (`en_core_web_sm`) feeds **four independent structural extractors**, run in strict priority order. Each extractor "claims" the token span it covers, so a lower-priority extractor can never re-score tokens a higher-priority one already explained — a phrase is never double-counted as both a full noun phrase and its individual component words.

| Priority | Weight | Signal | What it catches |
|---|---|---|---|
| 1 | **1.20** | Named Entities (spaCy NER: `ORG`, `PRODUCT`, `GPE`, `WORK_OF_ART`, `LAW`, `MONEY`) | Company names, product names, places, monetary figures |
| 2 | **1.00** | Phrase Grammar — multi-word proper-noun run | `"Amazon Web Services"` |
| 2 | **1.00** | Phrase Grammar — `(ADJ\|NOUN)+ NOUN` | `"commercial real estate"` |
| 3 | **0.95** | Phrase Grammar — `NOUN(s) of NOUN(s)` | `"operation of gravel pits"` |
| 4 | **0.90** | Dependency pairs (spaCy `DependencyMatcher`: `compound`/`amod` edges to a head noun, recursed for chains) | `"supply chain management"` |
| 5 | **0.60** | Phrase Grammar — domain verb + object | `"manufacture textiles"` |
| 5 | **0.60** | Single `PROPN` not caught above | A standalone proper noun |
| 6 | **0.50** | Single `ADJ` | A standalone qualifier |
| 7 | **0.40** | Single `NOUN` / domain `VERB` | A standalone concept word |
| 8 | **0.30** | Phrase Grammar — `NUM` + unit + `NOUN` | `"500 MW capacity"` |
| 9 | **0.20** | Single `NUM` (only beside a unit-like token) | A quantity with real-world meaning |
| 10 | **0.10** | Single `ADV` | Lowest-signal fallback |

**Named Entities** run first because they're the least ambiguous signal — a recognized organization or product name is rarely wrong. **Phrase Grammar** works by mapping every token's coarse POS tag to a single character (`NOUN→N`, `PROPN→P`, `ADJ→J`, `ADP→A`, `VERB→V`, `NUM→U`, `ADV→D`) and running bounded regular expressions over the resulting string — e.g. `P{2,6}` finds a run of 2–6 proper nouns in a row. Bounding the quantifiers (never `+`/unbounded) means a single POS-tagging slip on a punctuation-adjacent token can't chain an entire run-on sentence into one "phrase." **Dependency pairs** use spaCy's structural parse rather than adjacency, so they catch compound relationships even when a modifier isn't immediately next to its head. The **single-token tiers** are the fallback for anything the structural passes didn't claim — every token gets exactly one chance to contribute, at a weight reflecting how informative its part of speech typically is on its own.

A named entity is also rejected if it spans more than 8 tokens or contains a finite verb — a genuine ORG/PRODUCT/GPE name never does either; when it happens, it's the parser mistagging a whole clause as one entity, not a real name.

**Scoring.** Every surviving candidate phrase gets a final score:

```
final_score = structural_weight × frequency_importance × taxonomy_prior_boost
```

- `structural_weight` — the tier weight from the table above.
- `frequency_importance = 0.35 + 0.65 × (phrase_count / max_phrase_count)` — how often the exact phrase appears in this specific document, relative to the most-repeated surviving phrase. The `0.35` floor means a distinctive term mentioned only once (a specific product name, say) isn't zeroed out just because it isn't repeated — it just doesn't get the extra boost a genuinely central, oft-repeated term earns.
- `taxonomy_prior_boost` — `1.5×` if the phrase is an *exact* match to a known sector/industry/sub-industry name in the taxonomy, `1.15×` if it shares a distinctive word with one, `1.0×` otherwise. This lets vocabulary that's already known to be classification-relevant edge out generic phrasing.

Duplicate phrases (the same wording surfaced by more than one extractor) are collapsed to a single entry, keeping the higher structural weight. Scores are then normalized to `[0, 1]` and the top `TOP_K_KEYWORDS` survive.

**Brand self-reference filtering.** A company's own name is usually the single most frequent proper noun in its own scraped content — it's in the nav bar, the footer, the copyright notice, every other sentence. Left in, it becomes the dominant "keyword," which is a problem whenever the brand happens to also be an ordinary word or matches an unrelated taxonomy category by coincidence. Two ways the brand gets identified, in priority order:

1. **Caller-supplied `domain`.** If the request includes it, it's treated as ground truth: the scheme, `www.`, path, and TLD are stripped, and every remaining alphabetic label becomes a brand token (`"https://sculpt.clay.com"` → `{"sculpt", "clay"}`).
2. **Auto-detected from content**, when no `domain` was supplied. Any `word.com` / `word.io` / etc. mention in the text that isn't a well-known third-party platform (GitHub, LinkedIn, YouTube, Slack, and similar are excluded) is a brand candidate, and the most frequently mentioned such domain root is taken as the site's own brand.

Either way, the resulting token is stripped everywhere it appears — including from *inside* multi-word phrases (`"Acme Data"` → `"Data"`), so the surrounding context still gets to contribute rather than discarding the whole phrase.

### Stage 2 — Vector taxonomy matching

Goal: take the ranked keyword list and decide which row of the taxonomy — a `(sub_industry, industry, sector)` triple — the content most likely belongs to.

**Embedding.** Each keyword phrase is embedded with a `sentence-transformers` model (`all-mpnet-base-v2` by default, 768 dimensions). Every taxonomy row is embedded the same way, ahead of time, into a Qdrant collection — see [Taxonomy data](#taxonomy-data) for exactly what text gets embedded.

**Per-keyword search.** For each keyword, Qdrant returns its `TOP_K_VECTOR_MATCHES` nearest taxonomy rows by cosine similarity. Three corrections turn this raw nearest-neighbor list into a reliable classification signal:

1. **Confidence floor (`MIN_MATCH_SCORE`).** A match below this cosine-similarity threshold is dropped outright, regardless of its rank. Nearest-neighbor search always returns *something*, even for a keyword with no real industry meaning (a bare location name, say) — if the best available match is objectively weak, it isn't a signal worth counting at all.
2. **Per-keyword deduplication by `sub_industry`.** The taxonomy occasionally has the same sub-industry name present under more than one sector (a handful of categories genuinely span sectors, e.g. "Apparel" as both a manufacturing and a retail concern). Within one keyword's result set, only the highest-scoring occurrence of a given name is kept — one keyword match should count once, never once per duplicate.
3. **Rank-decay weighting.** Surviving matches are weighted by `1 / rank` instead of being summed at face value. This is the difference between a category that's the *single best* match for one specific keyword (rank 1, full weight) and a category that's merely a *decent* match for many different keywords (rank 5–10 repeatedly, sharply discounted) — without decay, breadth beats precision, which is backwards.

4. **Near-tie sector resolution.** The top scored sub_industry wins outright — unless its margin over the runner-up is tiny (`<= SECTOR_TIE_MARGIN`, 10%) *and* the two leaders point at different sectors. In that case the top-5 scored rows vote by sector, and a strict majority sector picks the winner (its highest-scoring row). This replaces a coin flip with evidence: a hotel page whose `conference facilities` keyword outranks `concierge service` by 0.0001 no longer flips the sector to Professional Services — the top-5 rows (4 Hospitality, 1 Professional Services) settle it as Hospitality. A split vote leaves the #1 row in charge. The response reports which path was taken in `resolution`.

**Aggregation.** Each surviving `(keyword, taxonomy row)` pair contributes:

```
contribution = cosine_score × keyword_weight × curated_discount / rank
```

`curated_discount` is `1.0` for taxonomy rows that carry a full SIC description in their embedding (rich context) and `NON_CURATED_DISCOUNT` (`0.46` by default) for rows embedded from a bare category name alone (see below) — a bare-name row needs disproportionately strong, consistent support across multiple keywords to win, rather than being able to win outright off a single generic-word collision.

Contributions are summed **per `sub_industry`** (not per full triple) across every keyword, and the sub-industry with the highest total wins. Its `industry` and `sector` are reported from whichever individual taxonomy row scored highest for it along the way.

### Stage 3 — Country detection (content pipeline)

Goal: answer "which country is this business based in?" — without the false positives a generic NER model produces on city names.

The **same `content` field** that feeds the industry classifier is run through the **`country-named-entity-recognition`** library (ISO 3166-1 dictionary matching, not a spaCy GPE model). Scraped page text naturally carries the company's geography in its nav/footer/copyright lines ("© 2026 Enterprise Ltd. Registered office in London, UK."), so there's no separate footer input — one payload drives both pipelines. It matches the text against official country-name variants and resolves context ambiguity — e.g. "Georgia" the US state is *not* reported as the country Georgia, and city names ("London", "Berlin") never match unless they carry a country variant ("London, UK" → United Kingdom).

Two refinements on top of the raw library output:

- **Pronoun guard.** The library's case-insensitive mode matches the English word "us" as the United States — and scraped content is full of "Contact us" / "Email us" / "Visit us". A bare lowercase `us`/`Us` match is treated as the pronoun and dropped; real mentions (`US`, `USA`, `U.S.`, `United States`) still match.
- **Deduplication.** Repeated mentions of the same country collapse to one entry, so `"UK"` and `"United Kingdom"` in the same content yield a single United Kingdom result.

Every unique country is returned in `countries` (order of first mention) with ISO `alpha_2` / `alpha_3` codes, the official name, ISO numeric code, and the exact matched span; `country` holds the first one for convenience. No country found → both are empty/`null`, and the taxonomy pipeline is untouched.

---

## Taxonomy data

`dataset/master_taxonomy_enriched.csv` holds ~4,740 rows, each a fully-specified classification leaf:

| Column | Example |
|---|---|
| `sub_industry` | `Precision Engineers` |
| `industry` | `Precision & Specialized Engineering` |
| `sector` | `Manufacturing & Industrials` |
| `sic_code` | `25620` |
| `sic_description` | `Machining` |
| `keywords` | `["precision CNC machining", "tool and die making", ...]` — 20 LLM-generated, sub-industry-specific phrases (JSON array) |
| `source_row` / `status` | original row index for audit / `ok` or `fallback` |

The file is the LLM-cleaned + keyword-enriched output of
`scripts/enrich_taxonomy_llm.py` (input: `master_taxonomy_unique.csv`).

The **20 sectors** are a fixed, closed vocabulary (`Agriculture & Farming`, `Automotive`, `Construction & Materials`, `Consumer Goods & Services`, `Education`, `Financial Services`, `Healthcare`, `Hospitality`, `Information Technology`, `Manufacturing & Industrials`, `Marketing & Advertising`, `Media, Publishing & Entertainment`, `Pharmaceuticals & Biotechnology`, `Professional Services`, `Public Sector & Government`, `Real Estate`, `Retail`, `Telecommunications`, `Transportation & Logistics`, `Utilities & Energy`). Industry and sub-industry are far more granular and open-ended.

The CSV is regenerable: `scripts/clean_taxonomy.py` deduplicates near-identical names, remaps mislabelled sectors (e.g. gyms/fitness → `Healthcare`, not `Hospitality`), and drops junk rows, writing an audit trail to `dataset/cleanup_audit.csv`; `scripts/enrich_taxonomy_llm.py` cleans + enriches with keywords; `scripts/reindex_taxonomy.py` rebuilds the Qdrant collection from the (enriched) CSV; `scripts/audit_taxonomy.py` reports remaining suspicious mappings.

**Hospitality sector cleanup (2026).** 126 of the 285 `Hospitality` rows were mislabelled (sports clubs/venues, museums & attractions, travel agencies, freemasonry, childcare, analytics…). `scripts/fix_hospitality_sector.py` reassigns them using the classifier's own embedding model (`all-mpnet-base-v2`) matched against embedded sector prototypes, with a curated override table for the low-margin cases (following this file's conventions: sports clubs → `Public Sector & Government`, travel services → `Transportation & Logistics`, schools → `Education`, breweries → `Consumer Goods & Services`). Re-run with `--apply` after changing the overrides; the pre-fix file is backed up at `master_taxonomy_unique.csv.bak_fix`. Always `scripts/reindex_taxonomy.py` afterwards so the live index picks it up.

**What actually gets embedded** — each row becomes **~21 Qdrant points**, not one:

1. **One anchor point**: the sub-industry name combined with its SIC description when one is available:
   ```python
   embed_text = f"{sub_industry}: {sic_description}"   # when sic_description is present
   embed_text = sub_industry                             # otherwise
   ```
   This matters: a bare category name like `"Clay & Clay Products"` sits, in embedding space, almost exactly on top of the literal word *clay* — so any content that happens to mention that word a lot (a company simply named Clay, say) would otherwise collide with an unrelated mining/materials category. Folding in the real description (*"gravel and sand pits; mining of clays and kaolin"*) anchors the embedding to the category's actual meaning instead of the isolated token.

2. **One point per keyword phrase** (up to 20): the bare phrase (`"irrigation system design"`, `"claim denial appeals"`, …) embedded on its own — structurally the same kind of short text as the Stage-1 query phrases it's matched against, so similarity is strongest when both sides are embedded in the same style and length. Concatenating everything into one giant string would instead pool into a blurry centroid and lose the precision the keywords add.

All points share the row's payload (`sub_industry`, `industry`, `sector`, `sic_code`, `sic_description`) plus a `point_type` field (`"anchor"`/`"keyword"`). Keyword points are `curated: true` (rich, specific text) so they are not hit with `NON_CURATED_DISCOUNT`. The expansion doesn't distort scoring: Stage 2's per-keyword dedup collapses the ~21 points of the same sub-industry to the best-scoring one within a single query keyword's result set, and rank-decay already discounts weak/near-duplicate matches. One thing to watch after rollout: enriched categories have more chances to be hit than bare-name-only rows would — if an audit shows categories winning on volume rather than relevance, a small per-point weight discount for keyword-derived points (e.g. `0.85`) rebalances it without touching aggregation logic.

The bundled CSV is versioned in this repo — a fresh deploy needs no external data source.

---

## API reference

### `POST /classify`

**Request body**

```json
{
  "content": "string — any length of free text describing the business",
  "domain": "string, optional — e.g. \"clay.com\"",
  "include_details": "bool, optional — default true; set false for the lean triple-only response"
}
```

`domain`, when supplied, is ground truth for the site's own brand/self-reference tokens (see [Brand self-reference filtering](#stage-1--multi-signal-keyword-extraction)) — it's used directly instead of being guessed from the content. Recommended whenever the caller already knows it, since a domain mention isn't always present in scraped content. Junk placeholder values like `"string"` are ignored (they fall back to auto brand-detection).

There is **no separate footer input**: the same `content` field drives both the industry classifier and the country pipeline (Stage 3 — see [Country detection](#stage-3--country-detection-content-pipeline)). Country NER runs over the full `content`, picking up the geography from nav/footer/copyright lines ("© 2026 Enterprise Ltd. Registered office in London, UK."). The detected countries are returned in the `country` / `countries` fields.

The full analysis payload (`details`) is returned **by default** in both `/classify` and `/classify/bulk` — pass `"include_details": false` to get the lean response (smaller payloads for high-volume callers).

**Response `200`**

```json
{
  "sector": "Manufacturing & Industrials",
  "industry": "Precision & Specialized Engineering",
  "sub_industry": "Precision Engineers",
  "confidence": 0.87,
  "ambiguous": false,
  "resolution": "top1",
  "winner_margin": 0.31,
  "country": {
    "name": "United Kingdom",
    "alpha_2": "GB",
    "alpha_3": "GBR",
    "official_name": "United Kingdom of Great Britain and Northern Ireland",
    "numeric": "826",
    "matched_text": "UK",
    "start": 52,
    "end": 54
  },
  "countries": [ { ...same shape as country... } ],
  "details": { ... }
}
```

The four extra top-level fields are always present:

- `confidence` — `0..1`, how far the winner's relative margin is from the confident threshold (`CONFIDENT_MARGIN`). `1.0` means the top match won by ≥25% over the runner-up; near `0` means the top-2 were almost tied.
- `ambiguous` — `true` when the top-2 margin is below `AMBIGUOUS_MARGIN` (5%): the answer is a near coin flip and should be treated as provisional.
- `resolution` — how the winner was decided: `"top1"` (the highest-scoring sub_industry won outright), or `"sector_majority:<sector>"` (top-1 and top-2 were within `SECTOR_TIE_MARGIN` of each other *and* landed in different sectors, so the top-5 scored rows voted by sector and a strict majority sector picked the winner — see [Stage 2](#stage-2--vector-taxonomy-matching)).
- `winner_margin` — relative margin between the #1 and #2 scored rows (`0` = exact tie, `1` = runner-up scored nothing).

Country pipeline output (runs on the same `content` field):

- `country` — the **first** country detected in the content (`null` when none found).
- `countries` — every unique country detected, in order of first mention (content like "Offices in Dubai, UAE and London, UK" returns both). Each entry carries the ISO `alpha_2` / `alpha_3` codes, the official country name, the ISO `numeric` code, the exact `matched_text` from the content, and its character span (`start`/`end`).

If no confident match is found for any field, that field is returned as `"Unknown"` rather than a guess.

**`include_details` (default true)** adds a `details` block for analysis & debugging:

```json
{
  "keywords": [{"phrase": "precision CNC machining", "weight": 1.0}],
  "top_matches": [
    {
      "sub_industry": "Precision Engineers", "industry": "Precision & Specialized Engineering",
      "sector": "Manufacturing & Industrials", "score": 0.87, "score_percent": 100.0,
      "curated": true, "sic_code": "25620", "sic_description": "Machining"
    }
  ],
  "sector_totals": {"Manufacturing & Industrials": 0.87, "Professional Services": 0.31},
  "keyword_hits": [
    {
      "phrase": "precision CNC machining", "weight": 1.0,
      "hits": [
        {"sub_industry": "Precision Engineers", "industry": "...", "sector": "...",
         "cosine": 0.87, "distance": 0.13, "curated": true}
      ]
    }
  ],
  "n_keywords": 24,
  "n_scored_rows": 66
}
```

- `keywords` — the exact ranked keyword list Stage 1 produced, with normalized weights.
- `top_matches` — the top scored taxonomy rows: aggregate score, share of the winner's score (%), the SIC code/description behind each row (the same text that was embedded).
- `sector_totals` — every sector's aggregate score across all scored rows; the sector-majority resolution is visible here.
- `keyword_hits` — per keyword, its top Qdrant neighbors with raw cosine similarity and cosine distance (`1 - cosine`). This is the raw evidence: you can see exactly which keyword pulled the answer toward which sector.

**Response `400`** — `content` was empty or missing:

```json
{ "detail": "'content' must be non-empty text." }
```

**Example**

```bash
curl -X POST http://localhost:20128/classify \
  -H "Content-Type: application/json" \
  -d '{"domain": "acme-manufacturing.com", "content": "We manufacture custom sheet metal fabrication parts, precision CNC machining, and welding services for the automotive and aerospace industries. © 2026 Acme Manufacturing Ltd. Registered office in Birmingham, UK."}'
```

### `POST /classify/bulk`

Same classification, for a batch. Request body is a JSON **array** (not wrapped in an object) of `{"domain": ..., "content": ...}` items — both fields optional at the schema level, so a malformed item doesn't reject the whole batch. The country pipeline runs on each item's own `content`.

**Request body**

```json
[
  { "domain": "acme-manufacturing.com", "content": "... Registered in Birmingham, UK." },
  { "domain": "example.com", "content": "... Offices in Austin, Texas and Toronto, Canada." }
]
```

**Response `200`** — one result per input item, same order, each carrying its `domain` back for correlation; `country` / `countries` are populated per item from its own `content`:

```json
[
  { "domain": "acme-manufacturing.com", "sector": "Manufacturing & Industrials", "industry": "Precision & Specialized Engineering", "sub_industry": "Precision Engineers", "confidence": 0.95, "ambiguous": false, "resolution": "top1", "winner_margin": 0.31, "country": { "name": "United Kingdom", "alpha_2": "GB", "alpha_3": "GBR", "matched_text": "UK" }, "countries": [ { ... } ], "details": { ... }, "error": null },
  { "domain": "example.com", "sector": "Unknown", "industry": "Unknown", "sub_industry": "Unknown", "confidence": 0.0, "ambiguous": true, "resolution": "top1", "winner_margin": 0.0, "country": null, "countries": [], "details": null, "error": "'content' must be non-empty text." }
]
```

An item with empty/missing `content` doesn't fail the request — it comes back with `"Unknown"` fields and a non-null `error`, so one bad row in a large batch doesn't lose the rest of the results. Each item carries its `details` analysis payload by default (set `"include_details": false` on any item to suppress it).

**Example**

```bash
curl -X POST http://localhost:20128/classify/bulk \
  -H "Content-Type: application/json" \
  -d '[
        {"domain": "acme-manufacturing.com", "content": "We manufacture custom sheet metal fabrication parts for the automotive and aerospace industries. © 2026 Acme Ltd. Registered office in Birmingham, UK."},
        {"domain": "example.com", "content": "A boutique law firm specializing in corporate mergers and acquisitions. Based in Toronto, Canada."}
      ]'
```

### `GET /health`

Returns `{"status": "ok"}`. Used for liveness checks; does not touch the model or Qdrant.

Interactive docs (Swagger UI) are available at `/docs` whenever the server is running.

---

## Configuration

All settings are environment variables (loaded from `.env` via `python-dotenv`), with sensible defaults baked in:

| Variable | Default | Purpose |
|---|---|---|
| `QDRANT_HOST` | `localhost` | Qdrant server host |
| `QDRANT_PORT` | `6333` | Qdrant server port |
| `QDRANT_COLLECTION` | `industry_classifier_taxonomy` | Collection name for the taxonomy index |
| `EMBEDDING_MODEL` | `all-mpnet-base-v2` | Sentence-transformers model id |
| `MODEL_CACHE_DIR` | `./models` | Where the embedding model is cached locally |
| `TAXONOMY_CSV_PATH` | `./dataset/master_taxonomy_enriched.csv` | Source-of-truth taxonomy data (enriched: cleaned + 20 keywords/row) |

Scoring behavior is controlled by constants in `main.py` (not environment variables, since they're tuned together as a set):

| Constant | Default | Meaning |
|---|---|---|
| `TOP_K_KEYWORDS` | `24` | How many ranked keywords Stage 1 hands to Stage 2 |
| `TOP_K_VECTOR_MATCHES` | `22` | Nearest-neighbor candidates fetched per keyword from Qdrant |
| `MIN_MATCH_SCORE` | `0.49` | Cosine-similarity floor below which a match is discarded |
| `NON_CURATED_DISCOUNT` | `0.46` | Score multiplier applied to taxonomy rows with no SIC description backing them |
| `SECTOR_TIE_MARGIN` | `0.10` | Relative top-2 margin below which a near-tie sector vote is triggered |
| `SECTOR_TIE_TOP_N` | `5` | How many top scored rows vote on the sector in a near-tie |
| `CONFIDENT_MARGIN` | `0.25` | Margin at/above which `confidence` reports `1.0` |
| `AMBIGUOUS_MARGIN` | `0.05` | Margin below which the answer is flagged `ambiguous` |
| `DETAILS_TOP_MATCHES` | `8` | Scored rows exposed in the `details.top_matches` debug block |
| `DETAILS_HITS_PER_KEYWORD` | `5` | Qdrant hits exposed per keyword in `details.keyword_hits` |

---

## Admin panel (single-page HTML)

The admin panel is **one self-contained HTML page** (`web/admin.html`, embedded
CSS + JS, clean white/shadcn-style theme) served by the API itself — there is
**no Streamlit app anymore**. Frontend and backend share one process and one
URL:

```
web/
└── admin.html            # the entire admin UI (embedded CSS + JS)
run/
├── config.py             # Postgres DSN (env-overridable) + local defaults
├── store.py              # Local SQLite state store (batch cursor, results, schedule)
├── pg.py                 # Live Postgres access: keyset batches + profile updates
├── engine.py             # Background threads: batch processor + syncer
└── data/                 # local SQLite state (gitignored)
```

The processor and syncer threads run inside the API process (started in
`main.py`'s lifespan), so the panel controls the live pipeline directly.

**What it does**

1. **Live overview** — total companies in `domain_content_staging` (K/M/B
   formatted; currently ~24.37M, ~21.78M processable), how many were
   classified locally, how many reached `company_profile_global`.
2. **Run / pause** — the batch processor fetches rows keyset-style from
   `id 1` upward (`WHERE id > last_processed_id AND content IS NOT NULL
   ORDER BY id LIMIT batch_size` — required because staging ids are sparse),
   POSTs each batch to the local bulk API (`/classify/bulk`), and stores
   `id, src_id, industry, sub_industry, sector, country` plus the full API
   response as JSON in the `meta` column of local SQLite. Pausing freezes
   the cursor; resuming continues exactly where it stopped.
3. **Sync to live** — every `sync_interval_min` (default **5 min** for local
   testing; **6 h** when approved) unsynced local results are pushed into
   `company_profile_global`, updating `industry` / `sub_industry` / `sector`
   (plus `updated_at`) matched by `src_id` (which has a unique index there).
4. **Crash-safe state** — batch cursor, config and the sync schedule all live
   in `run/data/local.db`, so pausing, resuming, and the "when is the next
   sync due" timer all survive server restarts.

**Run it**

```bash
uv sync                                            # all deps are main deps
uv run uvicorn main:app --host 0.0.0.0 --port 20128
```

Then open http://localhost:20128/admin — one URL serves everything:
`/classify` is the API, `/admin` is the panel, `/api/admin/*` is the panel's
JSON API (the page polls it every 5 s). Point the panel at your bulk API URL
(the sidebar defaults to `http://127.0.0.1:20128` — the same port the
PM2-managed API uses), pick the batch size (default **10** locally — switch to
**50** when approved) and the sync interval (default **5 min** locally —
switch to **360** = 6 h when approved), and hit ▶️ Run.

On a server, skip the terminal: `./start.sh` puts the service under PM2 (see
[Production (PM2)](#production-pm2)) — the panel is then at
http://<host>:20128/admin and `./stop.sh` / `./restart.sh` manage everything.

**Postgres credentials** default to the `data_engine` connection in
`run/config.py` and can be overridden with `PG_HOST` / `PG_PORT` / `PG_DB` /
`PG_USER` / `PG_PASSWORD` / `PG_SSLMODE` env vars (the DB's SSL handshake
hangs, so `sslmode=disable` is the default). Local state is gitignored
(`run/data/`).

---

## Project structure

```
industry-classifier-api/
├── main.py                    # Entire service: extraction, matching, FastAPI app (single file)
├── dataset/
│   ├── master_taxonomy_enriched.csv   # LLM-cleaned + keyword-enriched taxonomy (source of truth)
│   ├── master_taxonomy_unique.csv     # Pre-enrichment taxonomy (input to enrich_taxonomy_llm.py)
│   ├── master_taxonomy_clean.csv      # Regenerated output of scripts/clean_taxonomy.py
│   ├── cleanup_audit.csv              # Every merge/drop/override the cleanup made
│   └── audit_report.txt               # Latest scripts/audit_taxonomy.py output
├── models/                    # Local embedding-model cache (gitignored, populated on first run)
├── .env                       # Local configuration (gitignored)
├── pyproject.toml / uv.lock   # uv-managed dependencies, including en_core_web_sm as a wheel
├── ecosystem.config.js        # PM2 process definition
├── start.sh / stop.sh /       # PM2 lifecycle scripts
│   restart.sh / logs.sh
├── docker-compose.yml         # Qdrant service definition
├── web/                       # Admin panel frontend — one self-contained HTML page
│   └── admin.html             #   served by the API at /admin (embedded CSS + JS)
├── run/                       # Admin panel backend: engine + state (see section above)
│   ├── config.py / store.py / pg.py / engine.py
│   └── data/                  # local SQLite state (gitignored)
└── scripts/                   # Offline tooling (taxonomy maintenance, benchmarking) --
    ├── clean_taxonomy.py      #   dedupe near-identical names, fix sector labels, drop junk
    ├── enrich_taxonomy_llm.py #   LLM clean + 20 keywords/row -> master_taxonomy_enriched.csv
    ├── reindex_taxonomy.py    #   rebuild the Qdrant collection from the (enriched) CSV
    ├── audit_taxonomy.py      #   report remaining suspicious mappings in a CSV
    └── ...                    #   benchmark / model-comparison scripts (not part of the service)
```

---

## Running it

### Local development

```bash
uv sync                                          # installs everything, including en_core_web_sm
uv run uvicorn main:app --host 0.0.0.0 --port 20128 --reload
```

First run downloads and caches the embedding model into `models/` (subsequent runs load it fully offline). If the Qdrant collection is empty, the taxonomy CSV is indexed automatically on startup — no manual step required, on a fresh machine or a fresh Qdrant instance alike.

### Production (PM2)

The API service (classifier + admin panel) runs as **one** PM2 app:

```bash
./start.sh          # start the API (port 20128) under PM2
./logs.sh           # tail API logs
./stop.sh           # stop and remove from PM2
./restart.sh        # stop + start (safe to run any time)
```

`start.sh` is idempotent and safe to re-run: it clears the target port first
(whether held by a stale PM2 instance or a stray manually-launched process)
before starting, and replaces rather than duplicates any existing PM2-managed
instance. The port is set in `ecosystem.config.js` (override with `APP_PORT`).

**Hardware utilization.** The API runs as multiple uvicorn workers
(`--workers N`), so requests execute in true parallel across processes and the
box's cores are actually used (a single process is GIL-bound). `start.sh`
auto-scales `N` to the host: `workers = logical cores - 1` (one core left for
Qdrant/OS), capped by the RAM budget (~1.4 GB/worker, 65% of free RAM), with
each worker limited to `cores / workers` BLAS/OpenMP threads so total compute
threads stay near the core ceiling. Override with `APP_WORKERS=N`. The engine
threads (admin batch processor + syncer) are elected to run in exactly **one**
worker via a cross-process file lock (`run/data/engine.lock`), so worker
scaling can't cause duplicate batch processing. Per request, all keyword
vector searches go to Qdrant in **one batched call** (24 round-trips → 1).

After `./start.sh`, everything is on one URL: the API at http://<host>:20128,
the admin panel at **http://<host>:20128/admin** (served by the API itself —
no separate Streamlit process). Point the panel's sidebar at
`http://127.0.0.1:20128` and hit ▶️ Run.

### Qdrant (Docker Compose)

```bash
docker compose up -d
```

Uses the official `qdrant/qdrant` image with a named volume (`qdrant_storage`) for persistence. On a machine where that volume already exists, Compose reuses it as-is; on a fresh machine it's created empty, and the app's own startup indexing (above) populates it from the bundled CSV — either way, no manual data migration step.

---

## Design principles

A few decisions worth calling out explicitly, since they're easy to miss reading the code linearly:

- **Two independent stages, one narrow interface.** Keyword extraction knows nothing about vectors or Qdrant; vector matching knows nothing about spaCy or POS tags. They only ever exchange a list of `(phrase, weight)` tuples. Either stage can be modified or swapped without touching the other.
- **Structural signals are claimed, not layered.** Every token belongs to at most one extracted phrase. A phrase is never scored once as a whole and again as its individual words, which would otherwise silently double-count the same evidence.
- **Confidence floors matter as much as ranking.** A ranking-only approach (take the best match, or the top-K best matches) will always return *an* answer, even when nothing in the data is actually a good fit. `MIN_MATCH_SCORE` is what allows the service to prefer "Unknown" over a confident-looking wrong answer.
- **Breadth is not the same as strength.** A taxonomy category that's a mediocre match for a dozen different keywords is not more likely to be correct than a category that's an excellent match for one specific, high-value keyword. Rank-decay weighting encodes that directly into the scoring rather than relying on keyword weighting alone to sort it out.
- **The service is self-sufficient by construction.** The taxonomy CSV ships in the repo, the embedding model self-caches on first use, and the Qdrant collection self-populates when empty. A fresh checkout on a fresh machine needs no manual setup step beyond `uv sync` and a running Qdrant instance.

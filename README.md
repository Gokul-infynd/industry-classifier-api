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

**Aggregation.** Each surviving `(keyword, taxonomy row)` pair contributes:

```
contribution = cosine_score × keyword_weight × curated_discount / rank
```

`curated_discount` is `1.0` for taxonomy rows that carry a full SIC description in their embedding (rich context) and `NON_CURATED_DISCOUNT` (`0.46` by default) for rows embedded from a bare category name alone (see below) — a bare-name row needs disproportionately strong, consistent support across multiple keywords to win, rather than being able to win outright off a single generic-word collision.

Contributions are summed **per `sub_industry`** (not per full triple) across every keyword, and the sub-industry with the highest total wins. Its `industry` and `sector` are reported from whichever individual taxonomy row scored highest for it along the way.

---

## Taxonomy data

`dataset/master_taxonomy_unique.csv` holds ~4,960 rows, each a fully-specified classification leaf:

| Column | Example |
|---|---|
| `sub_industry` | `Precision Engineers` |
| `industry` | `Precision & Specialized Engineering` |
| `sector` | `Manufacturing & Industrials` |
| `sic_code` | `25620` |
| `sic_description` | `Machining` |

The **20 sectors** are a fixed, closed vocabulary (`Agriculture & Farming`, `Automotive`, `Construction & Materials`, `Consumer Goods & Services`, `Education`, `Financial Services`, `Healthcare`, `Hospitality`, `Information Technology`, `Manufacturing & Industrials`, `Marketing & Advertising`, `Media, Publishing & Entertainment`, `Pharmaceuticals & Biotechnology`, `Professional Services`, `Public Sector & Government`, `Real Estate`, `Retail`, `Telecommunications`, `Transportation & Logistics`, `Utilities & Energy`). Industry and sub-industry are far more granular and open-ended.

**What actually gets embedded** for each row is not the bare `sub_industry` name — it's the name combined with its SIC description when one is available:

```python
embed_text = f"{sub_industry}: {sic_description}"   # when sic_description is present
embed_text = sub_industry                             # otherwise
```

This matters: a bare category name like `"Clay & Clay Products"` sits, in embedding space, almost exactly on top of the literal word *clay* — so any content that happens to mention that word a lot (a company simply named Clay, say) would otherwise collide with an unrelated mining/materials category. Folding in the real description (*"gravel and sand pits; mining of clays and kaolin"*) anchors the embedding to the category's actual meaning instead of the isolated token. Rows are flagged `curated: true`/`false` in their Qdrant payload based on whether they had a description to fold in, which is what `NON_CURATED_DISCOUNT` (above) acts on.

The bundled CSV is versioned in this repo — a fresh deploy needs no external data source.

---

## API reference

### `POST /classify`

**Request body**

```json
{
  "content": "string — any length of free text describing the business",
  "domain": "string, optional — e.g. \"clay.com\""
}
```

`domain`, when supplied, is ground truth for the site's own brand/self-reference tokens (see [Brand self-reference filtering](#stage-1--multi-signal-keyword-extraction)) — it's used directly instead of being guessed from the content. Recommended whenever the caller already knows it, since a domain mention isn't always present in scraped content.

**Response `200`**

```json
{
  "sector": "Manufacturing & Industrials",
  "industry": "Precision & Specialized Engineering",
  "sub_industry": "Precision Engineers"
}
```

If no confident match is found for any field, that field is returned as `"Unknown"` rather than a guess.

**Response `400`** — `content` was empty or missing:

```json
{ "detail": "'content' must be non-empty text." }
```

**Example**

```bash
curl -X POST http://localhost:2000/classify \
  -H "Content-Type: application/json" \
  -d '{"domain": "acme-manufacturing.com", "content": "We manufacture custom sheet metal fabrication parts, precision CNC machining, and welding services for the automotive and aerospace industries."}'
```

### `POST /classify/bulk`

Same classification, for a batch. Request body is a JSON **array** (not wrapped in an object) of `{"domain": ..., "content": ...}` items — both fields optional at the schema level, so a malformed item doesn't reject the whole batch.

**Request body**

```json
[
  { "domain": "acme-manufacturing.com", "content": "..." },
  { "domain": "example.com", "content": "..." }
]
```

**Response `200`** — one result per input item, same order, each carrying its `domain` back for correlation:

```json
[
  { "domain": "acme-manufacturing.com", "sector": "Manufacturing & Industrials", "industry": "Precision & Specialized Engineering", "sub_industry": "Precision Engineers", "error": null },
  { "domain": "example.com", "sector": "Unknown", "industry": "Unknown", "sub_industry": "Unknown", "error": "'content' must be non-empty text." }
]
```

An item with empty/missing `content` doesn't fail the request — it comes back with `"Unknown"` fields and a non-null `error`, so one bad row in a large batch doesn't lose the rest of the results.

**Example**

```bash
curl -X POST http://localhost:2000/classify/bulk \
  -H "Content-Type: application/json" \
  -d '[
        {"domain": "acme-manufacturing.com", "content": "We manufacture custom sheet metal fabrication parts for the automotive and aerospace industries."},
        {"domain": "example.com", "content": "A boutique law firm specializing in corporate mergers and acquisitions."}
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
| `TAXONOMY_CSV_PATH` | `./dataset/master_taxonomy_unique.csv` | Source-of-truth taxonomy data |

Scoring behavior is controlled by constants in `main.py` (not environment variables, since they're tuned together as a set):

| Constant | Default | Meaning |
|---|---|---|
| `TOP_K_KEYWORDS` | `24` | How many ranked keywords Stage 1 hands to Stage 2 |
| `TOP_K_VECTOR_MATCHES` | `22` | Nearest-neighbor candidates fetched per keyword from Qdrant |
| `MIN_MATCH_SCORE` | `0.49` | Cosine-similarity floor below which a match is discarded |
| `NON_CURATED_DISCOUNT` | `0.46` | Score multiplier applied to taxonomy rows with no SIC description backing them |

---

## Project structure

```
industry-classifier-api/
├── main.py                    # Entire service: extraction, matching, FastAPI app (single file)
├── dataset/
│   └── master_taxonomy_unique.csv   # Versioned taxonomy source of truth
├── models/                    # Local embedding-model cache (gitignored, populated on first run)
├── .env                       # Local configuration (gitignored)
├── pyproject.toml / uv.lock   # uv-managed dependencies, including en_core_web_sm as a wheel
├── ecosystem.config.js        # PM2 process definition
├── start.sh / stop.sh /       # PM2 lifecycle scripts
│   restart.sh / logs.sh
├── docker-compose.yml         # Qdrant service definition
└── scripts/                   # Offline tooling (taxonomy maintenance, benchmarking) --
                                # not part of the running service
```

---

## Running it

### Local development

```bash
uv sync                                          # installs everything, including en_core_web_sm
uv run uvicorn main:app --host 0.0.0.0 --port 2000 --reload
```

First run downloads and caches the embedding model into `models/` (subsequent runs load it fully offline). If the Qdrant collection is empty, the taxonomy CSV is indexed automatically on startup — no manual step required, on a fresh machine or a fresh Qdrant instance alike.

### Production (PM2)

```bash
./start.sh      # kills anything already bound to the target port, then starts under PM2
./logs.sh        # tail logs
./stop.sh        # stop and remove from PM2
./restart.sh      # stop + start (safe to run any time)
```

`start.sh` is idempotent and safe to re-run: it clears the target port first (whether it's held by a stale PM2 instance or a stray manually-launched process) before starting, and replaces rather than duplicates any existing PM2-managed instance of the app. The port is set in `ecosystem.config.js`.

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

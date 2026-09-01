"""
Industry Classifier API

Single-file FastAPI server: POST {"content": "..."} with a paragraph of
text, get back the predicted sector / industry / sub_industry plus the
country detected from that same content.

Pipeline (ported from the reference app, trimmed to exactly this path):
  1. Multi-Signal Structural keyword extraction -- NER + POS-regex Phrase
     Grammar + spaCy DependencyMatcher + single-token POS fallbacks, merged
     into one non-overlapping ranked candidate list and rescaled by
     in-document frequency and a taxonomy-dictionary prior.
  2. Each ranked keyword is embedded and matched against a Qdrant collection
     of taxonomy rows (sub_industry/industry/sector); per-row scores are
     summed across keywords and the single highest-scoring row wins
     ("Top 1 Highest Cosine Score").
  3. Country pipeline: the same "content" field is run through high-precision
     country NER (the country-named-entity-recognition library -- ISO 3166-1
     dictionary matching, not a spaCy GPE model, so city names don't
     false-positive). Every detected country is returned with its alpha-2 /
     alpha-3 codes in both single and bulk responses.

Run:
    uv run uvicorn main:app --host 0.0.0.0 --port 8000
"""

import csv
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import spacy
from country_named_entity_recognition import find_countries
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, QueryRequest, VectorParams
from sentence_transformers import SentenceTransformer
from spacy.matcher import DependencyMatcher

load_dotenv()

from run import engine, pg, store

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
# Deliberately NOT "taxonomy_master" -- that name is also hardcoded by the
# reference app's own vector_service.py. Sharing a Qdrant collection name
# between two independent projects means one's schema/reindex can silently
# corrupt or wipe the other's data if they ever point at the same Qdrant
# instance (as they do here, both defaulting to localhost:6333).
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "industry_classifier_taxonomy")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-mpnet-base-v2")
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", os.path.join(BASE_DIR, "models"))
TAXONOMY_CSV_PATH = os.getenv("TAXONOMY_CSV_PATH", os.path.join(BASE_DIR, "dataset", "master_taxonomy_enriched.csv"))

# Tuned via Bayesian search (Optuna/TPE, 200 trials) against a 21-case
# labeled benchmark: 95.2% accuracy (20/21) vs. 90.5% (19/21) at the prior
# defaults (20/12/0.42/0.5). See scripts/optimize_hyperparams.py.
TOP_K_KEYWORDS = 24
TOP_K_VECTOR_MATCHES = 22


# =============================================================================
# Multi-Signal Structural Keyword Extraction
# =============================================================================

POS_CODE_MAP = {
    'NOUN': 'N', 'PROPN': 'P', 'ADJ': 'J', 'ADP': 'A',
    'VERB': 'V', 'NUM': 'U', 'ADV': 'D',
}
# Single tokens that are generic institution/brand-suffix words. When spaCy
# tags one of these alone as an ORG/PRODUCT entity it's a brand-tail artifact,
# not a name -- see KeywordExtractor._ner_candidates.
_GENERIC_INSTITUTION_TOKENS = {
    "academy", "school", "college", "university", "institute", "institution",
    "club", "centre", "center", "group", "company", "corporation", "corp",
    "foundation", "association", "society", "organisation", "organization",
    "ministry", "department", "agency", "authority", "office", "services",
    "solutions", "systems", "llc", "ltd", "inc", "gmbh", "plc",
    "council", "commission", "committee", "trust", "charity", "community",
}
_UNIT_HINT_RE = re.compile(
    r'^(mw|gw|kw|kg|km|mi|ft|sqft|hr|hrs|hour|hours|day|days|year|years|'
    r'employees|percent|users|customers|k|m|b|bn|mn|million|billion)$', re.IGNORECASE
)
# name, regex over POS-code string, structural weight, require a NOUN present.
# Quantifiers are bounded (not "+") so a POS-tagging slip on a punctuation-
# adjacent token can't chain a whole run-on sentence into one "phrase".
PHRASE_GRAMMAR_PATTERNS = [
    ("propn_run",        re.compile(r'P{2,6}'),              1.00, True),   # "Amazon Web Services"
    ("noun_phrase",      re.compile(r'[JN]{2,6}'),            1.00, False),  # "commercial real estate"
    ("prep_noun_phrase", re.compile(r'N{1,4}A[JN]{0,4}N{1,4}'), 0.95, False),  # "operation of gravel pits"
    ("verb_noun_phrase", re.compile(r'V[JN]{0,4}N{1,3}'),     0.60, False),  # "manufacture textiles"
    ("num_unit_phrase",  re.compile(r'U[JN]{0,3}N'),          0.30, False),  # "500 MW capacity"
]
# A legitimate phrase from clean running text never contains brackets/quotes;
# their presence means a punctuation token got fused into a POS-tagged span.
_STRAY_PUNCT_RE = re.compile(r'[()\[\]{}"“”]')

# This endpoint only receives raw `content` -- no company_name/domain field to
# derive brand-self-reference tokens from (unlike the reference app). Without
# excluding them, a company's own name repeated in nav/footer/copyright text
# gets treated as a classification signal, and when that name happens to be a
# common noun (e.g. "Clay") it collides with an unrelated taxonomy category
# literally named after that word ("Clay & Clay Products"). So the brand is
# auto-detected from the content itself instead.
_DOMAIN_MENTION_RE = re.compile(r'\b([a-z0-9-]+)\.(?:com|io|co|net|org|ai|app|so|dev)\b', re.IGNORECASE)
_CAPITALIZED_WORD_RE = re.compile(r'\b[A-Z][a-zA-Z]{2,}\b')
_KNOWN_PLATFORM_DOMAINS = {
    "github", "youtube", "linkedin", "twitter", "x", "facebook", "instagram",
    "tiktok", "slack", "medium", "google", "microsoft", "apple", "amazon",
    "salesforce", "hubspot", "zoom", "notion", "figma", "canva", "openai",
    "anthropic", "stripe", "spotify", "reddit", "pinterest", "whatsapp",
    "telegram", "discord", "vimeo", "dropbox", "airtable", "calendly",
}


def detect_brand_tokens(raw_text: str) -> set:
    """
    Infers the publishing site's own brand token(s) straight from the raw
    content: any "word.com"/"word.io"/etc. domain mention that isn't a
    well-known third-party platform is a candidate for the site's own
    domain; if that same word is also the most frequent capitalized word in
    the body text, that's strong corroboration it's the self-referenced
    brand rather than a coincidental domain mention. Must run on the raw
    text (before URL-stripping cleanup removes the domain mentions).
    """
    domain_hits = [d.lower() for d in _DOMAIN_MENTION_RE.findall(raw_text) if len(d) > 2]
    candidates = [d for d in domain_hits if d not in _KNOWN_PLATFORM_DOMAINS]
    if not candidates:
        return set()

    domain_counts: Dict[str, int] = {}
    for d in candidates:
        domain_counts[d] = domain_counts.get(d, 0) + 1
    top_domain = max(domain_counts.items(), key=lambda kv: kv[1])[0]
    return {top_domain}


_TLD_SUFFIX_RE = re.compile(r'\.(com|io|co|net|org|ai|app|so|dev|uk|us|biz|info)$', re.IGNORECASE)


def brand_tokens_from_domain(domain: str) -> set:
    """
    When the caller supplies the company's own domain directly, that's
    ground truth -- no need to guess it from the content the way
    detect_brand_tokens() does. Strips scheme/www/path and the TLD, then
    takes every remaining alphabetic label as a brand token, so
    "https://sculpt.clay.com/foo" -> {"sculpt", "clay"} (both the
    subdomain and the registrable name are self-references worth excluding).
    """
    if not domain:
        return set()
    raw = re.sub(r'^https?://', '', domain.strip(), flags=re.IGNORECASE)
    raw = re.sub(r'^www\.', '', raw, flags=re.IGNORECASE)
    raw = raw.split('/')[0]
    raw = _TLD_SUFFIX_RE.sub('', raw)
    return {part.lower() for part in re.findall(r'[A-Za-z]{2,}', raw)}


class KeywordExtractor:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")

        self.dep_matcher = DependencyMatcher(self.nlp.vocab)
        # Head NOUN <- compound/amod modifier child, recursed at extraction
        # time to also catch chained compounds ("supply chain management").
        self.dep_matcher.add("COMPOUND_MOD", [[
            {"RIGHT_ID": "head", "RIGHT_ATTRS": {"POS": "NOUN"}},
            {"LEFT_ID": "head", "REL_OP": ">", "RIGHT_ID": "child", "RIGHT_ATTRS": {"DEP": "compound"}},
        ]])
        self.dep_matcher.add("AMOD_MOD", [[
            {"RIGHT_ID": "head", "RIGHT_ATTRS": {"POS": "NOUN"}},
            {"LEFT_ID": "head", "REL_OP": ">", "RIGHT_ID": "child", "RIGHT_ATTRS": {"DEP": "amod"}},
        ]])

        self._taxonomy_exact: Optional[set] = None
        self._taxonomy_words: Optional[set] = None

        self.boilerplate_patterns = [
            r'skip\s+to\s+content', r'terms\s+of\s+service', r'privacy\s+policy',
            r'cookie\s+settings', r'all\s+rights\s+reserved', r'start\s+free\s+trial',
            r'get\s+a\s+demo', r'log\s+in', r'sign\s+up',
            r'facebook\s+twitter\s+linkedin\s+youtube', r'lorem\s+ipsum',
            # Consent-banner / cookie-gate boilerplate (very common in scraped
            # pages; "Reject" / "Manage settings" / "Accept cookies" are not
            # classification signals, and "Privacy | Cookies" is a nav footer).
            r'privacy\s*\|\s*cookies', r'cookie\s+policy',
            r'(accept|reject|manage)\s+cookies?', r'manage\s+settings',
            r'our\s+site\s+uses\s+cookies', r'we\s+use\s+cookies',
            # Web-agency credit lines ("Website Design, Development and
            # Hosting by Selvam" describes the *agency*, not the business).
            r'website\s+design[^.]{0,80}?by\s+[A-Za-z][a-zA-Z\'’ -]{1,40}',
            r'(designed|developed|powered)\s+by\s+[A-Za-z][a-zA-Z\'’ -]{1,40}',
            # Social/feed widgets.
            r'free\s+instagram\s+feed\s+widget', r'instagram\s+feed',
        ]
        self.stop_words = set(self.nlp.Defaults.stop_words) | {
            'link', 'slot', 'description', 'button', 'menu', 'header', 'footer',
            'icon', 'page', 'click', 'form', 'skip', 'content', 'terms', 'privacy',
            'http', 'https', 'www', 'com', 'org', 'home', 'site', 'view', 'read', 'open',
        }

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r'http[s]?://\S+|www\.\S+', '', text)
        cleaned = re.sub(r'<[^>]+>', ' ', cleaned)
        for pat in self.boilerplate_patterns:
            cleaned = re.sub(pat, ' ', cleaned, flags=re.IGNORECASE)
        return re.sub(r'\s+', ' ', cleaned).strip()

    def is_valid_keyword(self, kw: str, extra_stopwords: Optional[set] = None) -> bool:
        kw_lower = kw.lower().strip()
        if len(kw_lower) < 3 or kw_lower.isnumeric():
            return False
        excluded = self.stop_words | (extra_stopwords or set())
        return not set(kw_lower.split()).issubset(excluded)

    def _strip_brand_tokens(self, phrase: str, extra_stopwords: Optional[set]) -> str:
        """Removes only the brand tokens from within a multi-word phrase
        (e.g. "Clay Data" -> "Data") rather than discarding the whole
        candidate, so the surviving context words still get to vote."""
        if not extra_stopwords:
            return phrase
        kept = [tok for tok in phrase.split() if re.sub(r'[^A-Za-z]', '', tok).lower() not in extra_stopwords]
        return ' '.join(kept).strip()

    def _try_claim(self, claimed: List[bool], start: int, end: int) -> bool:
        if any(claimed[start:end]):
            return False
        for i in range(start, end):
            claimed[i] = True
        return True

    def _pos_code_string(self, doc) -> str:
        return ''.join(POS_CODE_MAP.get(t.pos_, 'X') for t in doc)

    def _ner_candidates(self, doc, claimed: List[bool]):
        target_ents = {'ORG', 'PRODUCT', 'GPE', 'WORK_OF_ART', 'LAW', 'MONEY'}
        out = []
        for ent in sorted(doc.ents, key=lambda e: e.start):
            if ent.label_ not in target_ents:
                continue
            # A single-token ORG/PRODUCT that is a generic institution word
            # ("Academy", "School", "Club", "Group", "Centre"...) is almost
            # always the truncated tail of a brand that the small model split
            # off and tagged alone -- not a real organization name. It must not
            # carry the full 1.20 NER weight: e.g. "Unity Martial Arts Academy"
            # repeatedly yields a bare 'Academy' ORG that would outrank the
            # genuine 'martial arts' phrase. Reject it here; the single-token
            # tiers still pick the word up at a much lower weight.
            if (ent.end - ent.start) == 1 and ent.text.strip().lower() in _GENERIC_INSTITUTION_TOKENS:
                continue
            # A legitimate entity is rarely long and never contains a finite
            # verb -- catches the small model mistagging a whole clause as one entity.
            if (ent.end - ent.start) > 8 or any(t.pos_ in ('VERB', 'AUX') for t in ent):
                continue
            if not self._try_claim(claimed, ent.start, ent.end):
                continue
            out.append((ent.start, ent.end, ent.text.strip(), "ner", 1.20))
        return out

    def _phrase_grammar_candidates(self, doc, code_str: str, claimed: List[bool], patterns):
        out = []
        for name, pattern, weight, require_noun in patterns:
            for m in pattern.finditer(code_str):
                start, end = m.start(), m.end()
                if require_noun and 'N' not in m.group():
                    continue
                if not self._try_claim(claimed, start, end):
                    continue
                out.append((start, end, doc[start:end].text.strip(), name, weight))
        return out

    def _dependency_candidates(self, doc, claimed: List[bool]):
        try:
            matches = self.dep_matcher(doc)
        except Exception:
            return []

        head_children: Dict[int, set] = {}
        for _match_id, token_ids in matches:
            head_i, child_i = token_ids[0], token_ids[1]
            head_children.setdefault(head_i, set()).add(child_i)

        def collect(head_i: int, seen: set) -> set:
            acc = set(head_children.get(head_i, set()))
            for c in list(acc):
                if c in head_children and c not in seen:
                    seen.add(c)
                    acc |= collect(c, seen)
            return acc

        # Topmost heads (not themselves anyone's child) first, so a chained
        # compound is captured as one full span rather than piecemeal.
        all_children = set()
        for cs in head_children.values():
            all_children |= cs
        ordered_heads = sorted(head_children.keys(), key=lambda h: (h in all_children, h))

        out = []
        for head_i in ordered_heads:
            span_tokens = collect(head_i, {head_i}) | {head_i}
            if len(span_tokens) < 2:
                continue
            start, end = min(span_tokens), max(span_tokens) + 1
            # A mistagged edge can link non-adjacent tokens; if the min..max
            # span is much wider than the tokens actually collected it would
            # silently swallow unrelated words in between -- skip it.
            if (end - start) > len(span_tokens) + 2:
                continue
            if not self._try_claim(claimed, start, end):
                continue
            out.append((start, end, doc[start:end].text.strip(), "dependency_pair", 0.90))
        return out

    def _single_token_candidates(self, doc, claimed: List[bool], tier_pos: set, weight: float, source: str, require_unit_context: bool = False, extra_stopwords: Optional[set] = None):
        out = []
        for i, token in enumerate(doc):
            if claimed[i] or token.pos_ not in tier_pos or token.dep_ == 'aux':
                continue
            kw = token.text.strip()
            if not self.is_valid_keyword(kw, extra_stopwords):
                continue
            if require_unit_context:
                prev_txt = doc[i - 1].text if i > 0 else ''
                next_txt = doc[i + 1].text if i + 1 < len(doc) else ''
                if not (_UNIT_HINT_RE.match(prev_txt) or _UNIT_HINT_RE.match(next_txt)):
                    continue
            claimed[i] = True
            out.append((i, i + 1, kw, source, weight))
        return out

    def _phrase_frequency(self, cleaned_text_lower: str, phrase_lower: str) -> int:
        try:
            return len(re.findall(r'(?<!\w)' + re.escape(phrase_lower) + r'(?!\w)', cleaned_text_lower))
        except re.error:
            return 1

    def _load_taxonomy_dictionary(self):
        if self._taxonomy_exact is not None:
            return
        self._taxonomy_exact, self._taxonomy_words = set(), set()
        try:
            with open(TAXONOMY_CSV_PATH, newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    for col in ('sub_industry', 'industry', 'sector'):
                        name = (row.get(col) or '').strip()
                        if not name:
                            continue
                        self._taxonomy_exact.add(name.lower())
                        for w in re.findall(r'[a-z]{4,}', name.lower()):
                            if w not in self.stop_words:
                                self._taxonomy_words.add(w)
        except Exception as e:
            print(f"Warning: could not load taxonomy dictionary: {e}")

    def _taxonomy_prior_boost(self, phrase_lower: str) -> float:
        self._load_taxonomy_dictionary()
        if phrase_lower in self._taxonomy_exact:
            return 1.50
        words = [w for w in re.findall(r'[a-z]{4,}', phrase_lower) if w not in self.stop_words]
        if any(w in self._taxonomy_words for w in words):
            return 1.15
        return 1.0

    def extract(self, text: str, top_k: int = TOP_K_KEYWORDS, domain: Optional[str] = None) -> List[Tuple[str, float]]:
        """Public interface: ranked list of (phrase, normalized_weight) tuples.

        Kept as the narrow contract between Stage 1 and Stage 2 (and used by
        the offline benchmark scripts); the richer per-keyword metadata lives
        in extract_full() for debug output.
        """
        return [(c["phrase"], c["final_score"]) for c in self.extract_full(text, top_k, domain)]

    def extract_full(self, text: str, top_k: int = TOP_K_KEYWORDS, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        """Same ranking as extract(), but returns the full per-keyword record
        (phrase, structural weight, in-document frequency, taxonomy prior
        boost, normalized final weight) for analysis/debug endpoints.

        Brand handling: a caller-supplied domain is only trusted when it looks
        like a real domain (contains a dot + TLD). Junk values like "string"
        or "example" -- often placeholder payloads -- must not silently
        disable brand auto-detection, so they fall back to it.
        """
        if domain and not re.search(r'\.[a-z]{2,}$', domain.strip(), re.IGNORECASE):
            domain = None  # junk domain: fall back to auto-detection
        # If the caller supplies the domain, it's ground truth -- derive brand
        # tokens directly from it rather than guessing from the content.
        # Otherwise fall back to auto-detecting a self-referenced domain
        # mention in the raw text (before URL-stripping removes it) so
        # self-references never get treated as a classification signal.
        extra_stopwords = brand_tokens_from_domain(domain) if domain else detect_brand_tokens(text)

        cleaned = self.clean_text(text)
        if not cleaned:
            return []

        doc = self.nlp(cleaned)
        claimed = [False] * len(doc)
        code_str = self._pos_code_string(doc)
        high_patterns = [p for p in PHRASE_GRAMMAR_PATTERNS if p[2] >= 0.9]
        low_patterns = [p for p in PHRASE_GRAMMAR_PATTERNS if p[2] < 0.9]

        raw_candidates = []
        raw_candidates += self._ner_candidates(doc, claimed)
        raw_candidates += self._phrase_grammar_candidates(doc, code_str, claimed, high_patterns)
        raw_candidates += self._dependency_candidates(doc, claimed)
        raw_candidates += self._phrase_grammar_candidates(doc, code_str, claimed, low_patterns)
        raw_candidates += self._single_token_candidates(doc, claimed, {'PROPN'}, 0.60, "propn_single", extra_stopwords=extra_stopwords)
        raw_candidates += self._single_token_candidates(doc, claimed, {'ADJ'}, 0.50, "adj_single", extra_stopwords=extra_stopwords)
        raw_candidates += self._single_token_candidates(doc, claimed, {'NOUN', 'VERB'}, 0.40, "noun_verb_single", extra_stopwords=extra_stopwords)
        raw_candidates += self._single_token_candidates(doc, claimed, {'NUM'}, 0.20, "num_single", require_unit_context=True, extra_stopwords=extra_stopwords)
        raw_candidates += self._single_token_candidates(doc, claimed, {'ADV'}, 0.10, "adv_single", extra_stopwords=extra_stopwords)

        cleaned_lower = cleaned.lower()
        scored = []
        for _start, _end, phrase, _source, weight in raw_candidates:
            phrase = self._strip_brand_tokens(phrase.strip(), extra_stopwords)
            if not phrase or _STRAY_PUNCT_RE.search(phrase) or not self.is_valid_keyword(phrase, extra_stopwords):
                continue
            phrase_lower = phrase.lower()
            freq = max(1, self._phrase_frequency(cleaned_lower, phrase_lower))
            taxonomy_boost = self._taxonomy_prior_boost(phrase_lower)
            scored.append({"phrase": phrase, "structural_weight": weight, "freq": freq, "taxonomy_boost": taxonomy_boost})

        if not scored:
            return []

        # Collapse repeated mentions of the same phrase to one ranked slot.
        deduped: Dict[str, Dict[str, Any]] = {}
        for c in scored:
            key = c["phrase"].lower()
            existing = deduped.get(key)
            if existing is None or c["structural_weight"] > existing["structural_weight"]:
                deduped[key] = c
        scored = list(deduped.values())

        max_freq = max(c["freq"] for c in scored) or 1
        for c in scored:
            importance = 0.35 + 0.65 * (c["freq"] / max_freq)
            c["final_score"] = c["structural_weight"] * importance * c["taxonomy_boost"]

        max_final = max(c["final_score"] for c in scored) or 1.0
        for c in scored:
            c["final_score"] = round(c["final_score"] / max_final, 4)

        scored.sort(key=lambda c: c["final_score"], reverse=True)
        return scored[:top_k]


# =============================================================================
# Vector Taxonomy Matching (Qdrant)
# =============================================================================

def _parse_keywords(raw) -> List[str]:
    """Parse a taxonomy CSV `keywords` cell (JSON array string) into a list.
    Falls back to pipe/comma-separated if the cell isn't JSON."""
    if not raw:
        return []
    raw = str(raw).strip()
    if not raw:
        return []
    try:
        kws = json.loads(raw)
    except Exception:
        kws = [p.strip() for p in re.split(r"[|,]", raw) if p.strip()]
    return [str(k).strip() for k in kws if str(k).strip()]


def taxonomy_point_specs(csv_rows) -> List[Dict[str, Any]]:
    """Expand taxonomy CSV rows into flat point specs for embedding.

    Each taxonomy row becomes:
      1. one ANCHOR point    — embed_text = f"{sub_industry}: {sic_description}"
         (or the bare category name when there is no description), which is
         the classic single-point embedding.
      2. one KEYWORD point per stored keyword phrase — embed_text = the bare
         phrase, matching the short-phrase style of Stage-1 query keywords so
         similarity is strongest where both sides are embedded alike.

    Every point shares the row's payload; `point_type` ("anchor"|"keyword")
    distinguishes the two so per-type weighting (e.g. a keyword-point discount)
    can be applied later without reindexing. Keyword points are `curated: true`
    (rich, specific text) so they are NOT hit with NON_CURATED_DISCOUNT.

    Returns a list of dicts:
      {embed_text, sub_industry, industry, sector, curated, sic_code,
       sic_description, point_type}
    """
    specs: List[Dict[str, Any]] = []
    for row in csv_rows:
        sub = (row.get("sub_industry") or "").strip()
        ind = (row.get("industry") or "").strip()
        sec = (row.get("sector") or "").strip()
        sic_desc = (row.get("sic_description") or "").strip()
        name = sub or ind or sec
        if not name:
            continue
        sic_code = (row.get("sic_code") or "").strip()
        base_payload = {
            "sub_industry": sub, "industry": ind, "sector": sec,
            "sic_code": sic_code, "sic_description": sic_desc,
        }
        anchor_text = f"{name}: {sic_desc}" if sic_desc else name
        specs.append({
            "embed_text": anchor_text, "curated": bool(sic_desc),
            "point_type": "anchor", **base_payload,
        })
        for kw in _parse_keywords(row.get("keywords")):
            specs.append({
                "embed_text": kw, "curated": True,
                "point_type": "keyword", **base_payload,
            })
    return specs


class TaxonomyVectorService:
    def __init__(self):
        self.model = self._load_or_download_model(EMBEDDING_MODEL)
        self.vector_size = self.model.get_embedding_dimension()
        self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._ensure_indexed()

    def _load_or_download_model(self, model_name: str) -> SentenceTransformer:
        """Load from the local models/ cache if present (offline, no Hub
        traffic); otherwise download once and save it there for next time."""
        os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
        local_path = os.path.join(MODEL_CACHE_DIR, model_name.replace("/", "_"))
        if os.path.isdir(local_path) and os.listdir(local_path):
            print(f"Loading '{model_name}' from local cache (offline).")
            return SentenceTransformer(local_path)
        print(f"'{model_name}' not cached locally -- downloading once...")
        model = SentenceTransformer(model_name)
        model.save(local_path)
        return model

    def _ensure_indexed(self):
        """Create the collection if missing, and populate it from the bundled
        taxonomy CSV if it's empty -- makes a fresh deploy self-sufficient."""
        if not self.qdrant.collection_exists(QDRANT_COLLECTION):
            self.qdrant.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
        info = self.qdrant.get_collection(QDRANT_COLLECTION)
        points_count = getattr(info, "points_count", 0) or 0
        if points_count == 0:
            self._index_taxonomy_csv()

    def _index_taxonomy_csv(self):
        if not os.path.exists(TAXONOMY_CSV_PATH):
            print(f"Warning: taxonomy CSV not found at {TAXONOMY_CSV_PATH}; collection stays empty.")
            return

        with open(TAXONOMY_CSV_PATH, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        specs = taxonomy_point_specs(rows)
        n_anchors = sum(1 for s in specs if s["point_type"] == "anchor")
        n_keywords = len(specs) - n_anchors

        print(f"Indexing {len(specs)} points ({n_anchors} anchors + {n_keywords} keyword "
              f"points from {len(rows)} rows) into '{QDRANT_COLLECTION}'...")
        batch_size = 256
        for i in range(0, len(specs), batch_size):
            batch = specs[i:i + batch_size]
            vectors = self.model.encode([s["embed_text"] for s in batch]).tolist()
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
            self.qdrant.upsert(collection_name=QDRANT_COLLECTION, points=points)
        print("Taxonomy indexing complete.")

    # Non-curated rows (no SIC description backing them) get a score penalty
    # relative to curated ones -- they need disproportionately strong,
    # consistent support across keywords to outrank a curated row, instead of
    # winning outright off one generic-word collision.
    # Below this raw cosine score, a match isn't a reliable industry signal
    # regardless of rank or keyword weight -- see classify()'s docstring,
    # point 3.
    # Both tuned via Bayesian search (Optuna/TPE, 200 trials) against a
    # 21-case labeled benchmark alongside TOP_K_KEYWORDS/TOP_K_VECTOR_MATCHES
    # above: 95.2% accuracy (20/21) vs. 90.5% (19/21) at the prior defaults
    # (0.5/0.42). See scripts/optimize_hyperparams.py.
    NON_CURATED_DISCOUNT = 0.46
    MIN_MATCH_SCORE = 0.49
    # Near-tie sector resolution: when the top-2 sub_industries land within
    # this relative margin of each other, the #1 slot alone is not a reliable
    # sector signal (seen in practice: 'Conference Centers' 0.6194 vs
    # 'Concierge Services' 0.6193 on the same hotel page -- a coin flip).
    # Instead of trusting #1 blindly, count sector support among the top-K
    # scored rows and let a strict majority sector break the tie.
    SECTOR_TIE_MARGIN = 0.10   # relative margin (0.10 = 10%) below which a tie-break applies
    SECTOR_TIE_TOP_N = 5       # how many top rows vote on the sector
    # Above this relative margin the #1 row is trusted outright.
    CONFIDENT_MARGIN = 0.25    # margin >= 25% => "confident"
    AMBIGUOUS_MARGIN = 0.05    # margin < 5% => explicitly flagged "ambiguous"
    DETAILS_TOP_MATCHES = 8    # how many scored rows to expose in details
    DETAILS_HITS_PER_KEYWORD = 5  # how many Qdrant hits to expose per keyword

    def classify(self, keyword_scores: List[Tuple[str, float]], top_k: int = TOP_K_VECTOR_MATCHES,
                 include_details: bool = False) -> Dict[str, Any]:
        """
        Embeds each ranked keyword, queries the taxonomy collection, and
        aggregates per sub_industry across all keywords. The single
        highest-scoring sub_industry wins.

        Two corrections vs. a naive flat sum of raw top-K scores, both found
        by tracing a real misclassification (a luxury real estate site
        landing on the generic "Property Lettings, Management, Development
        and Sales" instead of the exact "Luxury Real Estate" row that exists
        in the taxonomy):

        1. Per-keyword dedup by sub_industry. The taxonomy has ~65 sub_industry
           names indexed multiple times under different sector values (e.g.
           "Specialized Consumer Services" x4, "Apparel" x4) -- legitimate
           cross-sector categories in some cases, inconsistent data entry in
           others. Either way, a single keyword match against that name
           should count once, not once per sector duplicate; without this a
           keyword that happens to hit a duplicated name gets 2-4x the
           influence of one that hits a uniquely-named row.

        2. Rank-decay (1/rank) instead of flat summation. A flat sum lets a
           *mediocre* match (e.g. rank 7 of 12) contribute its full raw score,
           identical to a rank-1 match -- so a generic row that's a "decent
           enough" match for many different keywords (broad but shallow)
           systematically outscores a specific row that's the single *best*
           match for one keyword (narrow but deep). Traced on the actual
           case: "real estate" (the dominant keyword) ranked the generic
           "Property Lettings..." row 7th of 8 at raw score 0.480, which a
           flat sum credited in full; "luxury real estate" ranked the exact
           "Luxury Real Estate" row 1st at 0.660, but that keyword itself
           carried lower weight (0.689 vs 1.0) since the bare phrase appears
           more often on the page than the qualified one. Rank-decay lets the
           #1-ranked specific match outweigh the #7-ranked generic one instead
           of both counting equally.

        3. Minimum match score floor. Rank-decay alone traded one failure
           mode for another: a keyword with no genuine industry meaning
           (e.g. a bare location name like "Dubai", heavily weighted just
           because it's mentioned often) still returns *some* nearest
           neighbor at rank 1 even if the best available match is a poor
           one (raw cosine ~0.39, e.g. "Dubai" -> "Lebanese Restaurants" --
           an artifact of restaurant listings mentioning cities a lot, not a
           real signal). Under pure rank-decay that gets treated as a
           confident rank-1 vote and can outweigh the correct answer. A
           match below MIN_MATCH_SCORE is dropped before rank-decay is
           applied, regardless of rank or keyword weight -- verified against
           the same Tryfan content this was traced from: rank-decay alone
           still picked the wrong row, adding the floor fixed it with a
           comfortable margin.

        4. Near-tie sector resolution. The raw aggregation trusts the #1
           sub_industry outright, which is right when it wins by a clear
           margin but a coin flip when it doesn't -- e.g. a hotel page whose
           'conference facilities' keyword edges out 'concierge service' by
           0.0001, dragging the sector from Hospitality to Professional
           Services. When the top-2 margin is <= SECTOR_TIE_MARGIN, the
           top-SECTOR_TIE_TOP_N scored rows vote by sector and a strict
           majority sector picks the winner (its highest-scoring row). A
           split vote (no strict majority) leaves the #1 row in charge.

        Final aggregation groups by sub_industry alone (not the full
        sub_industry/industry/sector triple) so per-keyword dedup actually
        consolidates across keywords too; the winning sub_industry reports
        the industry/sector from whichever underlying point scored highest
        for it.

        When include_details=True the returned dict additionally carries
        'confidence' / 'ambiguous' / 'resolution' / 'winner_margin' and a
        full 'details' block (keywords used, per-keyword Qdrant hits with
        cosine/distance, top scored rows, sector totals) for debugging.
        """
        if not keyword_scores:
            return {"sector": "Unknown", "industry": "Unknown", "sub_industry": "Unknown",
                    "confidence": 0.0, "ambiguous": True, "resolution": "no_keywords",
                    "winner_margin": 0.0}

        keywords = [kw for kw, _ in keyword_scores]
        vectors = self.model.encode(keywords).tolist()

        sub_scores: Dict[str, float] = {}
        sub_best_point: Dict[str, Dict[str, Any]] = {}  # sub_industry -> payload of its best-scoring hit seen so far
        keyword_hits_detail = []  # per-keyword top hits, for debug output

        # All keyword searches go out in ONE batched Qdrant call instead of
        # one round-trip per keyword (24x fewer HTTP round-trips per request).
        # Results come back in request order, so per-keyword processing below
        # is unchanged.
        batch_responses = self.qdrant.query_batch_points(
            collection_name=QDRANT_COLLECTION,
            requests=[QueryRequest(query=v, limit=top_k, with_payload=True) for v in vectors],
        )

        for (_, weight), batch_resp in zip(keyword_scores, batch_responses):
            hits = batch_resp.points

            deduped_hits = []
            seen_subs = set()
            for hit in hits:
                if hit.score < self.MIN_MATCH_SCORE:
                    continue
                sub = hit.payload.get("sub_industry", "")
                if sub in seen_subs:
                    continue
                seen_subs.add(sub)
                deduped_hits.append(hit)

            if include_details:
                keyword_hits_detail.append({
                    "phrase": keywords[len(keyword_hits_detail)],
                    "weight": weight,
                    "hits": [
                        {
                            "sub_industry": h.payload.get("sub_industry", ""),
                            "industry": h.payload.get("industry", ""),
                            "sector": h.payload.get("sector", ""),
                            "cosine": round(h.score, 4),
                            "distance": round(1.0 - h.score, 4),  # Qdrant cosine distance
                            "curated": h.payload.get("curated", True),
                            "point_type": h.payload.get("point_type", "anchor"),
                        }
                        for h in deduped_hits[: self.DETAILS_HITS_PER_KEYWORD]
                    ],
                })

            for rank, hit in enumerate(deduped_hits, start=1):
                sub = hit.payload.get("sub_industry", "")
                discount = 1.0 if hit.payload.get("curated", True) else self.NON_CURATED_DISCOUNT
                contribution = hit.score * weight * discount / rank
                sub_scores[sub] = sub_scores.get(sub, 0.0) + contribution
                if sub not in sub_best_point or hit.score > sub_best_point[sub]["_score"]:
                    sub_best_point[sub] = {**hit.payload, "_score": hit.score}

        if not sub_scores:
            return {"sector": "Unknown", "industry": "Unknown", "sub_industry": "Unknown",
                    "confidence": 0.0, "ambiguous": True, "resolution": "no_matches",
                    "winner_margin": 0.0}

        ranked = sorted(sub_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_sub, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        winner_margin = (best_score - second_score) / best_score if best_score > 0 else 0.0

        resolution = "top1"
        if len(ranked) >= 2 and winner_margin <= self.SECTOR_TIE_MARGIN:
            top_n = ranked[: self.SECTOR_TIE_TOP_N]
            sector_votes: Dict[str, int] = {}
            for sub, _ in top_n:
                sec = sub_best_point[sub].get("sector") or "Unknown"
                sector_votes[sec] = sector_votes.get(sec, 0) + 1
            winning_sector, votes = max(sector_votes.items(), key=lambda kv: kv[1])
            if votes > len(top_n) // 2:  # strict majority only -- a split vote leaves #1 alone
                winner_sec = sub_best_point[best_sub].get("sector") or "Unknown"
                if winning_sector != winner_sec:
                    # Pick the highest-scoring row within the majority sector.
                    for sub, _ in top_n:
                        if (sub_best_point[sub].get("sector") or "Unknown") == winning_sector:
                            best_sub = sub
                            break
                    resolution = f"sector_majority:{winning_sector}"

        best_payload = sub_best_point[best_sub]
        confidence = min(1.0, max(0.0, winner_margin / self.CONFIDENT_MARGIN))
        result: Dict[str, Any] = {
            "sector": best_payload.get("sector") or "Unknown",
            "industry": best_payload.get("industry") or "Unknown",
            "sub_industry": best_sub or "Unknown",
            "confidence": round(confidence, 3),
            "ambiguous": winner_margin < self.AMBIGUOUS_MARGIN,
            "resolution": resolution,
            "winner_margin": round(winner_margin, 4),
        }

        if include_details:
            max_score = best_score or 1.0
            sector_totals: Dict[str, float] = {}
            for sub, sc in ranked:
                sec = sub_best_point[sub].get("sector") or "Unknown"
                sector_totals[sec] = sector_totals.get(sec, 0.0) + sc
            result["details"] = {
                "keywords": [
                    {"phrase": kw, "weight": round(w, 4)}
                    for kw, w in keyword_scores[: self.DETAILS_TOP_MATCHES * 3]
                ],
                "top_matches": [
                    {
                        "sub_industry": sub,
                        "industry": sub_best_point[sub].get("industry") or "Unknown",
                        "sector": sub_best_point[sub].get("sector") or "Unknown",
                        "score": round(sc, 4),
                        "score_percent": round(100.0 * sc / max_score, 2),
                        "curated": sub_best_point[sub].get("curated", True),
                        "point_type": sub_best_point[sub].get("point_type", "anchor"),
                        "sic_code": sub_best_point[sub].get("sic_code", ""),
                        "sic_description": sub_best_point[sub].get("sic_description", ""),
                    }
                    for sub, sc in ranked[: self.DETAILS_TOP_MATCHES]
                ],
                "sector_totals": {sec: round(sc, 4) for sec, sc in
                                  sorted(sector_totals.items(), key=lambda kv: kv[1], reverse=True)},
                "keyword_hits": keyword_hits_detail,
                "n_keywords": len(keyword_scores),
                "n_scored_rows": len(ranked),
            }
        return result


# =============================================================================
# Country Detection (content pipeline)
# =============================================================================

# The library's case-insensitive mode (is_ignore_case=True) also matches the
# English pronoun "us" as the United States -- scraped content is full of
# "Contact us" / "Visit us" / "Email us". The library has no built-in way to
# exclude it, so filter here: a match whose matched text is the 2-letter "us"
# that is NOT written in uppercase in the source is treated as the pronoun,
# not the country. Real mentions ("US", "USA", "U.S.", "United States",
# "the us" written lowercase) still match; only bare lowercase "us"/"Us"
# (which is overwhelmingly the pronoun in prose) is dropped.
def _is_pronoun_us(match) -> bool:
    group = match.group()
    return group.lower() == "us" and not group.isupper()


def detect_countries(text: Optional[str]) -> List[Dict[str, Any]]:
    """
    High-precision country NER over the same `content` the industry
    classifier sees (scraped page text -- nav, footer, copyright lines and
    body), using the country-named-entity-recognition library (matches text
    against official ISO 3166-1 country variants and handles context
    ambiguity -- e.g. "Georgia" the US state vs. Georgia the country --
    without spaCy GPE city-name false positives).

    Returns a list of unique countries in order of first mention, each as a
    dict with the ISO alpha-2 / alpha-3 codes, official name, numeric code,
    and the exact matched text span from the content. Empty list when no
    content was supplied or no country was found.
    """
    if not text or not text.strip():
        return []

    matches = find_countries(text, is_ignore_case=True)
    seen: set = set()
    out = []
    for country, match in matches:
        if _is_pronoun_us(match):
            continue
        code = country.alpha_2
        if code in seen:  # dedupe repeated mentions of the same country
            continue
        seen.add(code)
        out.append({
            "name": country.name,
            "alpha_2": code,
            "alpha_3": country.alpha_3,
            "official_name": getattr(country, "official_name", "") or "",
            "numeric": getattr(country, "numeric", "") or "",
            "matched_text": match.group(),
            "start": match.start(),
            "end": match.end(),
        })
    return out


# =============================================================================
# FastAPI app
# =============================================================================

extractor: Optional[KeywordExtractor] = None
vector_service: Optional[TaxonomyVectorService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global extractor, vector_service
    extractor = KeywordExtractor()
    vector_service = TaxonomyVectorService()
    # The batch processor + syncer used to live in the Streamlit admin process;
    # they now run inside this process so the /admin panel controls the live
    # pipeline directly (Run / Pause / Reset / Sync).
    engine.ensure_threads()
    yield


app = FastAPI(title="Industry Classifier API", version="1.0.0", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    content: str
    # Optional. When supplied, it's treated as ground truth for the site's own
    # brand/self-reference tokens (see brand_tokens_from_domain) instead of
    # guessing them from the content. Junk values like "string" are ignored.
    domain: Optional[str] = None
    # The analysis payload (keywords used, per-keyword hits with cosine/
    # distance, top scored rows, sector totals) is returned BY DEFAULT in
    # both /classify and /classify/bulk. Set false to get the lean
    # triple-only response (smaller payloads for high-volume callers).
    include_details: bool = True


class ClassificationHit(BaseModel):
    sub_industry: str
    industry: str
    sector: str
    cosine: float
    distance: float
    curated: bool
    point_type: str = "anchor"  # "anchor" | "keyword" — which taxonomy point matched


class ClassificationKeyword(BaseModel):
    phrase: str
    weight: float
    hits: List[ClassificationHit]


class ClassificationMatch(BaseModel):
    sub_industry: str
    industry: str
    sector: str
    score: float
    score_percent: float
    curated: bool
    point_type: str = "anchor"  # "anchor" | "keyword" — best-scoring point's type
    sic_code: str
    sic_description: str


class ClassificationDetails(BaseModel):
    keywords: List[Dict[str, Any]]  # [{phrase, weight}] as ranked by Stage 1
    top_matches: List[ClassificationMatch]
    sector_totals: Dict[str, float]
    keyword_hits: List[ClassificationKeyword]
    n_keywords: int
    n_scored_rows: int


class CountryInfo(BaseModel):
    name: str
    alpha_2: str
    alpha_3: str
    official_name: str = ""
    numeric: str = ""
    matched_text: str = ""
    start: int = -1
    end: int = -1


class ClassificationResponse(BaseModel):
    sector: str
    industry: str
    sub_industry: str
    # 0..1 -- how far the winner's margin is from the confident threshold.
    confidence: float = 0.0
    # True when the top-2 margin is tiny: the answer is a near coin flip and
    # should be treated as provisional (or resolved by sector majority).
    ambiguous: bool = True
    # How the winner was decided: "top1" or "sector_majority:<sector>".
    resolution: str = "top1"
    # Relative margin between #1 and #2 (0 = exact tie).
    winner_margin: float = 0.0
    # Country pipeline output from the same `content` field (ISO 3166-1
    # NER). Primary country = first one detected; None when no country was
    # found. All detected countries are in `countries`.
    country: Optional[CountryInfo] = None
    countries: List[CountryInfo] = []
    # Analysis/debug payload (keywords, hits, top matches, sector totals).
    # Present by default; null only when the request set include_details=false.
    details: Optional[ClassificationDetails] = None


class BulkClassifyItem(BaseModel):
    # Both optional at the schema level so a malformed item ({}) doesn't fail
    # the whole batch -- it's instead reported per-item as an error below.
    domain: Optional[str] = None
    content: Optional[str] = None
    # Analysis payload is on by default here too (same semantics as
    # ClassifyRequest.include_details); set false for lean per-item output.
    include_details: bool = True


class BulkClassificationResult(BaseModel):
    domain: Optional[str] = None
    sector: str
    industry: str
    sub_industry: str
    confidence: float = 0.0
    ambiguous: bool = True
    resolution: str = "top1"
    winner_margin: float = 0.0
    # Country pipeline output per item (see ClassificationResponse.country).
    country: Optional[CountryInfo] = None
    countries: List[CountryInfo] = []
    details: Optional[ClassificationDetails] = None
    error: Optional[str] = None


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


def _run_classification(content: str, domain: Optional[str],
                        include_details: bool) -> Dict[str, Any]:
    """Shared single path for /classify and /classify/bulk: extract keywords,
    match against the taxonomy, run the country pipeline on the same
    `content`, return the prediction dict (with country / countries fields)."""
    keyword_scores = extractor.extract(content, top_k=TOP_K_KEYWORDS, domain=domain)
    result = vector_service.classify(keyword_scores, top_k=TOP_K_VECTOR_MATCHES,
                                     include_details=include_details)
    countries = detect_countries(content)
    result["country"] = countries[0] if countries else None
    result["countries"] = countries
    return result


@app.post("/classify", response_model=ClassificationResponse)
def classify(payload: ClassifyRequest) -> ClassificationResponse:
    """Pass the paragraph of text to classify in the "content" field.
    Optionally pass "domain" for authoritative brand-token exclusion, and
    "include_details": true for the debug/analysis payload. The same
    `content` also feeds the country pipeline (ISO 3166-1 NER) -- every
    detected country is returned in country / countries."""
    content = (payload.content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="'content' must be non-empty text.")

    return ClassificationResponse(**_run_classification(content, payload.domain, payload.include_details))


def _classify_one(item: BulkClassifyItem) -> BulkClassificationResult:
    content = (item.content or "").strip()
    if not content:
        return BulkClassificationResult(
            domain=item.domain, sector="Unknown", industry="Unknown",
            sub_industry="Unknown",
            error="'content' must be non-empty text.",
        )
    prediction = _run_classification(content, item.domain, item.include_details)
    return BulkClassificationResult(domain=item.domain, **prediction)


@app.post("/classify/bulk", response_model=List[BulkClassificationResult])
def classify_bulk(payload: List[BulkClassifyItem]) -> List[BulkClassificationResult]:
    """
    Same as /classify, for a batch: pass a JSON array of {"domain": "...",
    "content": "..."} objects. "domain" is optional per item but recommended
    (see ClassifyRequest.domain) -- it's echoed back in each result so
    callers can correlate responses to inputs or by domain. The
    country pipeline runs on each item's own `content`. A single
    malformed/empty item is reported with an "error" field rather than
    failing the whole batch.
    """
    return [_classify_one(item) for item in payload]


# =============================================================================
# Admin panel (single-page HTML on the API's own port)
# =============================================================================

# The admin UI is one self-contained page (web/admin.html) served by this
# process -- no separate Streamlit app. Frontend and backend share one URL:
#     http://host:20128/admin       -> the admin panel (HTML)
#     http://host:20128/api/admin/* -> its JSON API
# The batch processor and syncer threads run inside this process (started in
# lifespan), so Run / Pause / Reset / Sync control the live pipeline directly.
ADMIN_HTML_PATH = os.path.join(BASE_DIR, "web", "admin.html")
_COUNT_CACHE_TTL = 900  # COUNT(*) on 24M rows is slow -- cache it for 15 min


def _cached_pg_counts() -> Tuple[Optional[int], Optional[int]]:
    """(total, processable) staging counts with a TTL cache in the settings."""
    cfg = store.get_settings()
    if cfg["count_cache"]:
        try:
            cache = json.loads(cfg["count_cache"])
            if time.time() - cache.get("ts", 0) < _COUNT_CACHE_TTL:
                return cache.get("total"), cache.get("processable")
        except Exception:
            pass
    try:
        total = pg.total_companies()
        processable = pg.processable_companies()
    except Exception:
        return None, None
    store.set_setting(
        "count_cache",
        json.dumps({"total": total, "processable": processable, "ts": time.time()}),
    )
    return total, processable


@app.get("/admin", include_in_schema=False)
@app.get("/admin/", include_in_schema=False)
async def admin_page() -> HTMLResponse:
    with open(ADMIN_HTML_PATH, encoding="utf-8") as fh:
        return HTMLResponse(fh.read())


class AdminConfig(BaseModel):
    api_url: str
    batch_size: int = 10
    sync_interval_min: int = 5


@app.get("/api/admin/overview")
def admin_overview() -> dict:
    """Everything the dashboard needs in one call (the page polls it every 5s)."""
    total, processable = _cached_pg_counts()
    return {
        "settings": store.get_settings(),
        "stats": store.stats(),
        "counts": {"total": total, "processable": processable},
        "rate": store.rate_stats(window_min=10),
        "batches": store.recent_runs(limit=8),
        "companies": store.recent_companies(limit=10),
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.post("/api/admin/config")
def admin_save_config(payload: AdminConfig) -> dict:
    store.set_settings(
        api_url=payload.api_url.strip(),
        batch_size=max(1, min(500, int(payload.batch_size))),
        sync_interval_min=max(1, min(1440, int(payload.sync_interval_min))),
    )
    return {"ok": True}


@app.post("/api/admin/run")
def admin_run() -> dict:
    engine.start()
    return {"ok": True}


@app.post("/api/admin/pause")
def admin_pause() -> dict:
    engine.pause()
    return {"ok": True}


@app.post("/api/admin/reset")
def admin_reset() -> dict:
    engine.reset(start_id=0)
    return {"ok": True}


@app.post("/api/admin/clear")
def admin_clear() -> dict:
    store.clear_companies()
    return {"ok": True}


@app.post("/api/admin/sync")
def admin_sync() -> dict:
    return engine.sync_now()

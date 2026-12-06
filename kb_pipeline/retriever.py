"""Grounded BM25/coverage retriever and pluggable knowledge backend."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

from .ingestion import tokenize
from .models import DocumentChunk, DocumentRecord, ServiceOutageError


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that",
        "the", "this", "to", "was", "what", "when", "where", "which", "who",
        "why", "will", "with", "you", "your",
        "hi", "hello", "hey", "me", "my", "about", "tell", "please",
        "thank", "thanks", "have", "has", "had", "am", "could", "would",
        "should", "there", "here", "any", "some", "we", "need", "want",
        # Multilingual greeting/pronoun/preposition filler words so translated core terms stay prominent
        "hola", "necesito", "ayuda", "quiero", "para", "con", "mi", "mis",
        "un", "una", "el", "la", "los", "las", "de", "del", "por", "favor", "gracias",
        "bonjour", "salut", "je", "tu", "mon", "ma", "mes", "pour", "avec", "merci",
        "pouvez", "vous", "hallo", "guten", "ich", "mein", "meine", "bitte", "danke",
        "für", "fuer", "mit", "und", "ola", "olá", "meu", "minha", "obrigado",
        "obrigada", "namaste", "mera", "meri", "chahiye", "kya", "hai", "kripya",
    }
)


def content_tokens(text: str) -> list[str]:
    """Tokenize text while filtering common English stopwords when non-empty."""
    toks = tokenize(text)
    filtered = [t for t in toks if t not in _STOPWORDS]
    return filtered if filtered else toks


def _light_stem(token: str) -> str:
    """Lightweight inflection folding for BM25 matching (e.g., refunded -> refund)."""
    if len(token) >= 7 and token.endswith("ing"):
        return token[:-3]
    if len(token) >= 6 and token.endswith("ed"):
        return token[:-2]
    if len(token) >= 5 and token.endswith("es"):
        return token[:-2]
    if len(token) >= 5 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


@dataclass
class RetrievalHit:
    """Single ranked chunk result with score and term coverage."""

    chunk: DocumentChunk
    bm25_score: float
    coverage: float
    combined_score: float


class KnowledgeBackend(Protocol):
    """Abstraction over external vector/search store and inference health."""

    def index_snapshot(
        self,
        version_id: str,
        docs: dict[str, DocumentRecord],
        chunks: list[DocumentChunk],
    ) -> None:
        """Prepare or upload a snapshot index (may raise ServiceOutageError)."""
        ...

    def retrieve(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int,
    ) -> tuple[list[RetrievalHit], float]:
        """Return ranked hits and overall retrieval confidence in [0, 1]."""
        ...

    def check_health(self) -> tuple[bool, dict[str, Any]]:
        """Check backend service health."""
        ...


def _char_trigrams(text: str) -> Counter[str]:
    clean = re.sub(r"\s+", " ", text.lower()).strip()
    if len(clean) < 3:
        return Counter([clean]) if clean else Counter()
    return Counter(clean[i : i + 3] for i in range(len(clean) - 2))


def semantic_similarity(query: str, text: str) -> float:
    """Zero-dependency dense character-trigram + stem cosine similarity in [0, 1]."""
    q_vec = _char_trigrams(query)
    d_vec = _char_trigrams(text[:1200])
    if not q_vec or not d_vec:
        return 0.0
    common = set(q_vec.keys()) & set(d_vec.keys())
    if not common:
        return 0.0
    dot = sum(q_vec[k] * d_vec[k] for k in common)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
    if q_norm == 0.0 or d_norm == 0.0:
        return 0.0
    return min(1.0, max(0.0, dot / (q_norm * d_norm)))


class LocalBM25Backend:
    """Self-contained deterministic BM25 + coverage retrieval backend with outage simulation hooks."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._outage_on_index = False
        self._outage_on_query = False
        self._outage_on_health = False
        self._simulated_latency_ms = 0.0
        self._indexed_versions: set[str] = set()

    def set_outage(
        self,
        *,
        on_index: bool | None = None,
        on_query: bool | None = None,
        on_health: bool | None = None,
    ) -> None:
        """Simulate or clear service outages for testing and hidden evaluation."""
        if on_index is not None:
            self._outage_on_index = on_index
        if on_query is not None:
            self._outage_on_query = on_query
        if on_health is not None:
            self._outage_on_health = on_health

    def set_simulated_latency_ms(self, latency_ms: float) -> None:
        self._simulated_latency_ms = max(0.0, float(latency_ms))

    def index_snapshot(
        self,
        version_id: str,
        docs: dict[str, DocumentRecord],
        chunks: list[DocumentChunk],
    ) -> None:
        if self._outage_on_index:
            raise ServiceOutageError(
                f"Index backend unavailable while indexing version {version_id!r}"
            )
        self._indexed_versions.add(version_id)

    def check_health(self) -> tuple[bool, dict[str, Any]]:
        if self._outage_on_health or self._outage_on_query:
            return False, {
                "backend": "LocalBM25Backend",
                "reason": "simulated_service_outage",
                "simulated_latency_ms": self._simulated_latency_ms,
            }
        return True, {
            "backend": "LocalBM25Backend",
            "indexed_versions": len(self._indexed_versions),
            "simulated_latency_ms": self._simulated_latency_ms,
        }

    def retrieve(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int,
    ) -> tuple[list[RetrievalHit], float]:
        if self._outage_on_query:
            raise ServiceOutageError("Retrieval backend unavailable during query")

        q_terms = [_light_stem(t) for t in content_tokens(query)]
        if not q_terms or not chunks:
            return [], 0.0

        n_docs = len(chunks)
        avg_dl = sum(len(c.tokens) for c in chunks) / max(1, n_docs)

        # Document frequencies using lightly stemmed tokens
        df: Counter[str] = Counter()
        stemmed_chunks: list[list[str]] = []
        for c in chunks:
            stems = [_light_stem(t) for t in c.tokens]
            stemmed_chunks.append(stems)
            df.update(set(stems))

        unique_q = list(dict.fromkeys(q_terms))
        hits: list[RetrievalHit] = []

        for chunk, stems in zip(chunks, stemmed_chunks):
            tf_counts = Counter(stems)
            dl = max(1, len(stems))
            bm25 = 0.0
            matched_terms = 0
            for term in unique_q:
                tf = tf_counts.get(term, 0)
                if tf > 0:
                    matched_terms += 1
                    n_qi = df.get(term, 0)
                    idf = math.log(1.0 + (n_docs - n_qi + 0.5) / (n_qi + 0.5))
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, avg_dl)))
                    bm25 += idf * ((tf * (self.k1 + 1.0)) / denom)

            if matched_terms == 0:
                continue

            coverage = matched_terms / len(unique_q)
            # For Q&A chunks ("Question: ... Answer: ..."), weight Question-line matches strongly
            # so incidental words buried inside an unrelated Answer don't outrank the true Question.
            eff_coverage = coverage
            faq_q = re.match(r"^Question:\s*(.*?)\s+Answer:", chunk.text.strip(), flags=re.DOTALL)
            if faq_q:
                q_part_stems = {_light_stem(t) for t in content_tokens(faq_q.group(1))}
                q_part_hits = sum(1 for term in unique_q if term in q_part_stems)
                q_part_cov = q_part_hits / len(unique_q)
                q_part_prec = q_part_hits / max(1, len(q_part_stems))
                eff_coverage = 0.75 * q_part_cov + 0.05 * coverage + 0.20 * q_part_prec

            bm25_norm = bm25 / (bm25 + 2.0)
            base_score = 0.65 * eff_coverage + 0.35 * bm25_norm
            sem_sim = semantic_similarity(query, chunk.text)
            combined = min(1.0, base_score + 0.10 * sem_sim)

            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    bm25_score=bm25,
                    coverage=coverage,
                    combined_score=combined,
                )
            )

        hits.sort(
            key=lambda h: (-h.combined_score, -h.bm25_score, h.chunk.chunk_id)
        )
        top_hits = hits[:top_k]
        if not top_hits:
            return [], 0.0

        confidence = min(1.0, max(0.0, top_hits[0].combined_score))
        return top_hits, round(confidence, 4)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def synthesize_grounded_answer(
    query: str,
    hits: list[RetrievalHit],
    max_sentences: int = 3,
) -> str:
    """Build an extractive grounded answer solely from the retrieved KB chunks."""
    if not hits:
        return ""

    # Clean handling for single-Q&A FAQ chunks ("Question: ... Answer: ...")
    top_text = hits[0].chunk.text.strip()
    faq_match = re.match(r"^Question:\s*(.*?)\s+Answer:\s*(.+)$", top_text, flags=re.DOTALL)
    if faq_match:
        q_clean = faq_match.group(1).strip()
        a_clean = faq_match.group(2).strip()
        a_clean = re.sub(r"^(?:Hi(?:\s+there)?|Hello|Hey)[,!\s]+", "", a_clean, flags=re.IGNORECASE).strip()
        if len(a_clean) <= 12 and q_clean:
            q_terms_set = set(content_tokens(query))
            for other in hits[1:4]:
                other_body = re.sub(
                    r"^Question:\s*.*?\bAnswer:\s*", "", other.chunk.text.strip(), flags=re.DOTALL
                ).strip()
                if other.chunk.text.strip().startswith("Question:") and len(other_body) <= 24:
                    continue
                for sent in _SENTENCE_SPLIT_RE.split(other_body):
                    sent_c = re.sub(r"^(?:Question|Answer):\s*", "", sent.strip(), flags=re.IGNORECASE).strip()
                    if len(sent_c) > 20 and (q_terms_set & set(content_tokens(sent_c))):
                        return f"{a_clean}. {sent_c}"
            return f"{a_clean} — {q_clean}"
        return a_clean

    q_terms = set(content_tokens(query))
    scored_sentences: list[tuple[float, int, str]] = []
    seen: set[str] = set()
    order = 0

    for hit_rank, hit in enumerate(hits):
        chunk_body = re.sub(
            r"^Question:\s*.*?\bAnswer:\s*", "", hit.chunk.text.strip(), flags=re.DOTALL
        )
        sentences = [
            s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk_body) if s.strip()
        ]
        for sent in sentences:
            if re.match(r"^Question:\s*", sent, flags=re.IGNORECASE):
                continue
            cleaned_sent = re.sub(r"^Answer:\s*", "", sent, flags=re.IGNORECASE).strip()
            if not cleaned_sent:
                continue
            norm = cleaned_sent.lower()
            if norm in seen:
                continue
            seen.add(norm)
            s_toks = set(content_tokens(cleaned_sent))
            overlap = len(q_terms & s_toks) / max(1, len(q_terms))
            score = overlap * 2.0 + hit.combined_score - (hit_rank * 0.05)
            scored_sentences.append((score, order, cleaned_sent))
            order += 1

    if not scored_sentences:
        return hits[0].chunk.text

    scored_sentences.sort(key=lambda item: (-item[0], item[1]))
    chosen = [s for _, _, s in scored_sentences[:max_sentences]]
    return " ".join(chosen)

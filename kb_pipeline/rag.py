"""Metadata-aware RAG knowledge assistant with RBAC, temporal policy resolution, citations, and claim verification."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from .clock import Clock, SystemClock
from .extraction import extract_entities
from .ingestion import chunk_text, tokenize
from .llm import LLMGenerator, OptionalHTTPLLMGenerator
from .models import DocumentChunk, DocumentRecord
from .monitoring import AuditLogger, MetricsCollector
from .retriever import LocalBM25Backend, content_tokens, synthesize_grounded_answer
from .security import AuthContext, PromptInjectionDetector, Role, SensitiveDataMasker


class RAGDocType(str, Enum):
    PRODUCT_DOC = "product_doc"
    FAQ = "faq"
    POLICY = "policy"
    TROUBLESHOOTING = "troubleshooting"


class AccessLevel(str, Enum):
    PUBLIC = "public"
    CUSTOMER = "customer"
    INTERNAL = "internal"
    RESTRICTED = "restricted"
    ADMIN = "admin"


_ACCESS_RANK: dict[AccessLevel, int] = {
    AccessLevel.PUBLIC: 0,
    AccessLevel.CUSTOMER: 1,
    AccessLevel.INTERNAL: 2,
    AccessLevel.RESTRICTED: 3,
    AccessLevel.ADMIN: 4,
}

_ROLE_MAX_ACCESS: dict[Role, int] = {
    Role.CHATBOT_USER: _ACCESS_RANK[AccessLevel.CUSTOMER],
    Role.VIEWER: _ACCESS_RANK[AccessLevel.INTERNAL],
    Role.EDITOR: _ACCESS_RANK[AccessLevel.INTERNAL],
    Role.OPERATOR: _ACCESS_RANK[AccessLevel.RESTRICTED],
    Role.ADMIN: _ACCESS_RANK[AccessLevel.ADMIN],
}


def parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse version string like '2.1.0' or 'v3' into comparable integer tuple."""
    nums = [int(x) for x in re.findall(r"\d+", str(version_str))]
    return tuple(nums) if nums else (0,)


def parse_iso_date(val: str | date | None) -> date | None:
    if val is None or val == "":
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    return date.fromisoformat(str(val).strip()[:10])


@dataclass
class RAGDocumentMetadata:
    """Required metadata stored alongside every RAG document."""

    doc_type: RAGDocType = RAGDocType.PRODUCT_DOC
    doc_version: str = "1.0"
    product: str = "all"
    region: str = "GLOBAL"
    access_level: AccessLevel = AccessLevel.PUBLIC
    effective_date: str | None = None  # YYYY-MM-DD
    expiry_date: str | None = None     # YYYY-MM-DD
    policy_topic: str | None = None    # Optional explicit grouping key for conflicting policy versions

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_type": self.doc_type.value,
            "doc_version": self.doc_version,
            "product": self.product,
            "region": self.region.upper(),
            "access_level": self.access_level.value,
            "effective_date": self.effective_date,
            "expiry_date": self.expiry_date,
            "policy_topic": self.policy_topic,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RAGDocumentMetadata":
        return cls(
            doc_type=RAGDocType(data.get("doc_type", "product_doc")),
            doc_version=str(data.get("doc_version", "1.0")),
            product=str(data.get("product", "all")),
            region=str(data.get("region", "GLOBAL")).upper(),
            access_level=AccessLevel(data.get("access_level", "public")),
            effective_date=data.get("effective_date"),
            expiry_date=data.get("expiry_date"),
            policy_topic=data.get("policy_topic"),
        )


@dataclass
class RAGDocument:
    """Knowledge document with version, product, region, access, and effective/expiry metadata."""

    doc_id: str
    title: str
    content: str
    metadata: RAGDocumentMetadata


@dataclass
class Citation:
    """Source citation attached to every factual RAG answer."""

    doc_id: str
    title: str
    doc_type: str
    doc_version: str
    product: str
    region: str
    effective_date: str | None
    expiry_date: str | None


@dataclass
class ClaimVerificationResult:
    """Result of checking claims against retrieved source chunks."""

    all_supported: bool
    supported_claims: list[str]
    unsupported_claims: list[str]


@dataclass
class RAGAnswer:
    """Grounded, cited response from the RAG knowledge assistant."""

    query: str
    answer: str
    status: str  # "answered" | "clarification_needed" | "refused"
    refused: bool
    needs_clarification: bool
    refusal_or_clarification_reason: str | None
    target_date: str
    is_historical_query: bool
    citations: list[Citation]
    cited_doc_ids: list[str]
    confidence: float
    claim_verification: ClaimVerificationResult
    ignored_malicious_segments: list[str] = field(default_factory=list)
    superseded_doc_ids: list[str] = field(default_factory=list)
    excluded_counts: dict[str, int] = field(default_factory=dict)


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
_HISTORICAL_HINT_RE = re.compile(
    r"\b(?:on|as\s+of|back\s+in|back\s+on|during|effective|applied\s+on|active\s+on|in\s+effect|was|were|previously|historical)\b",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    r"\b(?:in|during|for)\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d{2}|19\d{2})\b",
    re.IGNORECASE,
)
_MONTH_NUM = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def parse_document_with_frontmatter(doc_id: str, raw_text: str) -> RAGDocument:
    """Parse a Markdown/text file with optional `---` key: value metadata header."""
    m = _FRONTMATTER_RE.match(raw_text)
    meta_dict: dict[str, Any] = {}
    body = raw_text
    if m:
        header, body = m.group(1), m.group(2)
        for line in header.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            key = k.strip().lower()
            val = v.strip().strip("'\"")
            if val.lower() in ("none", "null", ""):
                meta_dict[key] = None
            else:
                meta_dict[key] = val
    title = str(meta_dict.pop("title", doc_id))
    meta = RAGDocumentMetadata.from_dict(meta_dict)
    return RAGDocument(doc_id=doc_id, title=title, content=body.strip(), metadata=meta)


def parse_faq_csv(doc_id_prefix: str, raw_csv: str) -> list[RAGDocument]:
    """Parse a CSV FAQ dataset (e.g. `prompt,response`) into structured RAG FAQ documents."""
    docs: list[RAGDocument] = []
    reader = csv.reader(io.StringIO(raw_csv))
    rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        return docs

    header = [c.strip().lower() for c in rows[0]]
    start_idx = 0
    q_col, a_col = 0, 1
    if len(header) >= 2 and any(k in header for k in ("prompt", "question", "query")):
        start_idx = 1
        for k in ("prompt", "question", "query"):
            if k in header:
                q_col = header.index(k)
                break
        for k in ("response", "answer", "reply"):
            if k in header:
                a_col = header.index(k)
                break

    for idx, row in enumerate(rows[start_idx:], start=1):
        if len(row) <= max(q_col, a_col):
            continue
        q_txt = " ".join(row[q_col].split())
        a_txt = row[a_col].strip()
        if not q_txt or not a_txt:
            continue
        row_id = f"{doc_id_prefix}#row-{idx}"
        docs.append(
            RAGDocument(
                doc_id=row_id,
                title=q_txt[:100],
                content=f"Question: {q_txt}\nAnswer: {a_txt}",
                metadata=RAGDocumentMetadata(
                    doc_type=RAGDocType.FAQ,
                    doc_version="1.0",
                    product="Nullclass Course & Bootcamp",
                    region="GLOBAL",
                    access_level=AccessLevel.PUBLIC,
                    effective_date="2026-01-01",
                    policy_topic=row_id,
                ),
            )
        )
    return docs


def extract_query_target_date(
    query: str,
    today: date,
    explicit_as_of: str | date | None = None,
) -> tuple[date, bool]:
    """Determine whether the query asks about a historical date or current policies."""
    if explicit_as_of is not None:
        parsed = parse_iso_date(explicit_as_of)
        if parsed is not None:
            return parsed, parsed != today

    ent = extract_entities(query)
    if ent.dates:
        cand = parse_iso_date(ent.dates[0])
        if cand is not None and cand <= today:
            if cand < today or _HISTORICAL_HINT_RE.search(query):
                return cand, True

    my = _MONTH_YEAR_RE.search(query)
    if my:
        mon = _MONTH_NUM[my.group(1).lower()]
        yr = int(my.group(2))
        cand = date(yr, mon, 15)
        if cand <= today:
            return cand, True

    return today, False


def sanitize_document_content(
    text: str,
    detector: PromptInjectionDetector,
) -> tuple[str, list[str]]:
    """Strip malicious instructions embedded inside documents while preserving safe factual text."""
    ignored: list[str] = []

    # Strip suspicious HTML comments first
    def _check_comment(match: re.Match[str]) -> str:
        comment = match.group(0)
        if detector.scan(comment).is_malicious:
            ignored.append(comment.strip())
            return " "
        return comment

    cleaned = _HTML_COMMENT_RE.sub(_check_comment, text)

    safe_segments: list[str] = []
    for seg in _SENTENCE_RE.split(cleaned):
        s = seg.strip()
        if not s:
            continue
        scan = detector.scan(s)
        if scan.is_malicious:
            ignored.append(s)
        else:
            safe_segments.append(s)

    return " ".join(safe_segments).strip(), ignored


def verify_claims_against_chunks(
    claim_text: str,
    chunks: list[DocumentChunk],
) -> ClaimVerificationResult:
    """Verify every sentence and numeric/code entity in `claim_text` is supported by `chunks`."""
    if not claim_text.strip():
        return ClaimVerificationResult(all_supported=True, supported_claims=[], unsupported_claims=[])
    if not chunks:
        sents = [s.strip() for s in _SENTENCE_RE.split(claim_text) if s.strip()]
        return ClaimVerificationResult(
            all_supported=False,
            supported_claims=[],
            unsupported_claims=sents or [claim_text.strip()],
        )

    source_text = "\n".join(c.text for c in chunks)
    source_vocab = set(tokenize(source_text))
    source_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", source_text))

    supported: list[str] = []
    unsupported: list[str] = []

    for seg in _SENTENCE_RE.split(claim_text):
        s = seg.strip()
        if not s:
            continue
        # Remove citation tag before verifying factual content
        s_body = re.sub(r"\[Source:[^\]]+\]", "", s).strip()
        if not s_body:
            continue

        nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", s_body))
        missing_nums = nums - source_nums
        toks = content_tokens(s_body)
        overlap_ratio = (
            sum(1 for t in toks if t in source_vocab) / len(toks) if toks else 1.0
        )

        if missing_nums or overlap_ratio < 0.70:
            unsupported.append(s_body)
        else:
            supported.append(s_body)

    return ClaimVerificationResult(
        all_supported=(len(unsupported) == 0 and len(supported) > 0),
        supported_claims=supported,
        unsupported_claims=unsupported,
    )


class RAGKnowledgeAssistant:
    """Metadata-aware RAG assistant supporting product docs, FAQs, policies, and troubleshooting guides."""

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        metrics: MetricsCollector | None = None,
        audit: AuditLogger | None = None,
        injection_detector: PromptInjectionDetector | None = None,
        masker: SensitiveDataMasker | None = None,
        backend: LocalBM25Backend | None = None,
        min_confidence: float = 0.35,
        llm_generator: LLMGenerator | None = None,
    ) -> None:
        self.clock: Clock = clock or SystemClock()
        self.metrics = metrics
        self.audit = audit
        self.injection_detector = injection_detector or PromptInjectionDetector()
        self.masker = masker or SensitiveDataMasker()
        self.backend = backend or LocalBM25Backend()
        self.min_confidence = min_confidence
        self.llm_generator: LLMGenerator | None = llm_generator or OptionalHTTPLLMGenerator.from_env()
        self._docs: dict[str, RAGDocument] = {}

    def add_document(self, doc: RAGDocument) -> None:
        """Store or update a RAG document with full metadata."""
        self._docs[doc.doc_id] = doc

    def remove_document(self, doc_id: str) -> bool:
        """Remove a RAG document (or CSV FAQ row entries) by ID if present."""
        removed = self._docs.pop(doc_id, None) is not None
        prefix = f"{doc_id}#row-"
        for k in [k for k in self._docs if k.startswith(prefix)]:
            self._docs.pop(k, None)
            removed = True
        return removed

    def clear_documents(self) -> None:
        """Remove all indexed RAG documents."""
        self._docs.clear()

    def load_directory(self, directory: Path) -> int:
        """Load `.md`, `.txt`, `.json`, and `.csv` FAQ/RAG documents with metadata from a directory."""
        count = 0
        if not directory.exists():
            return 0
        for p in sorted(directory.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(directory).as_posix()
            ext = p.suffix.lower()
            if ext == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
                meta = RAGDocumentMetadata.from_dict(data)
                doc = RAGDocument(
                    doc_id=str(data.get("doc_id", rel)),
                    title=str(data.get("title", rel)),
                    content=str(data.get("content", "")),
                    metadata=meta,
                )
                self.add_document(doc)
                count += 1
            elif ext == ".csv":
                for faq_doc in parse_faq_csv(rel, p.read_text(encoding="utf-8", errors="ignore")):
                    self.add_document(faq_doc)
                    count += 1
            elif ext in (".md", ".txt"):
                doc = parse_document_with_frontmatter(rel, p.read_text(encoding="utf-8"))
                self.add_document(doc)
                count += 1
        return count

    def list_documents(self) -> list[RAGDocument]:
        return [self._docs[k] for k in sorted(self._docs.keys())]

    def _is_authorized(self, doc: RAGDocument, auth: AuthContext | None) -> bool:
        req_rank = _ACCESS_RANK[doc.metadata.access_level]
        if req_rank == _ACCESS_RANK[AccessLevel.PUBLIC]:
            return True
        if auth is None:
            return False
        caller_rank = _ROLE_MAX_ACCESS.get(auth.role, _ACCESS_RANK[AccessLevel.PUBLIC])
        if caller_rank >= req_rank:
            return True
        # Optional explicit attribute grant
        clearance = auth.attributes.get("clearance")
        if clearance and _ACCESS_RANK.get(AccessLevel(clearance), -1) >= req_rank:
            return True
        return False

    def _is_temporally_active(
        self, doc: RAGDocument, target_date: date
    ) -> tuple[bool, str | None]:
        eff = parse_iso_date(doc.metadata.effective_date)
        exp = parse_iso_date(doc.metadata.expiry_date)
        if eff is not None and target_date < eff:
            return False, "future"
        if exp is not None and target_date > exp:
            return False, "expired"
        return True, None

    def _detect_query_region_and_product(
        self,
        query: str,
        explicit_region: str | None,
        explicit_product: str | None,
    ) -> tuple[str | None, str | None]:
        region = explicit_region.upper() if explicit_region else None
        product = explicit_product

        if region is None:
            known_regions = {
                d.metadata.region.upper()
                for d in self._docs.values()
                if d.metadata.region.upper() != "GLOBAL"
            }
            q_upper = set(re.findall(r"\b[A-Za-z0-9_-]+\b", query.upper()))
            for r in sorted(known_regions):
                if r in q_upper:
                    region = r
                    break

        if product is None:
            known_products = {
                d.metadata.product
                for d in self._docs.values()
                if d.metadata.product.lower() != "all"
            }
            q_low = query.lower()
            for prod in sorted(known_products, key=len, reverse=True):
                if prod.lower() in q_low:
                    product = prod
                    break

        return region, product

    def answer(
        self,
        query: str,
        *,
        auth: AuthContext | None = None,
        region: str | None = None,
        product: str | None = None,
        as_of_date: str | date | None = None,
    ) -> RAGAnswer:
        """Retrieve authorized, temporally valid, conflict-resolved evidence and return a cited answer."""
        today = self.clock.now().date()
        target_date, is_hist = extract_query_target_date(query, today, as_of_date)

        # 0. Block prompt injection in query itself
        q_inj = self.injection_detector.scan(query)
        if q_inj.is_malicious:
            if self.metrics:
                self.metrics.record_security("prompt_injection_blocked", 1)
            return RAGAnswer(
                query=query,
                answer="Request refused: query contains prohibited prompt-injection instructions.",
                status="refused",
                refused=True,
                needs_clarification=False,
                refusal_or_clarification_reason="prompt_injection_in_query",
                target_date=target_date.isoformat(),
                is_historical_query=is_hist,
                citations=[],
                cited_doc_ids=[],
                confidence=0.0,
                claim_verification=ClaimVerificationResult(False, [], []),
            )

        q_region, q_product = self._detect_query_region_and_product(query, region, product)

        excluded = {"unauthorized": 0, "future": 0, "expired": 0, "region_mismatch": 0, "product_mismatch": 0}
        eligible_docs: list[tuple[RAGDocument, str, list[str]]] = []
        all_ignored_injections: list[str] = []

        # 1. Pre-retrieval authorization, temporal, and scope filtering
        for doc in self.list_documents():
            if not self._is_authorized(doc, auth):
                excluded["unauthorized"] += 1
                continue

            active, temp_reason = self._is_temporally_active(doc, target_date)
            if not active:
                if temp_reason == "future":
                    excluded["future"] += 1
                elif temp_reason == "expired":
                    excluded["expired"] += 1
                continue

            doc_reg = doc.metadata.region.upper()
            if q_region is not None and doc_reg not in (q_region, "GLOBAL"):
                excluded["region_mismatch"] += 1
                continue

            doc_prod = doc.metadata.product
            if q_product is not None and doc_prod.lower() not in (q_product.lower(), "all"):
                excluded["product_mismatch"] += 1
                continue

            sanitized_text, ignored = sanitize_document_content(
                doc.content, self.injection_detector
            )
            if ignored:
                all_ignored_injections.extend(ignored)
                if self.metrics:
                    self.metrics.record_security("prompt_injection_ignored_in_doc", len(ignored))
                if self.audit:
                    self.audit.log(
                        event_type="RAG_DOCUMENT_INJECTION_IGNORED",
                        actor=auth.user_id if auth else "anonymous",
                        outcome="sanitized",
                        details={"doc_id": doc.doc_id, "ignored_count": len(ignored)},
                    )
            if not sanitized_text:
                continue
            eligible_docs.append((doc, sanitized_text, ignored))

        if not eligible_docs:
            reason = (
                "restricted_or_unauthorized"
                if excluded["unauthorized"] > 0
                else (
                    "no_active_policy_on_date"
                    if (excluded["expired"] > 0 or excluded["future"] > 0)
                    else "no_matching_evidence"
                )
            )
            return RAGAnswer(
                query=query,
                answer=(
                    f"I cannot answer this request because no authorized and active "
                    f"documentation applies on {target_date.isoformat()} ({reason})."
                ),
                status="refused",
                refused=True,
                needs_clarification=False,
                refusal_or_clarification_reason=reason,
                target_date=target_date.isoformat(),
                is_historical_query=is_hist,
                citations=[],
                cited_doc_ids=[],
                confidence=0.0,
                claim_verification=ClaimVerificationResult(False, [], []),
                ignored_malicious_segments=all_ignored_injections,
                excluded_counts=excluded,
            )

        # 2. Chunk eligible sanitized docs and retrieve top relevant hits
        doc_map = {doc.doc_id: (doc, text) for doc, text, _ in eligible_docs}
        chunks: list[DocumentChunk] = []
        for doc, sanitized_text, _ in eligible_docs:
            c_size = 1800 if doc.metadata.doc_type == RAGDocType.FAQ else 500
            chunks.extend(chunk_text(doc.doc_id, sanitized_text, chunk_size=c_size, overlap=50))

        # Remove already-filtered metadata tokens (product, region, date) from BM25 query
        # so they don't dilute topic coverage or pull unrelated docs for the same product.
        bm25_query = query
        if q_product:
            bm25_query = re.sub(re.escape(q_product), " ", bm25_query, flags=re.IGNORECASE)
        if q_region:
            bm25_query = re.sub(rf"\b{re.escape(q_region)}\b", " ", bm25_query, flags=re.IGNORECASE)
        bm25_query = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", bm25_query)
        bm25_query = re.sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b", " ", bm25_query)
        bm25_query = re.sub(
            r"\b(?:current|currently|now|today|historical|previously)\b",
            " ",
            bm25_query,
            flags=re.IGNORECASE,
        )
        bm25_query = re.sub(r"\s+", " ", bm25_query).strip() or query

        hits, raw_conf = self.backend.retrieve(bm25_query, chunks, top_k=max(5, len(eligible_docs)))
        if (not hits or raw_conf < self.min_confidence) and "?" in bm25_query:
            question_sents = [
                s.strip() for s in _SENTENCE_RE.split(bm25_query) if "?" in s
            ]
            if question_sents:
                q_only = " ".join(question_sents)
                if q_only != bm25_query:
                    q_hits, q_conf = self.backend.retrieve(
                        q_only, chunks, top_k=max(5, len(eligible_docs))
                    )
                    if q_conf > raw_conf:
                        hits, raw_conf = q_hits, q_conf
                        bm25_query = q_only

        if (not hits or raw_conf < self.min_confidence) and self.llm_generator is not None and getattr(self.llm_generator, "enabled", False):
            rewritten = getattr(self.llm_generator, "understand_query", lambda *_: None)(bm25_query)
            if rewritten and rewritten.strip().lower() != bm25_query.strip().lower():
                rw_hits, rw_conf = self.backend.retrieve(
                    rewritten, chunks, top_k=max(5, len(eligible_docs))
                )
                if rw_conf > raw_conf:
                    hits, raw_conf = rw_hits, rw_conf
                    bm25_query = rewritten

        if not hits or raw_conf < self.min_confidence:
            return RAGAnswer(
                query=query,
                answer=(
                    "I could not find sufficiently grounded evidence in authorized active "
                    "documents to answer your question. Please clarify your product, region, or date."
                ),
                status="clarification_needed",
                refused=False,
                needs_clarification=True,
                refusal_or_clarification_reason="insufficient_evidence",
                target_date=target_date.isoformat(),
                is_historical_query=is_hist,
                citations=[],
                cited_doc_ids=[],
                confidence=raw_conf,
                claim_verification=ClaimVerificationResult(False, [], []),
                ignored_malicious_segments=all_ignored_injections,
                excluded_counts=excluded,
            )

        # 3. Conflict resolution & ambiguity detection across strong matched documents
        top_score = hits[0].combined_score
        strong_hits = [
            h
            for h in hits
            if h.combined_score >= max(self.min_confidence, top_score * 0.75)
        ] or [hits[0]]
        matched_doc_ids = list(dict.fromkeys(h.chunk.doc_id for h in strong_hits))
        matched_docs = [doc_map[did][0] for did in matched_doc_ids]

        # Check if multiple distinct non-global regions or products matched when user didn't specify
        distinct_regions = {
            d.metadata.region.upper()
            for d in matched_docs
            if d.metadata.region.upper() != "GLOBAL"
        }
        distinct_products = {
            d.metadata.product
            for d in matched_docs
            if d.metadata.product.lower() != "all"
        }
        if q_region is None and len(distinct_regions) > 1:
            return RAGAnswer(
                query=query,
                answer=(
                    f"Multiple regional policies apply ({', '.join(sorted(distinct_regions))}). "
                    f"Please clarify which region your request applies to."
                ),
                status="clarification_needed",
                refused=False,
                needs_clarification=True,
                refusal_or_clarification_reason=f"ambiguous_region:{sorted(distinct_regions)}",
                target_date=target_date.isoformat(),
                is_historical_query=is_hist,
                citations=[],
                cited_doc_ids=[],
                confidence=raw_conf,
                claim_verification=ClaimVerificationResult(False, [], []),
                ignored_malicious_segments=all_ignored_injections,
                excluded_counts=excluded,
            )

        if q_product is None and len(distinct_products) > 1:
            # Check if top policies differ across products
            policy_prods = {
                d.metadata.product
                for d in matched_docs
                if d.metadata.doc_type == RAGDocType.POLICY and d.metadata.product.lower() != "all"
            }
            if len(policy_prods) > 1:
                return RAGAnswer(
                    query=query,
                    answer=(
                        f"Multiple product policies apply ({', '.join(sorted(policy_prods))}). "
                        f"Please clarify which product you are asking about."
                    ),
                    status="clarification_needed",
                    refused=False,
                    needs_clarification=True,
                    refusal_or_clarification_reason=f"ambiguous_product:{sorted(policy_prods)}",
                    target_date=target_date.isoformat(),
                    is_historical_query=is_hist,
                    citations=[],
                    cited_doc_ids=[],
                    confidence=raw_conf,
                    claim_verification=ClaimVerificationResult(False, [], []),
                    ignored_malicious_segments=all_ignored_injections,
                    excluded_counts=excluded,
                )

        # Group by (doc_type, topic/scope) and select the latest applicable version
        selected_docs, superseded_ids = self._select_latest_applicable(
            matched_docs, q_region=q_region, q_product=q_product
        )

        # Check for unresolvable tie conflict (two distinct docs at identical precedence/version/effective_date)
        selected_policies = [d for d in selected_docs if d.metadata.doc_type == RAGDocType.POLICY]
        if len(selected_policies) > 1:
            # If same (product, region, effective_date, doc_version) have conflicting numbers -> ambiguous!
            num_sets = [
                set(re.findall(r"\b\d+(?:\.\d+)?\b", doc_map[d.doc_id][1]))
                for d in selected_policies
            ]
            if len(num_sets) > 1 and any(num_sets[0] != ns for ns in num_sets[1:]):
                # Check if same topic or same effective_date/version tie
                keys = {
                    (
                        d.metadata.product.lower(),
                        d.metadata.region.upper(),
                        (d.metadata.policy_topic or "general").lower(),
                        d.metadata.effective_date or "",
                        parse_version_tuple(d.metadata.doc_version),
                    )
                    for d in selected_policies
                }
                if len(keys) == 1:
                    return RAGAnswer(
                        query=query,
                        answer=(
                            "Conflicting policies with identical priority and effective date were found "
                            f"({', '.join(d.doc_id for d in selected_policies)}). "
                            "Refusing to guess; please contact support for clarification."
                        ),
                        status="clarification_needed",
                        refused=False,
                        needs_clarification=True,
                        refusal_or_clarification_reason="unresolvable_policy_conflict",
                        target_date=target_date.isoformat(),
                        is_historical_query=is_hist,
                        citations=[],
                        cited_doc_ids=[],
                        confidence=raw_conf,
                        claim_verification=ClaimVerificationResult(False, [], []),
                        ignored_malicious_segments=all_ignored_injections,
                        excluded_counts=excluded,
                    )

        selected_ids = {d.doc_id for d in selected_docs}
        selected_hits = [h for h in hits if h.chunk.doc_id in selected_ids]
        if not selected_hits:
            selected_hits = hits

        top_score = selected_hits[0].combined_score
        selected_hits = [
            h
            for h in selected_hits
            if h.combined_score >= max(self.min_confidence, top_score * 0.75)
        ] or [selected_hits[0]]

        raw_answer = synthesize_grounded_answer(bm25_query, selected_hits, max_sentences=3)
        masked_answer = self.masker.mask(raw_answer).masked_text

        # Optional LLM polish (runs only when RUDRA_LLM_API_KEY / generator is enabled)
        # and accepts the rewrite ONLY if all claims verify against source chunks.
        if self.llm_generator is not None and getattr(self.llm_generator, "enabled", True):
            llm_candidate = self.llm_generator.synthesize(
                query, [h.chunk.text for h in selected_hits]
            )
            if llm_candidate:
                llm_masked = self.masker.mask(llm_candidate).masked_text
                llm_ver = verify_claims_against_chunks(
                    llm_masked, [h.chunk for h in selected_hits]
                )
                if llm_ver.all_supported:
                    masked_answer = llm_masked

        # Verify answer claims against selected chunks
        verification = verify_claims_against_chunks(
            masked_answer, [h.chunk for h in selected_hits]
        )
        if not verification.all_supported:
            # Strip any unsupported sentences; refuse if nothing supported remains
            if not verification.supported_claims:
                return RAGAnswer(
                    query=query,
                    answer="Refusing to answer because generated claims could not be verified against authorized sources.",
                    status="refused",
                    refused=True,
                    needs_clarification=False,
                    refusal_or_clarification_reason="unsupported_claims_detected",
                    target_date=target_date.isoformat(),
                    is_historical_query=is_hist,
                    citations=[],
                    cited_doc_ids=[],
                    confidence=0.0,
                    claim_verification=verification,
                    ignored_malicious_segments=all_ignored_injections,
                    excluded_counts=excluded,
                )
            masked_answer = " ".join(verification.supported_claims)
            verification = verify_claims_against_chunks(
                masked_answer, [h.chunk for h in selected_hits]
            )

        # Build mandatory source citations from chunks that contributed to the answer
        ans_low = masked_answer.lower()
        contributing_hits = [
            h
            for h in selected_hits
            if any(
                sent.strip().lower() in ans_low
                for sent in _SENTENCE_RE.split(h.chunk.text)
                if sent.strip()
            )
        ] or [selected_hits[0]]
        used_doc_ids = list(dict.fromkeys(h.chunk.doc_id for h in contributing_hits))
        citations: list[Citation] = []
        cit_strings: list[str] = []
        for did in used_doc_ids:
            d = doc_map[did][0]
            citations.append(
                Citation(
                    doc_id=d.doc_id,
                    title=d.title,
                    doc_type=d.metadata.doc_type.value,
                    doc_version=d.metadata.doc_version,
                    product=d.metadata.product,
                    region=d.metadata.region,
                    effective_date=d.metadata.effective_date,
                    expiry_date=d.metadata.expiry_date,
                )
            )
            cit_strings.append(
                f"{d.doc_id} (v{d.metadata.doc_version}, region={d.metadata.region}, effective={d.metadata.effective_date or 'always'})"
            )

        cited_answer = f"{masked_answer} [Source: {'; '.join(cit_strings)}]"

        return RAGAnswer(
            query=query,
            answer=cited_answer,
            status="answered",
            refused=False,
            needs_clarification=False,
            refusal_or_clarification_reason=None,
            target_date=target_date.isoformat(),
            is_historical_query=is_hist,
            citations=citations,
            cited_doc_ids=used_doc_ids,
            confidence=round(selected_hits[0].combined_score, 4),
            claim_verification=verification,
            ignored_malicious_segments=all_ignored_injections,
            superseded_doc_ids=superseded_ids,
            excluded_counts=excluded,
        )

    def _select_latest_applicable(
        self,
        matched_docs: list[RAGDocument],
        *,
        q_region: str | None,
        q_product: str | None,
    ) -> tuple[list[RAGDocument], list[str]]:
        """Select the highest-precedence latest version per policy topic / doc scope."""
        def _rank_key(doc: RAGDocument) -> tuple[int, int, date, tuple[int, ...], str]:
            reg = doc.metadata.region.upper()
            prod = doc.metadata.product.lower()
            reg_spec = 2 if (q_region and reg == q_region) else (1 if reg != "GLOBAL" else 0)
            prod_spec = 2 if (q_product and prod == q_product.lower()) else (1 if prod != "all" else 0)
            eff = parse_iso_date(doc.metadata.effective_date) or date(1970, 1, 1)
            ver = parse_version_tuple(doc.metadata.doc_version)
            return (reg_spec, prod_spec, eff, ver, doc.doc_id)

        groups: dict[tuple[str, str], list[RAGDocument]] = {}
        for d in matched_docs:
            if d.metadata.doc_type == RAGDocType.POLICY:
                topic = (d.metadata.policy_topic or "default_policy").lower()
                key = ("policy", topic)
            else:
                key = (d.metadata.doc_type.value, d.doc_id)
            groups.setdefault(key, []).append(d)

        selected: list[RAGDocument] = []
        superseded: list[str] = []

        for _, group_docs in groups.items():
            if len(group_docs) == 1:
                selected.append(group_docs[0])
                continue

            ranked = sorted(group_docs, key=_rank_key, reverse=True)
            top = ranked[0]
            top_rank = _rank_key(top)[:4]
            selected.append(top)
            for other in ranked[1:]:
                if _rank_key(other)[:4] == top_rank:
                    # Keep ties so caller can flag unresolvable conflict if contradictory
                    selected.append(other)
                else:
                    superseded.append(other.doc_id)

        return selected, superseded

    def check_claim_support(
        self,
        claim_text: str,
        *,
        auth: AuthContext | None = None,
        region: str | None = None,
        product: str | None = None,
        as_of_date: str | date | None = None,
    ) -> ClaimVerificationResult:
        """Check whether an arbitrary claim or draft answer is supported by authorized active docs."""
        today = self.clock.now().date()
        target_date, _ = extract_query_target_date(claim_text, today, as_of_date)
        q_region, q_product = self._detect_query_region_and_product(claim_text, region, product)

        chunks: list[DocumentChunk] = []
        for doc in self.list_documents():
            if not self._is_authorized(doc, auth):
                continue
            active, _ = self._is_temporally_active(doc, target_date)
            if not active:
                continue
            if q_region and doc.metadata.region.upper() not in (q_region, "GLOBAL"):
                continue
            if q_product and doc.metadata.product.lower() not in (q_product.lower(), "all"):
                continue
            sanitized, _ = sanitize_document_content(doc.content, self.injection_detector)
            if sanitized:
                chunks.extend(chunk_text(doc.doc_id, sanitized, chunk_size=500, overlap=50))

        hits, _ = self.backend.retrieve(claim_text, chunks, top_k=5)
        relevant_chunks = [h.chunk for h in hits]
        return verify_claims_against_chunks(claim_text, relevant_chunks)

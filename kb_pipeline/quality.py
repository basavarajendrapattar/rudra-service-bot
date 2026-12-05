"""Pre-activation quality test suite evaluating accuracy, grounding, and regression safety."""

from __future__ import annotations

from .config import PipelineConfig
from .models import (
    DocumentChunk,
    EvalCase,
    EvalCaseResult,
    QualityReport,
)
from .retriever import KnowledgeBackend, content_tokens, synthesize_grounded_answer
from .security import SensitiveDataMasker


def compute_lexical_grounding(answer: str, source_chunks: list[DocumentChunk]) -> float:
    """Measure what fraction of answer content tokens are grounded in retrieved source chunks."""
    if not answer.strip() or not source_chunks:
        return 0.0
    ans_tokens = content_tokens(answer)
    if not ans_tokens:
        return 0.0
    source_vocab: set[str] = set()
    for ch in source_chunks:
        source_vocab.update(ch.tokens)
    grounded = sum(1 for tok in ans_tokens if tok in source_vocab)
    return grounded / len(ans_tokens)


class QualityEvaluator:
    """Runs golden evaluation cases against a candidate KB snapshot before activation."""

    def __init__(
        self,
        config: PipelineConfig,
        backend: KnowledgeBackend,
        masker: SensitiveDataMasker | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.masker = masker or SensitiveDataMasker()

    def evaluate(
        self,
        *,
        version_id: str,
        chunks: list[DocumentChunk],
        eval_cases: list[EvalCase],
        baseline_report: QualityReport | None = None,
    ) -> QualityReport:
        """Evaluate candidate chunks against eval_cases and optional active baseline."""
        if not eval_cases:
            # No golden suite configured: check basic non-empty KB sanity
            approved = len(chunks) > 0
            reasons = [] if approved else ["Candidate knowledge base has 0 chunks"]
            return QualityReport(
                version_id=version_id,
                accuracy=1.0 if approved else 0.0,
                grounding=1.0 if approved else 0.0,
                avg_confidence=1.0 if approved else 0.0,
                total_cases=0,
                passed_cases=0,
                approved=approved,
                rejection_reasons=reasons,
                baseline_version_id=baseline_report.version_id if baseline_report else None,
                baseline_accuracy=baseline_report.accuracy if baseline_report else None,
                baseline_grounding=baseline_report.grounding if baseline_report else None,
            )

        case_results: list[EvalCaseResult] = []
        passed_count = 0
        grounding_scores: list[float] = []
        confidences: list[float] = []

        for case in eval_cases:
            hits, confidence = self.backend.retrieve(
                query=case.query,
                chunks=chunks,
                top_k=self.config.top_k_retrieval,
            )
            cited_doc_ids = list(dict.fromkeys(h.chunk.doc_id for h in hits))
            raw_answer = synthesize_grounded_answer(case.query, hits)
            answer = self.masker.mask(raw_answer).masked_text

            escalated = (
                not hits
                or not answer
                or confidence < self.config.confidence_escalation_threshold
            )

            if case.should_escalate:
                passed = escalated
                grounding = 1.0 if escalated else compute_lexical_grounding(
                    answer, [h.chunk for h in hits]
                )
                reason = "" if passed else "Expected escalation did not occur"
            else:
                answer_lower = answer.lower()
                missing_kw = [
                    kw for kw in case.expected_keywords if kw.lower() not in answer_lower
                ]
                citation_ok = (
                    True
                    if not case.expected_doc_ids
                    else any(d in case.expected_doc_ids for d in cited_doc_ids)
                )
                passed = (not escalated) and (not missing_kw) and citation_ok

                lex_grounding = compute_lexical_grounding(
                    answer, [h.chunk for h in hits]
                )
                if case.expected_doc_ids:
                    cit_score = 1.0 if citation_ok else 0.0
                    grounding = 0.7 * lex_grounding + 0.3 * cit_score
                else:
                    grounding = lex_grounding

                reasons_list = []
                if escalated:
                    reasons_list.append(f"unexpected_escalation(conf={confidence:.2f})")
                if missing_kw:
                    reasons_list.append(f"missing_keywords={missing_kw}")
                if not citation_ok:
                    reasons_list.append(
                        f"expected_docs={case.expected_doc_ids},got={cited_doc_ids}"
                    )
                reason = "; ".join(reasons_list)

            if passed:
                passed_count += 1
            grounding_scores.append(grounding)
            confidences.append(confidence)
            case_results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    passed_accuracy=passed,
                    grounding_score=round(grounding, 4),
                    confidence=confidence,
                    escalated=escalated,
                    cited_doc_ids=cited_doc_ids,
                    answer=answer,
                    reason=reason,
                )
            )

        accuracy = round(passed_count / len(eval_cases), 4)
        avg_grounding = round(sum(grounding_scores) / len(grounding_scores), 4)
        avg_confidence = round(sum(confidences) / len(confidences), 4)

        rejection_reasons: list[str] = []
        if accuracy < self.config.min_accuracy:
            rejection_reasons.append(
                f"Accuracy {accuracy:.4f} below minimum threshold {self.config.min_accuracy:.4f}"
            )
        if avg_grounding < self.config.min_grounding:
            rejection_reasons.append(
                f"Grounding {avg_grounding:.4f} below minimum threshold {self.config.min_grounding:.4f}"
            )

        if baseline_report is not None:
            if (
                not self.config.allow_accuracy_regression
                and accuracy < baseline_report.accuracy
            ):
                rejection_reasons.append(
                    f"Accuracy regression: candidate {accuracy:.4f} < active {baseline_report.accuracy:.4f}"
                )
            if (
                not self.config.allow_grounding_regression
                and avg_grounding < baseline_report.grounding
            ):
                rejection_reasons.append(
                    f"Grounding regression: candidate {avg_grounding:.4f} < active {baseline_report.grounding:.4f}"
                )

        return QualityReport(
            version_id=version_id,
            accuracy=accuracy,
            grounding=avg_grounding,
            avg_confidence=avg_confidence,
            total_cases=len(eval_cases),
            passed_cases=passed_count,
            approved=len(rejection_reasons) == 0,
            rejection_reasons=rejection_reasons,
            baseline_version_id=baseline_report.version_id if baseline_report else None,
            baseline_accuracy=baseline_report.accuracy if baseline_report else None,
            baseline_grounding=baseline_report.grounding if baseline_report else None,
            case_results=case_results,
        )

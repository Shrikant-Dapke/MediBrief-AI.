"""Two-phase stateful LangGraph orchestrator (`Plan -> Write -> Verify`, SYSTEM_ARCHITECTURE §6).

Executes:
  CheckAttachment -> [IngestDocument -> EarlyExitError | ClassifyIntent]
  ClassifyIntent  -> [ScopeRefusalNode | ConceptRAG -> BuildTurnPlan -> GenerateDraft]
  GenerateDraft   -> [VerifyGate -> Finalize | Retry (<2) | SafeFallback]

Key Milestone 4 Guarantees:
- Default retrieval path is `hybrid_rrf` with selective CPU cross-encoder reranking ONLY for
  ambiguous or low-confidence concepts (never reranking every concept by default).
- Strictly preserves NVIDIA NIM privacy boundaries: `PRIVATE_REAL` & `CREDENTIALED` data
  NEVER reach NVIDIA NIM (0 outbound HTTP calls; deterministic local Safe Fallback instead).
- Local CPU DeBERTa-v3 MNLI + 5 deterministic checks verify every draft before showing.
- Zero silent rewriting of clinical facts; bounded retries (max 2) -> deterministic Safe Fallback.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from medibrief.extract.extractor import ReportExtractionPipeline
from medibrief.extract.schemas import ReportIR, ReportType
from medibrief.generate.fallback import build_safe_fallback_explanation
from medibrief.generate.intent import build_scope_refusal_response, classify_turn_intent
from medibrief.generate.planner import build_turn_plan
from medibrief.generate.schemas import (
    GeneratedExplanation,
    IntentClassification,
    TurnIntent,
    TurnPlan,
)
from medibrief.generate.writer import GroundedExplanationWriter
from medibrief.ingest.pipeline import DocumentIngestionPipeline
from medibrief.llm.exceptions import LLMProviderError
from medibrief.privacy.data_class import (
    CLOUD_PERMITTED_CLASSES,
    DataClass,
    PrivacyViolationError,
    resolve_effective_data_class,
)
from medibrief.privacy.presidio_filter import MedicalPresidioScrubber
from medibrief.retrieve.retriever import ConceptAnchoredHybridRetriever
from medibrief.retrieve.schemas import ConceptGroundingBundle, RetrievalMode
from medibrief.terms.loinc import LoincRegistry
from medibrief.verify.gate import VerifyBeforeShowGate
from medibrief.verify.schemas import VerificationResult

logger = logging.getLogger(__name__)


class PipelineTurnState(TypedDict, total=False):
    """Typed LangGraph state carried across a single Medibrief AI conversational turn."""

    user_message: str
    attachment_bytes: bytes | None
    attachment_filename: str | None
    attachment_data_class: DataClass
    conversation_data_class: DataClass
    existing_report_ir: ReportIR | None
    pre_extracted_report_ir: ReportIR | None

    # Computed turn state
    is_new_attachment_turn: bool
    effective_data_class: DataClass
    report_ir: ReportIR | None
    scrubbed_text: str
    ingested_mime_type: str
    ingested_page_count: int
    ingested_sha256: str
    early_exit_reason: str | None
    early_exit_text: str | None
    privacy_blocked: bool

    intent_classification: IntentClassification
    educational_bundles: dict[str, ConceptGroundingBundle]
    retrieval_latency_ms: int
    selective_rerank_count: int
    turn_plan: TurnPlan

    attempt_count: int
    retry_feedback: list[str]
    draft_explanation: GeneratedExplanation | None
    verification_result: VerificationResult | None
    final_explanation: GeneratedExplanation | None
    writer_error: str | None
    total_latency_ms: int


class MedibriefLangGraphPipeline:
    """Compiled LangGraph state machine implementing Plan -> Write -> Verify."""

    def __init__(
        self,
        *,
        retriever: ConceptAnchoredHybridRetriever,
        writer: GroundedExplanationWriter | None,
        verifier_gate: VerifyBeforeShowGate,
        ingestion_pipeline: DocumentIngestionPipeline | None = None,
        presidio_scrubber: MedicalPresidioScrubber | None = None,
        extraction_pipeline: ReportExtractionPipeline | None = None,
        loinc_registry: LoincRegistry | None = None,
        max_verify_retries: int = 2,
        selective_rerank: bool = True,
    ) -> None:
        self._retriever = retriever
        self._writer = writer
        self._verifier = verifier_gate
        self._ingest = ingestion_pipeline
        self._scrubber = presidio_scrubber
        self._extract = extraction_pipeline
        self._loinc = loinc_registry or LoincRegistry()
        self._max_verify_retries = max_verify_retries
        self._selective_rerank = selective_rerank
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder: StateGraph[PipelineTurnState] = StateGraph(PipelineTurnState)

        builder.add_node("check_attachment", self._node_check_attachment)
        builder.add_node("ingest_document", self._node_ingest_document)
        builder.add_node("early_exit_error", self._node_early_exit_error)
        builder.add_node("classify_intent", self._node_classify_intent)
        builder.add_node("scope_refusal", self._node_scope_refusal)
        builder.add_node("concept_rag", self._node_concept_rag)
        builder.add_node("build_turn_plan", self._node_build_turn_plan)
        builder.add_node("generate_draft", self._node_generate_draft)
        builder.add_node("verify_gate", self._node_verify_gate)
        builder.add_node("safe_fallback", self._node_safe_fallback)
        builder.add_node("finalize_verified", self._node_finalize_verified)

        builder.add_edge(START, "check_attachment")
        builder.add_conditional_edges(
            "check_attachment",
            self._route_after_check_attachment,
            {
                "ingest_document": "ingest_document",
                "classify_intent": "classify_intent",
            },
        )
        builder.add_conditional_edges(
            "ingest_document",
            self._route_after_ingest,
            {
                "early_exit_error": "early_exit_error",
                "classify_intent": "classify_intent",
            },
        )
        builder.add_edge("early_exit_error", END)

        builder.add_conditional_edges(
            "classify_intent",
            self._route_after_intent,
            {
                "scope_refusal": "scope_refusal",
                "concept_rag": "concept_rag",
            },
        )
        builder.add_edge("scope_refusal", END)
        builder.add_edge("concept_rag", "build_turn_plan")
        builder.add_edge("build_turn_plan", "generate_draft")

        builder.add_conditional_edges(
            "generate_draft",
            self._route_after_draft,
            {
                "verify_gate": "verify_gate",
                "safe_fallback": "safe_fallback",
            },
        )
        builder.add_conditional_edges(
            "verify_gate",
            self._route_after_verify,
            {
                "finalize_verified": "finalize_verified",
                "generate_draft": "generate_draft",
                "safe_fallback": "safe_fallback",
            },
        )
        builder.add_edge("finalize_verified", END)
        builder.add_edge("safe_fallback", END)

        return builder.compile()

    def run_turn(
        self,
        *,
        user_message: str,
        conversation_data_class: DataClass = DataClass.PRIVATE_REAL,
        existing_report_ir: ReportIR | None = None,
        attachment_bytes: bytes | None = None,
        attachment_filename: str | None = None,
        attachment_data_class: DataClass = DataClass.PRIVATE_REAL,
        pre_extracted_report_ir: ReportIR | None = None,
    ) -> PipelineTurnState:
        """Execute one full conversational turn through the compiled LangGraph."""
        t0 = time.perf_counter()
        initial_state: PipelineTurnState = {
            "user_message": user_message,
            "conversation_data_class": conversation_data_class,
            "existing_report_ir": existing_report_ir,
            "attachment_bytes": attachment_bytes,
            "attachment_filename": attachment_filename,
            "attachment_data_class": attachment_data_class,
            "pre_extracted_report_ir": pre_extracted_report_ir,
            "attempt_count": 0,
            "retry_feedback": [],
            "privacy_blocked": False,
            "retrieval_latency_ms": 0,
            "selective_rerank_count": 0,
        }
        result: PipelineTurnState = self._graph.invoke(initial_state)
        result["total_latency_ms"] = int((time.perf_counter() - t0) * 1000)
        return result

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    def _node_check_attachment(self, state: PipelineTurnState) -> dict[str, Any]:
        has_bytes = bool(state.get("attachment_bytes"))
        pre_ir = state.get("pre_extracted_report_ir")
        existing_ir = state.get("existing_report_ir")

        classes: list[DataClass] = [state.get("conversation_data_class", DataClass.PRIVATE_REAL)]
        if has_bytes:
            classes.append(state.get("attachment_data_class", DataClass.PRIVATE_REAL))
        if pre_ir is not None:
            classes.append(pre_ir.data_class)
        if existing_ir is not None:
            classes.append(existing_ir.data_class)

        effective = resolve_effective_data_class(classes[0], classes[1:])
        active_ir = pre_ir if pre_ir is not None else existing_ir

        return {
            "is_new_attachment_turn": has_bytes or (pre_ir is not None),
            "effective_data_class": effective,
            "report_ir": active_ir,
        }

    def _route_after_check_attachment(
        self, state: PipelineTurnState
    ) -> Literal["ingest_document", "classify_intent"]:
        if state.get("attachment_bytes") and state.get("pre_extracted_report_ir") is None:
            return "ingest_document"
        return "classify_intent"

    def _node_ingest_document(self, state: PipelineTurnState) -> dict[str, Any]:
        raw_bytes = state.get("attachment_bytes")
        filename = state.get("attachment_filename") or "uploaded_report.pdf"
        doc_class = state.get("attachment_data_class", DataClass.PRIVATE_REAL)
        effective_class = state.get("effective_data_class", DataClass.PRIVATE_REAL)

        if raw_bytes is None:
            return {"early_exit_reason": "no_attachment_bytes"}

        if self._ingest is None or self._scrubber is None:
            return {
                "early_exit_reason": "ingestion_unconfigured",
                "early_exit_text": (
                    "Document ingestion pipeline is not configured for raw file bytes."
                ),
            }

        try:
            ingested = self._ingest.ingest_bytes(
                raw_bytes,
                filename=filename,
                data_class=doc_class,
            )
        except Exception as exc:
            return {
                "early_exit_reason": f"ingest_failed: {exc}",
                "early_exit_text": (
                    f"Medibrief AI could not safely read `{filename}`: {exc}. "
                    "Please upload a clearer PDF or image."
                ),
            }

        if not ingested.is_readable:
            return {
                "early_exit_reason": "unreadable_document",
                "early_exit_text": (
                    "The uploaded document appears blank or unreadable. Please re-upload a "
                    "clearer photo or digital PDF copy of your report."
                ),
                "ingested_mime_type": ingested.mime_type,
                "ingested_page_count": ingested.page_count,
                "ingested_sha256": ingested.sha256_hash,
            }

        scrubbed = self._scrubber.scrub_document(ingested)

        # Non-negotiable NVIDIA NIM privacy gate: NEVER send PRIVATE_REAL / CREDENTIALED
        # documents to NVIDIA NIM for cloud extraction.
        if effective_class not in CLOUD_PERMITTED_CLASSES:
            return {
                "privacy_blocked": True,
                "scrubbed_text": scrubbed.document.full_text,
                "ingested_mime_type": ingested.mime_type,
                "ingested_page_count": ingested.page_count,
                "ingested_sha256": ingested.sha256_hash,
                "early_exit_reason": "privacy_blocked_cloud_extraction",
                "early_exit_text": (
                    f"**Privacy Protection Notice:** `{filename}` is classified as "
                    f"`{effective_class.value}`. Under Medibrief AI's strict privacy policy, "
                    "private and credentialed medical reports are permanently blocked from "
                    "NVIDIA NIM cloud inference (0 outbound network requests made). Local OCR "
                    "and Presidio PII scrubbing completed strictly on your device."
                ),
            }

        if self._extract is None:
            return {
                "early_exit_reason": "extraction_unconfigured",
                "early_exit_text": "Structured extraction pipeline is not configured.",
            }

        try:
            report_ir = self._extract.build_report_ir(scrubbed)
        except PrivacyViolationError as exc:
            return {
                "privacy_blocked": True,
                "early_exit_reason": f"privacy_blocked: {exc}",
                "early_exit_text": str(exc),
            }
        except LLMProviderError as exc:
            return {
                "early_exit_reason": f"nim_extraction_error: {exc}",
                "early_exit_text": (
                    "NVIDIA NIM was temporarily unavailable while extracting structured values "
                    f"from the synthetic/public report ({exc}). Please retry shortly."
                ),
            }

        if not report_ir.is_medical or report_ir.report_type in {
            ReportType.NON_MEDICAL,
            ReportType.UNREADABLE,
        }:
            return {
                "report_ir": report_ir,
                "scrubbed_text": scrubbed.document.full_text,
                "ingested_mime_type": ingested.mime_type,
                "ingested_page_count": ingested.page_count,
                "ingested_sha256": ingested.sha256_hash,
                "early_exit_reason": f"non_medical_or_unreadable:{report_ir.report_type.value}",
                "early_exit_text": (
                    "The uploaded file does not appear to be a readable medical report "
                    f"(classified as `{report_ir.report_type.value}`). Please upload a "
                    "laboratory, radiology, pathology, or clinical summary document."
                ),
            }

        return {
            "report_ir": report_ir,
            "scrubbed_text": scrubbed.document.full_text,
            "ingested_mime_type": ingested.mime_type,
            "ingested_page_count": ingested.page_count,
            "ingested_sha256": ingested.sha256_hash,
            "early_exit_reason": None,
        }

    def _route_after_ingest(
        self, state: PipelineTurnState
    ) -> Literal["early_exit_error", "classify_intent"]:
        if state.get("early_exit_reason"):
            return "early_exit_error"
        return "classify_intent"

    def _node_early_exit_error(self, state: PipelineTurnState) -> dict[str, Any]:
        text = state.get("early_exit_text") or (
            "Unable to process this document safely. Please check the file and try again."
        )
        return {
            "final_explanation": GeneratedExplanation(
                markdown_text=text,
                provenance_records=[],
                used_fallback=True,
                fallback_reason=state.get("early_exit_reason") or "early_exit",
            )
        }

    def _node_classify_intent(self, state: PipelineTurnState) -> dict[str, Any]:
        classification = classify_turn_intent(
            state.get("user_message", ""),
            report_ir=state.get("report_ir"),
            loinc_registry=self._loinc,
            is_new_attachment_turn=bool(state.get("is_new_attachment_turn", False)),
        )
        return {"intent_classification": classification}

    def _route_after_intent(
        self, state: PipelineTurnState
    ) -> Literal["scope_refusal", "concept_rag"]:
        classification = state["intent_classification"]
        if classification.intent == TurnIntent.OUT_OF_SCOPE:
            return "scope_refusal"
        return "concept_rag"

    def _node_scope_refusal(self, state: PipelineTurnState) -> dict[str, Any]:
        text = build_scope_refusal_response(
            state["intent_classification"],
            report_ir=state.get("report_ir"),
        )
        return {
            "final_explanation": GeneratedExplanation(
                markdown_text=text,
                provenance_records=[],
                used_fallback=False,
                fallback_reason="scope_refusal",
            )
        }

    def _node_concept_rag(self, state: PipelineTurnState) -> dict[str, Any]:
        """Run local concept-anchored RAG with `hybrid_rrf` default + selective reranking."""
        t0 = time.perf_counter()
        classification = state["intent_classification"]
        report_ir = state.get("report_ir")
        bundles: dict[str, ConceptGroundingBundle] = {}

        if classification.intent == TurnIntent.FULL_EXPLANATION and report_ir is not None:
            bundles = self._retriever.retrieve_for_report_ir(
                report_ir,
                mode=RetrievalMode.HYBRID_RRF,
                selective_rerank=self._selective_rerank,
                top_k=3,
            )
        elif classification.intent == TurnIntent.FOLLOWUP_CONCEPT and report_ir is not None:
            targets = set(classification.target_concepts)
            for lab in report_ir.lab_results:
                key = lab.loinc_code or lab.test_name_normalized or lab.test_name_raw
                if key in targets or lab.is_critical:
                    if key not in bundles:
                        bundles[key] = self._retriever.retrieve_concept(
                            lab.test_name_normalized or lab.test_name_raw,
                            loinc_code=lab.loinc_code,
                            mode=RetrievalMode.HYBRID_RRF,
                            selective_rerank=self._selective_rerank,
                            top_k=3,
                        )
            for finding in report_ir.findings:
                fkey = f"finding:{finding.concept_raw.lower()}"
                if fkey in targets and fkey not in bundles:
                    bundles[fkey] = self._retriever.retrieve_concept(
                        finding.concept_normalized or finding.concept_raw,
                        mode=RetrievalMode.HYBRID_RRF,
                        selective_rerank=self._selective_rerank,
                        top_k=3,
                    )
        else:
            query = state.get("user_message", "").strip()
            if query:
                bundles["query"] = self._retriever.retrieve_concept(
                    query,
                    mode=RetrievalMode.HYBRID_RRF,
                    selective_rerank=self._selective_rerank,
                    top_k=3,
                )

        rerank_count = sum(1 for b in bundles.values() if b.rerank_triggered)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "educational_bundles": bundles,
            "retrieval_latency_ms": elapsed_ms,
            "selective_rerank_count": rerank_count,
        }

    def _node_build_turn_plan(self, state: PipelineTurnState) -> dict[str, Any]:
        plan = build_turn_plan(
            user_message=state.get("user_message", ""),
            intent_classification=state["intent_classification"],
            report_ir=state.get("report_ir"),
            educational_bundles=state.get("educational_bundles", {}),
            effective_data_class=state.get("effective_data_class", DataClass.PRIVATE_REAL),
            loinc_registry=self._loinc,
        )
        return {"turn_plan": plan}

    def _node_generate_draft(self, state: PipelineTurnState) -> dict[str, Any]:
        effective = state.get("effective_data_class", DataClass.PRIVATE_REAL)
        attempt = int(state.get("attempt_count", 0)) + 1

        # Fail-closed privacy boundary BEFORE invoking writer (0 outbound calls for private data).
        if effective not in CLOUD_PERMITTED_CLASSES:
            return {
                "attempt_count": attempt,
                "privacy_blocked": True,
                "draft_explanation": None,
                "writer_error": f"privacy_blocked:{effective.value}",
            }

        if self._writer is None:
            return {
                "attempt_count": attempt,
                "draft_explanation": None,
                "writer_error": "writer_unconfigured",
            }

        try:
            draft = self._writer.generate_draft(
                plan=state["turn_plan"],
                report_ir=state.get("report_ir"),
                retry_feedback=state.get("retry_feedback") or None,
                attempt=attempt,
            )
            return {
                "attempt_count": attempt,
                "draft_explanation": draft,
                "writer_error": None,
            }
        except PrivacyViolationError as exc:
            return {
                "attempt_count": attempt,
                "privacy_blocked": True,
                "draft_explanation": None,
                "writer_error": f"privacy_blocked:{exc}",
            }
        except LLMProviderError as exc:
            logger.warning("NVIDIA NIM writer failed on attempt %s: %s", attempt, exc)
            return {
                "attempt_count": attempt,
                "draft_explanation": None,
                "writer_error": f"provider_error:{exc}",
            }

    def _route_after_draft(
        self, state: PipelineTurnState
    ) -> Literal["verify_gate", "safe_fallback"]:
        if state.get("draft_explanation") is None:
            return "safe_fallback"
        return "verify_gate"

    def _node_verify_gate(self, state: PipelineTurnState) -> dict[str, Any]:
        draft = state["draft_explanation"]
        assert draft is not None
        verdict = self._verifier.verify(
            draft.markdown_text,
            report_ir=state.get("report_ir"),
            plan=state["turn_plan"],
        )
        return {
            "verification_result": verdict,
            "retry_feedback": list(verdict.retry_feedback),
        }

    def _route_after_verify(
        self, state: PipelineTurnState
    ) -> Literal["finalize_verified", "generate_draft", "safe_fallback"]:
        verdict = state.get("verification_result")
        if verdict is not None and verdict.passed:
            return "finalize_verified"
        attempt = int(state.get("attempt_count", 1))
        if attempt <= self._max_verify_retries:
            return "generate_draft"
        return "safe_fallback"

    def _node_finalize_verified(self, state: PipelineTurnState) -> dict[str, Any]:
        return {"final_explanation": state["draft_explanation"]}

    def _node_safe_fallback(self, state: PipelineTurnState) -> dict[str, Any]:
        privacy_blocked = bool(state.get("privacy_blocked", False))
        reason = state.get("writer_error")
        if not reason:
            verdict = state.get("verification_result")
            if verdict is not None and verdict.hard_failures:
                reason = (
                    f"verification_failed_after_{state.get('attempt_count', 1)}_attempts: "
                    + "; ".join(verdict.hard_failures[:3])
                )
            else:
                reason = "deterministic_safe_fallback"

        fallback = build_safe_fallback_explanation(
            plan=state["turn_plan"],
            report_ir=state.get("report_ir"),
            reason=reason,
            privacy_blocked=privacy_blocked,
        )
        return {"final_explanation": fallback}

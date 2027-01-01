"""Application service facade decoupling UI/benchmarks from LangGraph & persistence."""

from __future__ import annotations

from pydantic import BaseModel, Field

from medibrief.extract.schemas import ReportIR
from medibrief.generate.schemas import GeneratedExplanation, ProvenanceRecord
from medibrief.pipeline import MedibriefLangGraphPipeline
from medibrief.privacy.data_class import DataClass, normalize_data_class
from medibrief.storage.repository import MedibriefRepository
from medibrief.verify.schemas import VerificationResult


class TurnResponse(BaseModel):
    """Structured end-to-end response returned for a conversational turn."""

    conversation_id: str
    assistant_message_id: str
    markdown_text: str
    effective_data_class: DataClass
    provenance_records: list[ProvenanceRecord] = Field(default_factory=list)
    verification: VerificationResult | None = None
    used_fallback: bool = False
    fallback_reason: str | None = None
    privacy_blocked: bool = False
    attempt_count: int = 1
    selective_rerank_count: int = 0
    retrieval_latency_ms: int = 0
    nli_latency_ms: int = 0
    total_latency_ms: int = 0
    reused_persisted_report_ir: bool = False


class MedibriefService:
    """High-level conversational service coordinating persistence and LangGraph turns."""

    def __init__(
        self,
        *,
        repository: MedibriefRepository,
        pipeline: MedibriefLangGraphPipeline,
    ) -> None:
        self._repo = repository
        self._pipeline = pipeline

    @property
    def repository(self) -> MedibriefRepository:
        return self._repo

    def create_conversation(
        self,
        *,
        user_id: str = "local_user",
        title: str = "New Conversation",
        data_class: DataClass = DataClass.PRIVATE_REAL,
    ) -> str:
        conv = self._repo.create_conversation(
            user_id=user_id,
            title=title,
            data_class=data_class,
        )
        return conv.id

    def run_turn(
        self,
        *,
        conversation_id: str,
        user_message: str,
        attachment_bytes: bytes | None = None,
        attachment_filename: str | None = None,
        attachment_data_class: DataClass = DataClass.PRIVATE_REAL,
        pre_extracted_report_ir: ReportIR | None = None,
    ) -> TurnResponse:
        """Execute a turn, persisting sanitized ReportIR, messages, and verification audits.

        Follow-up turns load the persisted ReportIR directly from local SQL storage with
        ZERO repeat OCR or repeat extraction.
        """
        conv = self._repo.get_conversation(conversation_id)
        if conv is None:
            raise KeyError(f"Conversation not found: {conversation_id}")

        conv_class = normalize_data_class(conv.data_class)
        existing_ir: ReportIR | None = None
        reused_ir = False

        if attachment_bytes is None and pre_extracted_report_ir is None:
            existing_ir = self._repo.get_latest_report_ir(conversation_id)
            reused_ir = existing_ir is not None

        # Persist user message immediately.
        self._repo.add_message(
            conversation_id=conversation_id,
            role="user",
            content=user_message,
        )

        # Propagate taint immediately if an attachment or pre-extracted IR is provided.
        if attachment_bytes is not None:
            conv_class = self._repo.escalate_conversation_data_class(
                conversation_id, attachment_data_class
            )
        if pre_extracted_report_ir is not None:
            conv_class = self._repo.escalate_conversation_data_class(
                conversation_id, pre_extracted_report_ir.data_class
            )

        state = self._pipeline.run_turn(
            user_message=user_message,
            conversation_data_class=conv_class,
            existing_report_ir=existing_ir,
            attachment_bytes=attachment_bytes,
            attachment_filename=attachment_filename,
            attachment_data_class=attachment_data_class,
            pre_extracted_report_ir=pre_extracted_report_ir,
        )

        # Persist newly extracted/attached ReportIR so subsequent follow-ups skip OCR.
        new_ir = state.get("report_ir")
        if (attachment_bytes is not None or pre_extracted_report_ir is not None) and (
            new_ir is not None
        ):
            self._repo.save_document_and_report_ir(
                conversation_id=conversation_id,
                filename=attachment_filename or f"{new_ir.document_id}.pdf",
                mime_type=state.get("ingested_mime_type", "application/pdf"),
                page_count=state.get("ingested_page_count", 1),
                sha256_hash=state.get("ingested_sha256", "0" * 64),
                report_ir=new_ir,
                scrubbed_text=state.get("scrubbed_text", ""),
                status="ready" if not state.get("early_exit_reason") else "rejected",
            )

        final_exp: GeneratedExplanation | None = state.get("final_explanation")
        assert final_exp is not None
        verdict = state.get("verification_result")
        effective_class = state.get("effective_data_class", conv_class)

        assistant_msg = self._repo.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=final_exp.markdown_text,
            provenance_records=final_exp.provenance_records,
            verification_result=verdict,
            provider_used=final_exp.provider_used,
            model_used=final_exp.model_used,
            attempt_count=int(state.get("attempt_count", 1)),
            used_fallback=final_exp.used_fallback,
            fallback_reason=final_exp.fallback_reason,
            retrieval_latency_ms=int(state.get("retrieval_latency_ms", 0)),
            total_latency_ms=int(state.get("total_latency_ms", 0)),
        )

        return TurnResponse(
            conversation_id=conversation_id,
            assistant_message_id=assistant_msg.id,
            markdown_text=final_exp.markdown_text,
            effective_data_class=effective_class,
            provenance_records=final_exp.provenance_records,
            verification=verdict,
            used_fallback=final_exp.used_fallback,
            fallback_reason=final_exp.fallback_reason,
            privacy_blocked=bool(state.get("privacy_blocked", False)),
            attempt_count=int(state.get("attempt_count", 1)),
            selective_rerank_count=int(state.get("selective_rerank_count", 0)),
            retrieval_latency_ms=int(state.get("retrieval_latency_ms", 0)),
            nli_latency_ms=verdict.nli_latency_ms if verdict else 0,
            total_latency_ms=int(state.get("total_latency_ms", 0)),
            reused_persisted_report_ir=reused_ir,
        )

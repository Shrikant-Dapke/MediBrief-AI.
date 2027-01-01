"""Repository layer for local PostgreSQL 16 (and SQLite test) persistence."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from medibrief.extract.schemas import ReportIR
from medibrief.generate.schemas import ProvenanceRecord
from medibrief.privacy.data_class import (
    DataClass,
    normalize_data_class,
    resolve_effective_data_class,
)
from medibrief.storage.models import (
    Base,
    ConversationRecord,
    DocumentRecord,
    MessageRecord,
    ReportIRRecord,
    VerificationAuditRecord,
)
from medibrief.verify.schemas import VerificationResult

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(raw_name: str | None) -> str:
    """Strip directory paths and potentially identifying punctuation from uploaded filenames."""
    if not raw_name or not raw_name.strip():
        return "uploaded_document"
    leaf = raw_name.replace("\\", "/").split("/")[-1]
    cleaned = _SAFE_FILENAME_RE.sub("_", leaf).strip("._")
    return cleaned[:120] or "uploaded_document"


class MedibriefRepository:
    """Transactional persistence facade supporting PostgreSQL 16 and SQLite test databases."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        if engine.dialect.name == "sqlite":
            @event.listens_for(engine, "connect")
            def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self._session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    @classmethod
    def from_url(cls, database_url: str) -> MedibriefRepository:
        """Create repository from a PostgreSQL or SQLite SQLAlchemy database URL."""
        engine = create_engine(database_url, future=True)
        return cls(engine)

    def init_db(self) -> None:
        """Create all Medibrief AI tables idempotently."""
        Base.metadata.create_all(self._engine)

    def close(self) -> None:
        self._engine.dispose()

    def create_conversation(
        self,
        *,
        user_id: str = "local_user",
        title: str = "New Conversation",
        data_class: DataClass = DataClass.PRIVATE_REAL,
    ) -> ConversationRecord:
        with self._session_factory() as session:
            conv = ConversationRecord(
                user_id=user_id,
                title=title[:256],
                data_class=data_class.value,
            )
            session.add(conv)
            session.commit()
            session.refresh(conv)
            return conv

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        with self._session_factory() as session:
            return session.get(ConversationRecord, conversation_id)

    def list_conversations(self, *, user_id: str = "local_user") -> list[ConversationRecord]:
        with self._session_factory() as session:
            stmt = (
                select(ConversationRecord)
                .where(ConversationRecord.user_id == user_id)
                .where(ConversationRecord.is_archived.is_(False))
                .order_by(ConversationRecord.updated_at.desc())
            )
            return list(session.scalars(stmt).all())

    def escalate_conversation_data_class(
        self,
        conversation_id: str,
        incoming_class: DataClass,
    ) -> DataClass:
        """Monotonically propagate taint on a conversation (NEVER downgrades privacy class)."""
        with self._session_factory() as session:
            conv = session.get(ConversationRecord, conversation_id)
            if conv is None:
                raise KeyError(f"Conversation not found: {conversation_id}")
            current = normalize_data_class(conv.data_class)
            strictest = resolve_effective_data_class(current, [incoming_class])
            if strictest.value != conv.data_class:
                conv.data_class = strictest.value
                conv.updated_at = datetime.now(UTC)
                session.commit()
            return strictest

    def save_document_and_report_ir(
        self,
        *,
        conversation_id: str,
        filename: str,
        mime_type: str,
        page_count: int,
        sha256_hash: str,
        report_ir: ReportIR,
        scrubbed_text: str,
        status: str = "ready",
    ) -> tuple[DocumentRecord, ReportIRRecord]:
        """Persist sanitized document metadata + ReportIR and propagate DataClass taint."""
        with self._session_factory() as session:
            conv = session.get(ConversationRecord, conversation_id)
            if conv is None:
                raise KeyError(f"Conversation not found: {conversation_id}")

            current = normalize_data_class(conv.data_class)
            strictest = resolve_effective_data_class(current, [report_ir.data_class])
            conv.data_class = strictest.value
            conv.updated_at = datetime.now(UTC)

            doc = DocumentRecord(
                conversation_id=conversation_id,
                filename_sanitized=sanitize_filename(filename),
                mime_type=mime_type,
                page_count=page_count,
                sha256_hash=sha256_hash,
                data_class=report_ir.data_class.value,
                report_type=report_ir.report_type.value,
                ocr_engine=report_ir.ocr_engine_used.value,
                ocr_quality_score=report_ir.ocr_quality_score,
                status=status,
            )
            session.add(doc)
            session.flush()

            ir_rec = ReportIRRecord(
                document_id=doc.id,
                schema_version=report_ir.schema_version,
                ir_json=report_ir.model_dump(mode="json"),
                scrubbed_text=scrubbed_text,
                safety_flags=report_ir.safety_flags.model_dump(mode="json"),
            )
            session.add(ir_rec)
            session.commit()
            session.refresh(doc)
            session.refresh(ir_rec)
            return doc, ir_rec

    def get_latest_report_ir(self, conversation_id: str) -> ReportIR | None:
        """Load the latest persisted ReportIR for a conversation (zero repeat OCR)."""
        with self._session_factory() as session:
            stmt = (
                select(ReportIRRecord)
                .join(DocumentRecord, ReportIRRecord.document_id == DocumentRecord.id)
                .where(DocumentRecord.conversation_id == conversation_id)
                .order_by(ReportIRRecord.created_at.desc())
                .limit(1)
            )
            rec = session.scalars(stmt).first()
            if rec is None:
                return None
            return ReportIR.model_validate(rec.ir_json)

    def list_documents(self, conversation_id: str) -> list[DocumentRecord]:
        with self._session_factory() as session:
            stmt = (
                select(DocumentRecord)
                .where(DocumentRecord.conversation_id == conversation_id)
                .order_by(DocumentRecord.created_at.asc())
            )
            return list(session.scalars(stmt).all())

    def add_message(
        self,
        *,
        conversation_id: str,
        role: str,
        content: str,
        provenance_records: list[ProvenanceRecord] | None = None,
        verification_result: VerificationResult | None = None,
        provider_used: str | None = None,
        model_used: str | None = None,
        attempt_count: int = 1,
        used_fallback: bool = False,
        fallback_reason: str | None = None,
        retrieval_latency_ms: int = 0,
        total_latency_ms: int = 0,
    ) -> MessageRecord:
        with self._session_factory() as session:
            conv = session.get(ConversationRecord, conversation_id)
            if conv is None:
                raise KeyError(f"Conversation not found: {conversation_id}")
            conv.updated_at = datetime.now(UTC)

            msg = MessageRecord(
                conversation_id=conversation_id,
                role=role,
                content=content,
                provenance_json=[
                    p.model_dump(mode="json") for p in (provenance_records or [])
                ],
            )
            session.add(msg)
            session.flush()

            if role == "assistant" and (verification_result is not None or used_fallback):
                audit = VerificationAuditRecord(
                    message_id=msg.id,
                    provider_used=provider_used,
                    model_used=model_used,
                    passed=verification_result.passed if verification_result else False,
                    attempt_count=attempt_count,
                    used_fallback=used_fallback,
                    fallback_reason=fallback_reason,
                    hard_failures_json=(
                        list(verification_result.hard_failures) if verification_result else []
                    ),
                    soft_warnings_json=(
                        list(verification_result.soft_warnings) if verification_result else []
                    ),
                    claim_audits_json=(
                        [c.model_dump(mode="json") for c in verification_result.claim_audits]
                        if verification_result
                        else []
                    ),
                    fkgl_score=verification_result.fkgl_score if verification_result else None,
                    retrieval_latency_ms=retrieval_latency_ms,
                    nli_latency_ms=(
                        verification_result.nli_latency_ms if verification_result else 0
                    ),
                    total_latency_ms=total_latency_ms,
                )
                session.add(audit)

            session.commit()
            session.refresh(msg)
            return msg

    def list_messages(self, conversation_id: str) -> list[MessageRecord]:
        with self._session_factory() as session:
            stmt = (
                select(MessageRecord)
                .where(MessageRecord.conversation_id == conversation_id)
                .order_by(MessageRecord.created_at.asc())
            )
            return list(session.scalars(stmt).all())

    def get_verification_audit(self, message_id: str) -> VerificationAuditRecord | None:
        with self._session_factory() as session:
            stmt = select(VerificationAuditRecord).where(
                VerificationAuditRecord.message_id == message_id
            )
            return session.scalars(stmt).first()

    def delete_conversation(self, conversation_id: str) -> bool:
        """Hard-delete a conversation and cascade-delete all documents, IRs, messages & audits."""
        with self._session_factory() as session:
            conv = session.get(ConversationRecord, conversation_id)
            if conv is None:
                return False
            session.delete(conv)
            session.commit()
            return True

    def count_records(self) -> dict[str, int]:
        """Return table counts for testing cascading deletes and persistence."""
        with self._session_factory() as session:
            return {
                "conversations": self._count(session, ConversationRecord),
                "documents": self._count(session, DocumentRecord),
                "report_ir_records": self._count(session, ReportIRRecord),
                "messages": self._count(session, MessageRecord),
                "verification_audit": self._count(session, VerificationAuditRecord),
            }

    @staticmethod
    def _count(session: Session, model_cls: type[Base]) -> int:
        return len(list(session.scalars(select(model_cls)).all()))

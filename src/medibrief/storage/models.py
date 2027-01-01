"""SQLAlchemy 2.0 ORM persistence schema for Medibrief AI (PostgreSQL 16 + SQLite adapter).

Implements SYSTEM_ARCHITECTURE.md §8 ER Diagram:
- conversations -> documents -> report_ir_records
- conversations -> messages -> verification_audit

All child rows cascade-delete when a conversation is deleted (SECURITY_AND_PRIVACY.md §3.3).
Raw unredacted medical files are NEVER persisted; only sanitized metadata and ReportIR JSON.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Declarative base for Medibrief AI persistent storage."""


class ConversationRecord(Base):
    """Persistent multi-turn conversation with monotonic fail-closed DataClass."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, default="local_user")
    title: Mapped[str] = mapped_column(String(256), nullable=False, default="New Conversation")
    data_class: Mapped[str] = mapped_column(String(32), nullable=False, default="private_real")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )
    is_archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    documents: Mapped[list[DocumentRecord]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="DocumentRecord.created_at",
    )
    messages: Mapped[list[MessageRecord]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageRecord.created_at",
    )


class DocumentRecord(Base):
    """Sanitized metadata for an uploaded medical document (raw bytes never persisted)."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename_sanitized: Mapped[str] = mapped_column(String(256), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    data_class: Mapped[str] = mapped_column(String(32), nullable=False, default="private_real")
    report_type: Mapped[str] = mapped_column(String(64), nullable=False, default="lab_report")
    ocr_engine: Mapped[str] = mapped_column(String(64), nullable=False, default="none")
    ocr_quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ready")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    conversation: Mapped[ConversationRecord] = relationship(back_populates="documents")
    report_ir_record: Mapped[ReportIRRecord | None] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        uselist=False,
    )


class ReportIRRecord(Base):
    """Persisted sanitized ReportIR JSON enabling zero-repeat-OCR multi-turn follow-ups."""

    __tablename__ = "report_ir_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="2.0")
    ir_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    scrubbed_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    safety_flags: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    document: Mapped[DocumentRecord] = relationship(back_populates="report_ir_record")


class MessageRecord(Base):
    """Single user or assistant turn in a persistent conversation."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    provenance_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    conversation: Mapped[ConversationRecord] = relationship(back_populates="messages")
    verification_audit: Mapped[VerificationAuditRecord | None] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
        uselist=False,
    )


class VerificationAuditRecord(Base):
    """Complete 6-stage verification audit trail persisted alongside each assistant response."""

    __tablename__ = "verification_audit"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    message_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    provider_used: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model_used: Mapped[str | None] = mapped_column(String(128), nullable=True)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    used_fallback: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fallback_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    hard_failures_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    soft_warnings_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    claim_audits_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    fkgl_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    retrieval_latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    nli_latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    message: Mapped[MessageRecord] = relationship(back_populates="verification_audit")

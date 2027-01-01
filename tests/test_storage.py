"""Unit tests for Milestone 4 SQLAlchemy persistence, taint escalation, and cascade delete."""

from __future__ import annotations

from pathlib import Path

from medibrief.extract.schemas import LabFlag, LabResult, ReportIR, ReportType, SafetyFlags
from medibrief.generate.schemas import ProvenanceRecord
from medibrief.privacy.data_class import DataClass
from medibrief.storage.repository import MedibriefRepository, sanitize_filename
from medibrief.verify.schemas import CheckStatus, StageResult, VerificationResult


def test_storage_crud_report_ir_roundtrip_taint_escalation_and_cascade_delete(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "medibrief_test.sqlite3"
    repo = MedibriefRepository.from_url(f"sqlite:///{db_file}")
    repo.init_db()

    # 1. Filename sanitization strips directory traversal and unsafe chars.
    assert sanitize_filename(r"C:\Users\Patient\John_Doe_Lab(1).pdf") == "John_Doe_Lab_1_.pdf"
    assert sanitize_filename(None) == "uploaded_document"

    # 2. Conversation creation and strict monotonic DataClass taint escalation.
    conv = repo.create_conversation(
        user_id="researcher_1",
        title="Synthetic Lab Session",
        data_class=DataClass.SYNTHETIC,
    )
    assert conv.data_class == "synthetic"

    # Escalate SYNTHETIC -> PRIVATE_REAL.
    escalated = repo.escalate_conversation_data_class(conv.id, DataClass.PRIVATE_REAL)
    assert escalated == DataClass.PRIVATE_REAL
    # Attempt to downgrade back to SYNTHETIC MUST keep PRIVATE_REAL!
    kept = repo.escalate_conversation_data_class(conv.id, DataClass.SYNTHETIC)
    assert kept == DataClass.PRIVATE_REAL

    # 3. Persist sanitized DocumentRecord + ReportIRRecord and reload cleanly.
    ir = ReportIR(
        document_id="doc-store-1",
        data_class=DataClass.PRIVATE_REAL,
        report_type=ReportType.LAB_REPORT,
        patient_age_years=38,
        patient_sex="F",
        lab_results=[
            LabResult(
                test_name_raw="SGPT (ALT)",
                test_name_normalized="Alanine Aminotransferase (ALT)",
                loinc_code="1742-6",
                raw_value="88",
                numeric_value=88.0,
                unit_raw="U/L",
                ref_range_raw="10 - 40",
                computed_flag=LabFlag.HIGH,
            )
        ],
        safety_flags=SafetyFlags(has_critical_values=False),
    )
    doc, ir_rec = repo.save_document_and_report_ir(
        conversation_id=conv.id,
        filename="reports/my_lab.pdf",
        mime_type="application/pdf",
        page_count=1,
        sha256_hash="a" * 64,
        report_ir=ir,
        scrubbed_text="SGPT (ALT) 88 U/L (10 - 40)",
    )
    assert doc.filename_sanitized == "my_lab.pdf"
    assert ir_rec.document_id == doc.id

    loaded_ir = repo.get_latest_report_ir(conv.id)
    assert loaded_ir is not None
    assert loaded_ir.document_id == "doc-store-1"
    assert loaded_ir.data_class == DataClass.PRIVATE_REAL
    assert loaded_ir.lab_results[0].numeric_value == 88.0

    # 4. Persist user + assistant messages with provenance and verification audit.
    repo.add_message(conversation_id=conv.id, role="user", content="Explain my ALT.")
    verdict = VerificationResult(
        passed=True,
        stages={"numbers": StageResult(stage_name="numbers", status=CheckStatus.PASS)},
        fkgl_score=7.4,
        latency_ms=120,
        nli_latency_ms=95,
    )
    msg = repo.add_message(
        conversation_id=conv.id,
        role="assistant",
        content="Your ALT is 88 U/L [Report p.1].",
        provenance_records=[
            ProvenanceRecord(
                citation_id="[Report p.1]",
                provenance_type="report_ir",
                label="Alanine Aminotransferase (ALT)",
                page_num=1,
            )
        ],
        verification_result=verdict,
        provider_used="nvidia_nim",
        model_used="nvidia/nemotron-3-ultra-550b-a55b",
        attempt_count=1,
        retrieval_latency_ms=22,
        total_latency_ms=1500,
    )
    audit = repo.get_verification_audit(msg.id)
    assert audit is not None
    assert audit.passed is True
    assert audit.fkgl_score == 7.4
    assert audit.nli_latency_ms == 95
    assert len(repo.list_messages(conv.id)) == 2
    assert len(repo.list_conversations(user_id="researcher_1")) == 1

    # 5. Hard cascading delete wipes all 5 tables cleanly (SECURITY_AND_PRIVACY.md §3.3).
    assert repo.delete_conversation(conv.id) is True
    counts = repo.count_records()
    assert counts == {
        "conversations": 0,
        "documents": 0,
        "report_ir_records": 0,
        "messages": 0,
        "verification_audit": 0,
    }
    repo.close()

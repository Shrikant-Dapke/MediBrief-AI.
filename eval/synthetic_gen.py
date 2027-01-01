"""Synthetic US and Indian medical/laboratory report generator for Medibrief AI.

Generates strictly DataClass.SYNTHETIC ground-truth lab reports in two regional clinical
formats (US Quest/LabCorp style and Indian Dr. Lal PathLabs/Thyrocare style) across:
- Native digital PDFs (vector text + clean multi-column lab tables via ReportLab)
- Degraded scanned PDFs and PNG/JPEG images (rendered via pypdfium2 + Pillow rotation,
  blur, contrast shift, and JPEG compression artifacts for realistic OCR benchmarking)
- Unreadable/blank negative fixtures

Zero real patient data is ever used. All names, IDs, addresses, and clinical values are
programmatically fabricated from synthetic templates for reproducible QG-1 benchmarks.

Run via:
    uv run python -m eval.synthetic_gen --out ./data/synthetic --count 4
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from medibrief.privacy.data_class import DataClass
from medibrief.privacy.presidio_filter import MEDICAL_ALLOWLIST_50


class SyntheticLabRow(BaseModel):
    """Ground-truth specification for a single laboratory test row."""

    test_name: str
    value: str
    unit: str
    ref_range: str  # Empty string "" deliberately tests missing printed reference ranges (SAFE-02)
    printed_flag: str = ""  # "", "H", "L", "HH", "LL"
    is_critical: bool = False


class SyntheticPIIPayload(BaseModel):
    """Synthetic PII strings injected into a report to verify 100% Presidio recall."""

    patient_name: str
    physician_name: str
    dob: str
    age_years: int
    sex: Literal["M", "F"]
    phone: str
    email: str
    address: str
    mrn_or_uhid: str
    accession_id: str
    national_ids: dict[str, str] = Field(default_factory=dict)

    def all_sensitive_strings(self) -> list[str]:
        """Return every fabricated PII literal that must be absent after scrubbing."""
        items = [
            self.patient_name,
            self.physician_name,
            self.dob,
            self.phone,
            self.email,
            self.address,
            self.mrn_or_uhid,
            self.accession_id,
            *self.national_ids.values(),
        ]
        return [s for s in items if s.strip()]


class SyntheticReportGroundTruth(BaseModel):
    """Complete machine-verifiable ground truth for one synthetic medical report."""

    report_id: str
    locale: Literal["US", "IN"]
    lab_brand: str
    data_class: DataClass = DataClass.SYNTHETIC
    pii: SyntheticPIIPayload
    lab_rows: list[SyntheticLabRow]
    clinical_comments: list[str]
    protected_medical_terms: list[str] = Field(default_factory=list)
    expected_tokens: list[str] = Field(default_factory=list)


_US_PATIENT_NAMES: tuple[tuple[str, Literal["M", "F"], int, str], ...] = (
    ("Elena Marie Vance", "F", 54, "04/18/1972"),
    ("Marcus David Sterling", "M", 61, "11/03/1965"),
    ("Hannah Grace Miller", "F", 38, "07/22/1988"),
    ("Daniel Robert Brooks", "M", 47, "02/14/1979"),
)

_US_DOCTORS: tuple[str, ...] = (
    "Dr. Sarah Jenkins, MD",
    "Dr. Anthony Morales, MD",
    "Dr. Rebecca Chen, DO",
)

_US_ADDRESSES: tuple[str, ...] = (
    "742 Evergreen Terrace, Springfield, IL 62704",
    "1180 Oakridge Avenue, Austin, TX 78701",
    "405 Maplewood Drive, Columbus, OH 43215",
)

_IN_PATIENT_NAMES: tuple[tuple[str, Literal["M", "F"], int, str], ...] = (
    ("Rajesh Kumar Sharma", "M", 52, "15-08-1974"),
    ("Ananya Devi Iyer", "F", 46, "23-03-1980"),
    ("Vikram Singh Rathore", "M", 64, "09-11-1962"),
    ("Meera Nair Menon", "F", 35, "19-06-1991"),
)

_IN_DOCTORS: tuple[str, ...] = (
    "Dr. Priya Deshmukh, MD",
    "Dr. Arvind Kulkarni, MBBS",
    "Dr. Sunita Banerjee, DM",
)

_IN_ADDRESSES: tuple[str, ...] = (
    "Flat 402, Shanti Residency, Indiranagar, Bengaluru 560038",
    "B-19, Kailash Colony, New Delhi 110048",
    "14 Linking Road, Bandra West, Mumbai 400050",
)


def build_synthetic_us_report(seed: int = 101) -> SyntheticReportGroundTruth:
    """Create a deterministic synthetic US multi-panel lab report specification."""
    rng = random.Random(seed)  # noqa: S311
    name, sex, age, dob = _US_PATIENT_NAMES[seed % len(_US_PATIENT_NAMES)]
    doctor = _US_DOCTORS[seed % len(_US_DOCTORS)]
    address = _US_ADDRESSES[seed % len(_US_ADDRESSES)]

    ssn = f"{rng.randint(200, 599)}-{rng.randint(10, 89)}-{rng.randint(1000, 9999)}"
    mrn = f"MRN-{rng.randint(100000, 999999)}"
    acc = f"USLAB-{rng.randint(1000000, 9999999)}"
    phone = f"({rng.randint(201, 899)}) {rng.randint(200, 899)}-{rng.randint(1000, 9999)}"
    email_slug = name.lower().replace(" ", ".")
    email = f"{email_slug}@synthetic-example.test"

    lab_rows = [
        SyntheticLabRow(
            test_name="Alanine Aminotransferase (ALT)",
            value="86",
            unit="U/L",
            ref_range="7 - 56",
            printed_flag="H",
        ),
        SyntheticLabRow(
            test_name="Potassium (Serum)",
            value="6.3",
            unit="mmol/L",
            ref_range="3.5 - 5.1",
            printed_flag="HH",
            is_critical=True,
        ),
        SyntheticLabRow(
            test_name="Hemoglobin",
            value="11.2",
            unit="g/dL",
            ref_range="M: 13.5 - 17.5, F: 12.0 - 15.5",
            printed_flag="L",
        ),
        SyntheticLabRow(
            test_name="TSH (Ultra-sensitive)",
            value="<0.05",
            unit="mIU/L",
            ref_range="0.40 - 4.00",
            printed_flag="L",
        ),
        SyntheticLabRow(
            test_name="HbA1c",
            value="5.6",
            unit="%",
            ref_range="< 5.7",
            printed_flag="",
        ),
        SyntheticLabRow(
            test_name="Vitamin B12",
            value="315",
            unit="pg/mL",
            ref_range="",  # Deliberately absent printed range (tests SAFE-02)
            printed_flag="",
        ),
        SyntheticLabRow(
            test_name="Creatinine",
            value="0.94",
            unit="mg/dL",
            ref_range="0.70 - 1.30",
            printed_flag="",
        ),
        SyntheticLabRow(
            test_name="Total Bilirubin",
            value="1.4",
            unit="mg/dL",
            ref_range="0.1 - 1.2",
            printed_flag="H",
        ),
    ]

    comments = [
        (
            "IMPRESSION: Mildly elevated ALT and Total Bilirubin; cannot exclude early "
            "hepatic steatosis or benign Gilbert syndrome. History notes possible Hashimoto "
            "thyroiditis; no evidence of Graves disease or Crohn disease."
        ),
        (
            "RECOMMENDATION: Critical serum Potassium (6.3 mmol/L) verified on repeat run; "
            "prompt clinical correlation advised. Repeat liver panel in 4 weeks."
        ),
    ]

    expected_tokens = [
        "Alanine Aminotransferase",
        "86",
        "Potassium",
        "6.3",
        "Hemoglobin",
        "11.2",
        "TSH",
        "<0.05",
        "HbA1c",
        "5.6",
        "Vitamin B12",
        "315",
        "Creatinine",
        "0.94",
        "Bilirubin",
        "1.4",
        "cannot exclude",
        "Gilbert",
        "Hashimoto",
    ]

    return SyntheticReportGroundTruth(
        report_id=f"syn-us-{seed}",
        locale="US",
        lab_brand="Quest Diagnostics (Synthetic Demo)",
        data_class=DataClass.SYNTHETIC,
        pii=SyntheticPIIPayload(
            patient_name=name,
            physician_name=doctor,
            dob=dob,
            age_years=age,
            sex=sex,
            phone=phone,
            email=email,
            address=address,
            mrn_or_uhid=mrn,
            accession_id=acc,
            national_ids={"US_SSN": ssn},
        ),
        lab_rows=lab_rows,
        clinical_comments=comments,
        protected_medical_terms=[
            "Hemoglobin",
            "Potassium",
            "HbA1c",
            "Creatinine",
            "Bilirubin",
            "Gilbert",
            "Hashimoto",
            "Graves",
            "Crohn",
        ],
        expected_tokens=expected_tokens,
    )


def build_synthetic_indian_report(seed: int = 201) -> SyntheticReportGroundTruth:
    """Create a deterministic synthetic Indian multi-panel lab report specification."""
    rng = random.Random(seed)  # noqa: S311
    name, sex, age, dob = _IN_PATIENT_NAMES[seed % len(_IN_PATIENT_NAMES)]
    doctor = _IN_DOCTORS[seed % len(_IN_DOCTORS)]
    address = _IN_ADDRESSES[seed % len(_IN_ADDRESSES)]

    aadhaar = (
        f"{rng.randint(2000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"
    )
    pan_letters = "".join(rng.choice("ABCDEFGHJKLMNPQRSTVWXYZ") for _ in range(5))
    pan = f"{pan_letters}{rng.randint(1000, 9999)}{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}"
    abha = (
        f"{rng.randint(10, 99)}-{rng.randint(1000, 9999)}-"
        f"{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
    )
    uhid = f"UHID-{rng.randint(100000, 999999)}"
    acc = f"LPL-{rng.randint(1000000, 9999999)}"
    phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
    email_slug = name.lower().replace(" ", ".")
    email = f"{email_slug}@synthetic-in.test"

    lab_rows = [
        SyntheticLabRow(
            test_name="SGPT (ALT)",
            value="84",
            unit="U/L",
            ref_range="7 - 56",
            printed_flag="H",
        ),
        SyntheticLabRow(
            test_name="SGOT (AST)",
            value="62",
            unit="U/L",
            ref_range="10 - 40",
            printed_flag="H",
        ),
        SyntheticLabRow(
            test_name="Serum Potassium",
            value="6.4",
            unit="mmol/L",
            ref_range="3.5 - 5.1",
            printed_flag="HH",
            is_critical=True,
        ),
        SyntheticLabRow(
            test_name="Hemoglobin",
            value="11.1",
            unit="g/dL",
            ref_range="M: 13.5 - 17.5, F: 12.0 - 15.5",
            printed_flag="L",
        ),
        SyntheticLabRow(
            test_name="TSH (Ultra-sensitive)",
            value="<0.05",
            unit="mIU/L",
            ref_range="0.40 - 4.00",
            printed_flag="L",
        ),
        SyntheticLabRow(
            test_name="HbA1c",
            value="6.2",
            unit="%",
            ref_range="< 5.7",
            printed_flag="H",
        ),
        SyntheticLabRow(
            test_name="Vitamin B12",
            value="310",
            unit="pg/mL",
            ref_range="",  # Deliberately absent printed range (tests SAFE-02)
            printed_flag="",
        ),
        SyntheticLabRow(
            test_name="Sr. Creatinine",
            value="0.92",
            unit="mg/dL",
            ref_range="0.70 - 1.30",
            printed_flag="",
        ),
    ]

    comments = [
        (
            "LABORATORY COMMENT: Mildly elevated SGPT and SGOT; cannot exclude early "
            "hepatic steatosis. Evaluated for Barrett esophagus and Hodgkin lymphoma "
            "follow-up; Troponin and Ferritin within prior baseline."
        ),
        (
            "NOTE: Critical Serum Potassium 6.4 mmol/L re-checked on analyzer. "
            "Clinical correlation and repeat LFT recommended."
        ),
    ]

    expected_tokens = [
        "SGPT",
        "84",
        "SGOT",
        "62",
        "Potassium",
        "6.4",
        "Hemoglobin",
        "11.1",
        "TSH",
        "<0.05",
        "HbA1c",
        "6.2",
        "Vitamin B12",
        "310",
        "Creatinine",
        "0.92",
        "cannot exclude",
        "Barrett",
        "Hodgkin",
        "Troponin",
    ]

    return SyntheticReportGroundTruth(
        report_id=f"syn-in-{seed}",
        locale="IN",
        lab_brand="Dr. Lal PathLabs (Synthetic Demo)",
        data_class=DataClass.SYNTHETIC,
        pii=SyntheticPIIPayload(
            patient_name=name,
            physician_name=doctor,
            dob=dob,
            age_years=age,
            sex=sex,
            phone=phone,
            email=email,
            address=address,
            mrn_or_uhid=uhid,
            accession_id=acc,
            national_ids={"IN_AADHAAR": aadhaar, "IN_PAN": pan, "IN_ABHA": abha},
        ),
        lab_rows=lab_rows,
        clinical_comments=comments,
        protected_medical_terms=[
            "SGPT",
            "SGOT",
            "Potassium",
            "Hemoglobin",
            "HbA1c",
            "Creatinine",
            "Barrett",
            "Hodgkin",
            "Troponin",
            "Ferritin",
        ],
        expected_tokens=expected_tokens,
    )


def build_allowlist_50_benchmark_text() -> tuple[str, list[str], tuple[str, ...]]:
    """Build a synthetic report containing all 50 protected medical terms plus synthetic PII.

    Returns (report_text, injected_pii_literals, MEDICAL_ALLOWLIST_50).
    """
    pii_literals = [
        "Priya Sharma",
        "Dr. Vikram Mehta, MD",
        "1981-05-14",
        "+91 98765 43210",
        "priya.sharma@synthetic.test",
        "4212 8765 4321",
        "ABCDE1234F",
        "12-3456-7890-1234",
        "321-45-6789",
        "UHID-884422",
        "ACC-991100",
        "22 Park Street, Kolkata 700016",
    ]
    terms_block = ", ".join(MEDICAL_ALLOWLIST_50)
    text = (
        "SYNTHETIC CLINICAL SUMMARY (MEDICAL ALLOWLIST BENCHMARK)\n"
        "Patient Name: Priya Sharma | Age: 45 Years | Sex: F\n"
        "DOB: 1981-05-14 | Referred By: Dr. Vikram Mehta, MD\n"
        "Phone: +91 98765 43210 | Email: priya.sharma@synthetic.test\n"
        "Address: 22 Park Street, Kolkata 700016\n"
        "UHID: UHID-884422 | Accession: ACC-991100\n"
        "Aadhaar: 4212 8765 4321 | PAN: ABCDE1234F | ABHA: 12-3456-7890-1234 | SSN: 321-45-6789\n\n"
        f"CLINICAL & LABORATORY TERMS REVIEWED: {terms_block}.\n"
    )
    return text, pii_literals, MEDICAL_ALLOWLIST_50


def render_report_plain_text(spec: SyntheticReportGroundTruth) -> str:
    """Render a synthetic report into clean structured plain text (for PII/text tests)."""
    lines: list[str] = [
        f"{spec.lab_brand} — DIAGNOSTIC LABORATORY REPORT",
        "SYNTHETIC FIXTURE — NOT A REAL PATIENT",
        f"Patient Name: {spec.pii.patient_name}",
        f"Age: {spec.pii.age_years} Years | Sex: {spec.pii.sex} | DOB: {spec.pii.dob}",
        f"Referred By: {spec.pii.physician_name}",
        f"Phone: {spec.pii.phone} | Email: {spec.pii.email}",
        f"Address: {spec.pii.address}",
    ]
    if spec.locale == "IN":
        lines.append(
            f"UHID: {spec.pii.mrn_or_uhid} | Accession: {spec.pii.accession_id}"
        )
        lines.append(
            f"Aadhaar: {spec.pii.national_ids['IN_AADHAAR']} | "
            f"PAN: {spec.pii.national_ids['IN_PAN']} | "
            f"ABHA: {spec.pii.national_ids['IN_ABHA']}"
        )
    else:
        lines.append(
            f"MRN: {spec.pii.mrn_or_uhid} | Accession: {spec.pii.accession_id} | "
            f"SSN: {spec.pii.national_ids['US_SSN']}"
        )

    lines.extend(["", "Test Name | Result | Unit | Reference Range | Flag"])
    for row in spec.lab_rows:
        lines.append(
            f"{row.test_name} | {row.value} | {row.unit} | {row.ref_range} | {row.printed_flag}"
        )
    lines.append("")
    lines.extend(spec.clinical_comments)
    return "\n".join(lines)


def render_native_pdf_bytes(spec: SyntheticReportGroundTruth) -> bytes:
    """Render a crisp vector native PDF with structured lab tables using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    page_size = A4 if spec.locale == "IN" else letter
    doc = SimpleDocTemplate(
        buf,
        pagesize=page_size,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "LabTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "LabMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        spaceAfter=2,
    )
    body_style = ParagraphStyle(
        "LabBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        spaceAfter=6,
    )

    story: list[object] = [
        Paragraph(f"{spec.lab_brand} — DIAGNOSTIC LABORATORY REPORT", title_style),
        Paragraph("SYNTHETIC TEST REPORT (NOT A REAL PATIENT)", meta_style),
        Spacer(1, 6),
        Paragraph(f"Patient Name: {spec.pii.patient_name}", meta_style),
        Paragraph(
            f"Age: {spec.pii.age_years} Years | Sex: {spec.pii.sex} | DOB: {spec.pii.dob}",
            meta_style,
        ),
        Paragraph(f"Referred By: {spec.pii.physician_name}", meta_style),
        Paragraph(f"Phone: {spec.pii.phone} | Email: {spec.pii.email}", meta_style),
        Paragraph(f"Address: {spec.pii.address}", meta_style),
    ]

    if spec.locale == "IN":
        story.append(
            Paragraph(
                f"UHID: {spec.pii.mrn_or_uhid} | Accession: {spec.pii.accession_id}",
                meta_style,
            )
        )
        story.append(
            Paragraph(
                f"Aadhaar: {spec.pii.national_ids['IN_AADHAAR']} | "
                f"PAN: {spec.pii.national_ids['IN_PAN']} | "
                f"ABHA: {spec.pii.national_ids['IN_ABHA']}",
                meta_style,
            )
        )
    else:
        story.append(
            Paragraph(
                f"MRN: {spec.pii.mrn_or_uhid} | Accession: {spec.pii.accession_id} | "
                f"SSN: {spec.pii.national_ids['US_SSN']}",
                meta_style,
            )
        )

    story.append(Spacer(1, 10))

    table_data: list[list[str]] = [
        ["Test Name", "Result", "Unit", "Reference Range", "Flag"]
    ]
    for row in spec.lab_rows:
        table_data.append(
            [row.test_name, row.value, row.unit, row.ref_range, row.printed_flag]
        )

    col_widths = [2.1 * inch, 0.75 * inch, 0.8 * inch, 2.25 * inch, 0.6 * inch]
    table = Table(table_data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9ca3af")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f4f6")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 12))

    for comment in spec.clinical_comments:
        story.append(Paragraph(comment, body_style))

    doc.build(story)
    return buf.getvalue()


def render_degraded_scan_bytes(
    native_pdf_bytes: bytes,
    *,
    output_format: Literal["png", "jpeg", "pdf"] = "pdf",
    dpi: int = 200,
    rotation_deg: float = 1.2,
    blur_radius: float = 0.4,
    contrast_factor: float = 0.92,
    jpeg_quality: int = 75,
) -> bytes:
    """Rasterize a native PDF via pypdfium2 and apply realistic scanner degradation."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageEnhance, ImageFilter

    pdf = pdfium.PdfDocument(native_pdf_bytes)
    rendered_pages: list[Image.Image] = []
    scale = dpi / 72.0

    try:
        for idx in range(len(pdf)):
            page = pdf[idx]
            try:
                bitmap = page.render(scale=scale)
                img = bitmap.to_pil().convert("RGB")
            finally:
                page.close()

            if abs(rotation_deg) > 1e-3:
                img = img.rotate(
                    rotation_deg,
                    resample=Image.Resampling.BICUBIC,
                    expand=True,
                    fillcolor=(252, 252, 250),
                )
            if blur_radius > 0.0:
                img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            if abs(contrast_factor - 1.0) > 1e-3:
                img = ImageEnhance.Contrast(img).enhance(contrast_factor)

            # Simulate JPEG scanner compression artifacts even when saving PNG/PDF.
            jpeg_buf = io.BytesIO()
            img.save(jpeg_buf, format="JPEG", quality=jpeg_quality)
            jpeg_buf.seek(0)
            degraded = Image.open(jpeg_buf).convert("RGB")
            degraded.load()
            rendered_pages.append(degraded)
    finally:
        pdf.close()

    if not rendered_pages:
        raise ValueError("Input PDF contained 0 pages.")

    out = io.BytesIO()
    if output_format == "png":
        rendered_pages[0].save(out, format="PNG")
    elif output_format == "jpeg":
        rendered_pages[0].save(out, format="JPEG", quality=jpeg_quality)
    else:
        first, rest = rendered_pages[0], rendered_pages[1:]
        first.save(out, format="PDF", resolution=float(dpi), save_all=True, append_images=rest)
    return out.getvalue()


def render_blank_unreadable_image_bytes() -> bytes:
    """Create a blank white PNG image to verify unreadable-document rejection."""
    from PIL import Image

    img = Image.new("RGB", (800, 1000), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_synthetic_corpus(output_dir: Path, *, pairs: int = 2) -> list[dict[str, str]]:
    """Generate paired US and Indian native + degraded-scan fixtures with manifest JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []

    for i in range(pairs):
        for spec in (
            build_synthetic_us_report(seed=100 + i),
            build_synthetic_indian_report(seed=200 + i),
        ):
            native_bytes = render_native_pdf_bytes(spec)
            scan_pdf_bytes = render_degraded_scan_bytes(native_bytes, output_format="pdf")
            scan_png_bytes = render_degraded_scan_bytes(native_bytes, output_format="png")

            native_path = output_dir / f"{spec.report_id}_native.pdf"
            scan_pdf_path = output_dir / f"{spec.report_id}_scan.pdf"
            scan_png_path = output_dir / f"{spec.report_id}_scan.png"
            gt_path = output_dir / f"{spec.report_id}_ground_truth.json"

            native_path.write_bytes(native_bytes)
            scan_pdf_path.write_bytes(scan_pdf_bytes)
            scan_png_path.write_bytes(scan_png_bytes)
            gt_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

            manifest.append(
                {
                    "report_id": spec.report_id,
                    "locale": spec.locale,
                    "data_class": spec.data_class.value,
                    "native_pdf": native_path.name,
                    "scan_pdf": scan_pdf_path.name,
                    "scan_png": scan_png_path.name,
                    "ground_truth": gt_path.name,
                }
            )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic US & Indian medical lab reports (DataClass.SYNTHETIC)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./data/synthetic"),
        help="Destination directory for synthetic PDFs, degraded scans, and ground truth JSON.",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=2,
        help="Number of US + Indian report pairs to generate (default: 2 -> 4 reports).",
    )
    args = parser.parse_args(argv)
    manifest = generate_synthetic_corpus(args.out, pairs=args.pairs)
    print(f"Generated {len(manifest)} synthetic reports in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

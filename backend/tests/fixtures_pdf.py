import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _build_pdf(elements_builder) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=50, bottomMargin=50)
    styles = getSampleStyleSheet()
    story = elements_builder(styles)
    doc.build(story)
    return buf.getvalue()


def _styled_table(data: list[list[str]]) -> Table:
    tbl = Table(data, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def make_q1_report_pdf() -> bytes:
    def build(styles):
        normal = styles["Normal"]
        heading = styles["Heading2"]
        small = styles["BodyText"]
        small.fontSize = 8
        return [
            Paragraph("1. Q1 2026 Operational & Revenue Report", heading),
            Spacer(1, 10),
            Paragraph(
                "During Q1 2026, Klarixa expanded enterprise deployments across North America and APAC. "
                "Total quarterly revenue reached 1200 thousand USD across all operating segments.",
                normal,
            ),
            Spacer(1, 14),
            _styled_table(
                [
                    ["Region", "Revenue (USD K)", "Operating Cost (USD K)", "Active Customers"],
                    ["North America", "750", "410", "42"],
                    ["APAC", "450", "260", "28"],
                ]
            ),
            Spacer(1, 220),
            Paragraph(
                "* Footnote: North America revenue excludes a one-time onboarding credit of 50 thousand USD.",
                small,
            ),
            PageBreak(),
            Paragraph("2. Q1 Infrastructure Notes", heading),
            Spacer(1, 10),
            Paragraph(
                "System availability averaged 99.95% in Q1 2026 with zero severity-1 outages.",
                normal,
            ),
        ]

    return _build_pdf(build)


def make_q2_report_pdf() -> bytes:
    def build(styles):
        normal = styles["Normal"]
        heading = styles["Heading2"]
        return [
            Paragraph("1. Q2 2026 Operational & Revenue Report", heading),
            Spacer(1, 10),
            Paragraph(
                "In Q2 2026, total quarterly revenue grew to 1500 thousand USD driven by enterprise renewals.",
                normal,
            ),
            Spacer(1, 14),
            _styled_table(
                [
                    ["Region", "Revenue (USD K)", "Operating Cost (USD K)", "Active Customers"],
                    ["North America", "920", "460", "51"],
                    ["APAC", "580", "295", "34"],
                ]
            ),
        ]

    return _build_pdf(build)


def make_policy_v1_pdf() -> bytes:
    def build(styles):
        normal = styles["Normal"]
        heading = styles["Heading2"]
        small = styles["BodyText"]
        small.fontSize = 8
        return [
            Paragraph("1. Data Retention & Travel Policy (Version 1)", heading),
            Spacer(1, 10),
            Paragraph(
                "Standard audit log retention is 30 days for all workspace tenants. "
                "The daily travel meal allowance is $100 per employee.",
                normal,
            ),
            Spacer(1, 280),
            Paragraph(
                "Exception: Healthcare regulated tenants require 365 days retention under HIPAA addendum.",
                small,
            ),
        ]

    return _build_pdf(build)


def make_policy_v2_pdf() -> bytes:
    def build(styles):
        normal = styles["Normal"]
        heading = styles["Heading2"]
        return [
            Paragraph("1. Data Retention & Travel Policy (Version 2)", heading),
            Spacer(1, 10),
            Paragraph(
                "Updated policy effective May 2026: Standard audit log retention is 45 days for all workspace tenants. "
                "The daily travel meal allowance is $150 per employee.",
                normal,
            ),
        ]

    return _build_pdf(build)


def make_conflicting_sla_pdf() -> bytes:
    def build(styles):
        normal = styles["Normal"]
        heading = styles["Heading2"]
        return [
            Paragraph("1. Legacy Vendor SLA Schedule", heading),
            Spacer(1, 10),
            Paragraph(
                "Under the legacy vendor addendum, standard audit log retention is 60 days across environments.",
                normal,
            ),
        ]

    return _build_pdf(build)

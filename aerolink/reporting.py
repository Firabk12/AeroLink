"""Printable PDF site reports."""

from __future__ import annotations

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    TableStyle,
)


TEAL = colors.HexColor("#168f83")
DARK = colors.HexColor("#173b47")
PALE = colors.HexColor("#eaf5f3")


def _safe(value: Any) -> str:
    return escape(str(value))


def generate_site_report(
    *,
    site_name: str,
    latitude: float,
    longitude: float,
    generated_at_utc: str,
    score: float,
    risk_level: str,
    terrain_risk: float,
    weather_risk: float,
    coverage_gap_risk: float,
    band: str,
    weather_timestamp: str,
    terrain_timestamp: str,
    orbital_source: str,
    orbital_timestamp: str,
    precipitation_mm: float,
    cloud_cover_pct: float,
    horizon_azimuths: list[float],
    horizon_angles: list[float],
    placements: list[dict[str, Any]],
    forecast_rows: list[dict[str, Any]],
) -> bytes:
    """Create a self-contained PDF report and return its bytes."""
    if len(horizon_azimuths) != len(horizon_angles):
        raise ValueError("Terrain profile azimuth and horizon arrays must match.")

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"AeroLink Site Report - {site_name}",
        author="AeroLink",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="AeroTitle",
            parent=styles["Title"],
            textColor=DARK,
            alignment=TA_CENTER,
            fontSize=22,
            leading=26,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="AeroSection",
            parent=styles["Heading2"],
            textColor=TEAL,
            fontSize=13,
            leading=16,
            spaceBefore=10,
            spaceAfter=6,
        )
    )
    styles.add(ParagraphStyle(name="AeroSmall", parent=styles["BodyText"], fontSize=8, leading=11))

    story = [
        Paragraph("AeroLink Site Report", styles["AeroTitle"]),
        Paragraph(_safe(site_name), styles["Heading2"]),
        Paragraph(
            f"Coordinates: {latitude:.5f}, {longitude:.5f} &nbsp;|&nbsp; "
            f"Generated (UTC): {_safe(generated_at_utc)}",
            styles["AeroSmall"],
        ),
        Spacer(1, 10),
        Paragraph("Resilience overview", styles["AeroSection"]),
    ]

    summary = [
        ["Resilience", "Risk level", "Terrain risk", "Weather risk", "Coverage-gap risk"],
        [
            f"{score:.0f}/100",
            risk_level,
            f"{terrain_risk:.0f}/100",
            f"{weather_risk:.0f}/100",
            f"{coverage_gap_risk:.0f}/100",
        ],
    ]
    story.append(_table(summary, [1.3, 1.0, 1.1, 1.1, 1.35]))
    story.extend(
        [
            Paragraph("Weather impact", styles["AeroSection"]),
            Paragraph(
                f"Assumed link band: {_safe(band)}. Current forecast sample: "
                f"{precipitation_mm:.1f} mm/h precipitation and "
                f"{cloud_cover_pct:.0f}% cloud cover. The weather score uses an "
                "estimated rain slant-path attenuation plus a cloud-cover proxy.",
                styles["BodyText"],
            ),
            Paragraph("Terrain horizon", styles["AeroSection"]),
        ]
    )
    horizon_rows = [["Azimuth (°)", "Horizon elevation (°)"]]
    horizon_rows.extend(
        [f"{azimuth:.0f}", f"{angle:.1f}"]
        for azimuth, angle in zip(horizon_azimuths, horizon_angles, strict=True)
    )
    story.append(_table(horizon_rows, [2.2, 2.2]))

    story.append(Paragraph("Placement comparison", styles["AeroSection"]))
    placement_rows = [[
        "Placement",
        "Coordinates",
        "Terrain",
        "Weather",
        "Coverage gap",
        "Resilience",
    ]]
    for placement in placements:
        placement_rows.append(
            [
                _safe(placement["Placement"]),
                _safe(placement["Coordinates"]),
                f"{placement['Terrain risk']:.0f}",
                f"{placement['Weather risk']:.0f}",
                f"{placement['Coverage-gap risk']:.0f}",
                f"{placement['Resilience score']:.0f}",
            ]
        )
    story.append(_table(placement_rows, [1.25, 1.45, 0.72, 0.72, 0.82, 0.85], font_size=7))
    if placements:
        best = max(placements, key=lambda row: row["Resilience score"])
        story.append(
            Paragraph(
                f"Recommended sampled position: <b>{_safe(best['Placement'])}</b> "
                f"at {_safe(best['Coordinates'])}.",
                styles["BodyText"],
            )
        )

    story.append(Paragraph("Next 24 hours", styles["AeroSection"]))
    forecast_table = [["Time (UTC)", "Rain (mm/h)", "Clouds", "Weather risk", "Resilience", "Risk"]]
    for row in forecast_rows[:24]:
        timestamp = pd.Timestamp(row["time_utc"]).strftime("%Y-%m-%d %H:%M")
        forecast_table.append(
            [
                timestamp,
                f"{row['precipitation_mm']:.1f}",
                f"{row['cloud_cover_pct']:.0f}%",
                f"{row['weather_risk']:.0f}",
                f"{row['resilience_score']:.0f}",
                _safe(row["risk_level"]),
            ]
        )
    story.append(_table(forecast_table, [1.4, 0.95, 0.75, 1.1, 1.05, 0.8], font_size=7))

    story.extend(
        [
            PageBreak(),
            Paragraph("Data provenance and assumptions", styles["AeroSection"]),
            _table(
                [
                    ["Input", "Source / timestamp (UTC)"],
                    ["Weather", f"{_safe(weather_timestamp)} · Open-Meteo forecast"],
                    ["Terrain", f"{_safe(terrain_timestamp)} · Open-Meteo elevation"],
                    ["Orbital elements", f"{_safe(orbital_timestamp)} · {_safe(orbital_source)}"],
                ],
                [1.55, 4.8],
            ),
            Spacer(1, 10),
            Paragraph("Model assumptions and limitations", styles["AeroSection"]),
            Paragraph(
                "Rain attenuation is a simplified, representative Ku/Ka coefficient "
                "proxy with a fixed 5 km rain path, 0.6 path-reduction factor, "
                "25° reference elevation, and 18 dB normalization. It is not a "
                "calibrated radio link budget or a full ITU-R P.618 calculation. "
                "Cloud impact is a heuristic. Terrain is sampled in 12 directions "
                "at 250 m, 750 m, and 1.5 km; it does not represent buildings or "
                "all local obstructions. Orbital coverage is sampled every five "
                "minutes with current orbital elements and a 25° minimum elevation; the "
                "coverage-gap score is a sampled planning estimate, not a service "
                "availability guarantee. Every candidate position has its own "
                "terrain-masked orbital calculation; placement scoring assumes "
                "the same forecast weather at all candidates and does not account "
                "for property boundaries, cable routes, power, or installation constraints.",
                styles["BodyText"],
            ),
            Spacer(1, 16),
            Paragraph(
                "Use this report for preliminary field planning only. Verify site "
                "conditions and satellite service availability before deployment.",
                styles["AeroSmall"],
            ),
        ]
    )
    document.build(story)
    return buffer.getvalue()


def _table(
    rows: list[list[Any]],
    column_widths: list[float],
    *,
    font_size: int = 8,
) -> LongTable:
    table = LongTable(
        rows,
        colWidths=[width * inch for width in column_widths],
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BACKGROUND", (0, 1), (-1, -1), PALE),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b9d1cd")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table

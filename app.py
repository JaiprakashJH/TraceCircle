import csv
import io
import json
import re
import difflib
from pathlib import Path

import cv2
import numpy as np
import easyocr
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

BASE = Path(__file__).resolve().parent
PARTS_CSV = BASE / "motherboard_parts.csv"
BOARD_DB_CSV = BASE / "motherboard_database.csv"
ASSUMPTIONS_JSON = BASE / "recovery_assumptions.json"
DATA_YAML = BASE / "datasets" / "pcb_components" / "data.yaml"
OUTPUTS_DIR = BASE / "outputs"
STYLES_CSS = BASE / "styles.css"

COMPONENT_CLASSES = [
    "Resistor", "Capacitor", "Electrolytic Capacitor", "IC", "Inductor",
    "Diode", "LED", "Transistor", "Oscillator", "Connector",
    "Switch/Button", "Other", "Marker",
]


def clean_text(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def load_parts():
    rows = []
    if not PARTS_CSV.exists():
        return rows
    with open(PARTS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def load_board_db():
    rows = {}
    if not BOARD_DB_CSV.exists():
        return rows
    with open(BOARD_DB_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            code = row.get("board_code", "").upper()
            if code:
                rows[code] = row
    return rows


def load_assumptions():
    with open(ASSUMPTIONS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_price(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@st.cache_resource
def get_ocr_reader():
    return easyocr.Reader(["en"], gpu=False)


def preprocess_for_ocr(image):
    h, w = image.shape[:2]
    scale = 1.0
    max_dim = 1600
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return image, enhanced


def run_ocr(image):
    reader = get_ocr_reader()
    work, enhanced = preprocess_for_ocr(image)
    full = reader.readtext(work)
    crop = reader.readtext(enhanced)
    return full, crop


def draw_boxes(image, results):
    annotated = image.copy()
    for bbox, text, confidence in results:
        points = [(int(x), int(y)) for x, y in bbox]
        for i in range(4):
            cv2.line(annotated, points[i], points[(i + 1) % 4], (23, 107, 80), 2)
        x, y = points[0]
        cv2.putText(annotated, text, (max(x, 0), max(y - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (23, 107, 80), 1)
    return annotated


def identify_motherboard(ocr_results, parts, board_db):
    combined = " ".join(text for _, text, _ in ocr_results)
    cleaned = clean_text(combined)

    result = {
        "matched": False,
        "code": None,
        "record": None,
        "confidence": "None",
        "score": 0.0,
        "candidates": [],
        "status": "No reliable match",
        "raw_text": combined,
    }

    m = re.search(r"MS\d{4}", cleaned)
    if m:
        code = m.group()[:2] + "-" + m.group()[2:]
        if code in board_db:
            record = dict(board_db[code])
            record["name"] = f"{board_db[code].get('manufacturer', '')} {code}".strip()
            result["matched"] = True
            result["code"] = code
            result["record"] = record
            result["confidence"] = "High"
            result["score"] = 1.0
            result["status"] = f"Exact board code match: {code}"
            return result
        result["code"] = code
        result["status"] = f"Board code {code} detected but not in parts database."

    scored = []
    for row in parts:
        name = row.get("name", "")
        score = difflib.SequenceMatcher(None, cleaned, clean_text(name)).ratio()
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)

    top = scored[:3]
    for score, row in top:
        result["candidates"].append({
            "name": row.get("name", ""),
            "price": row.get("price", ""),
            "socket": row.get("socket", ""),
            "form_factor": row.get("form_factor", ""),
            "score": score,
        })

    if top:
        best_score, best_row = top[0]
        result["score"] = best_score
        if best_score >= 0.72:
            result["matched"] = True
            result["record"] = best_row
            result["confidence"] = "Strong"
            result["status"] = f"Strong candidate: {best_row.get('name', '')}"
        elif best_score >= 0.50:
            result["record"] = best_row
            result["confidence"] = "Moderate"
            result["status"] = f"Moderate candidate: {best_row.get('name', '')}"
        else:
            result["confidence"] = "Weak"
            result["status"] = "OCR text too weak to identify a motherboard reliably."

    return result


def compute_valuation(record, assumptions, weight_kg=None):
    weight = weight_kg if weight_kg else assumptions["board_weight_kg"]
    metals = assumptions["metals"]
    breakdown = []
    material_value = 0.0
    for metal in metals:
        qty_kg = metal["fraction_of_weight"] * weight
        value = qty_kg * metal["price_usd_per_kg"]
        material_value += value
        breakdown.append({
            "metal": metal["metal"],
            "qty_kg": qty_kg,
            "price_per_kg": metal["price_usd_per_kg"],
            "value": value,
            "note": metal.get("note", ""),
        })

    processing_cost = weight * assumptions["processing_cost_usd_per_kg"]
    reuse_value = 0.0
    reuse_note = "Board not identified; reuse value cannot be estimated."
    board_name = "Unknown board"
    if record:
        board_name = record.get("name") or record.get("possible_models") or record.get("manufacturer") or "Unknown board"
        price = parse_price(record.get("price"))
        if price:
            share = assumptions["reuse"]["functional_board_share_of_market_price"]
            reuse_value = price * share
            pct = int(share * 100)
            reuse_note = f"Estimated resale of a working used board ({pct}% of market price: {board_name})."
        else:
            reuse_note = f"Board identified ({board_name}) but no market price record; reuse value cannot be estimated."

    net_value = reuse_value + material_value - processing_cost
    return {
        "weight_kg": weight,
        "reuse_value": reuse_value,
        "reuse_note": reuse_note,
        "material_value": material_value,
        "breakdown": breakdown,
        "processing_cost": processing_cost,
        "net_value": net_value,
    }


def recommendation(record, match, valuation):
    lines = []
    if not match["matched"]:
        lines.append("Insufficient information: motherboard model could not be identified from the image.")
        lines.append("Reuse, component harvesting and material recovery potential cannot be assessed reliably.")
        return "Insufficient information", "Needs manual model identification.", lines

    name = record.get("name") or record.get("possible_models") or record.get("manufacturer") or "Unknown board"
    price = parse_price(record.get("price"))
    reuse = valuation["reuse_value"]
    material = valuation["material_value"]
    net = valuation["net_value"]

    if price and price >= 150:
        reuse_potential = "High"
    elif price and price >= 70:
        reuse_potential = "Moderate"
    elif price:
        reuse_potential = "Low"
    else:
        reuse_potential = "Uncertain (no market price data)"

    lines.append(f"Identified board: {name}.")
    lines.append(f"Reuse potential: {reuse_potential}.")
    lines.append("Component harvesting potential: Moderate (ICs, connectors and power components are typically harvestable; automatic detection unavailable).")
    lines.append("Material recovery potential: Moderate (copper, aluminum, steel and trace precious metals).")
    lines.append(f"Net indicative recovery value: ${net:.2f} (reuse ${reuse:.2f} + materials ${material:.2f} - processing ${valuation['processing_cost']:.2f}).")

    if reuse_potential == "High":
        verdict = "Reuse recommended"
        summary = "Board appears to be a current/higher-value model; prioritise functional testing and reuse before recycling."
    elif reuse_potential == "Moderate":
        verdict = "Reuse or component harvesting"
        summary = "Board has moderate market value; consider reuse if functional, otherwise harvest components and recycle the rest."
    else:
        verdict = "Recycle / material recovery"
        summary = "Low market value; material recovery and recycling are the most viable options."

    return verdict, summary, lines


def metal_chart(breakdown):
    labels = [b["metal"] for b in breakdown if b["value"] > 0]
    values = [b["value"] for b in breakdown if b["value"] > 0]
    if not values:
        return None
    total = sum(values)
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.45,
        textposition="outside",
        textinfo="label+percent",
        textfont=dict(size=12, color="#1A2530"),
        marker=dict(
            colors=["#1B7F5C", "#38A77A", "#5CB89A", "#8CCFBD", "#BFE6D6", "#E8F4EE"],
            line=dict(color="#FFFFFF", width=2)
        ),
        pull=[0.02] * len(values)
    )])
    fig.add_annotation(
        text=f"<b>${total:.2f}</b><br>Total",
        x=0.5, y=0.5,
        font=dict(size=15, color="#1A2530", family="Inter, sans-serif"),
        showarrow=False
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#1A2530", size=12),
        margin=dict(t=30, b=30, l=30, r=30),
        showlegend=True,
        height=400,
        autosize=True,
        legend=dict(
            font=dict(size=11, color="#1A2530"),
            orientation="v",
            x=1.02,
            y=0.5,
            xanchor="left",
            yanchor="middle",
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#E3E8EE",
            borderwidth=1
        )
    )
    fig.update_traces(textposition="outside", textinfo="label+percent",
                      textfont=dict(size=12, color="#1A2530"),
                      marker=dict(line=dict(color="#FFFFFF", width=2)))
    return fig


def inject_css():
    if STYLES_CSS.exists():
        css = STYLES_CSS.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def badge(confidence):
    mapping = {
        "High": ("tc-badge--high", "High confidence"),
        "Strong": ("tc-badge--high", "Strong match"),
        "Moderate": ("tc-badge--moderate", "Moderate match"),
        "Weak": ("tc-badge--low", "Weak match"),
        "None": ("tc-badge--none", "No match"),
    }
    css, label = mapping.get(confidence, ("tc-badge--none", "No match"))
    return f'<span class="tc-badge {css}">{label}</span>'


def check_component_weights():
    """Return True if trained component weights exist outside venv."""
    for pattern in ["*.pt", "*.onnx", "*.pth", "*.bin"]:
        for p in BASE.rglob(pattern):
            if "venv" not in str(p) and ".cache" not in str(p):
                return True
    return False


def format_currency(value, currency, rate):
    if currency == "INR":
        return f"\u20B9{value * rate:,.2f}"
    return f"${value:,.2f}"


def build_pdf_report(analysis, currency, rate):
    """Try to build a PDF report via reportlab; fall back to plain text."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        story.append(Paragraph("TraceCircle - Recovery Report", styles["Title"]))
        story.append(Spacer(1, 12))
        match = analysis["match"]
        rec = match.get("record")
        val = analysis["valuation"]
        story.append(Paragraph(f"<b>Board:</b> {rec.get('name', 'Unknown') if rec else 'Unknown'}", styles["Normal"]))
        story.append(Paragraph(f"<b>Match status:</b> {match['status']}", styles["Normal"]))
        story.append(Paragraph(f"<b>Recommendation:</b> {analysis['verdict']}", styles["Normal"]))
        story.append(Paragraph(f"<b>Reuse value:</b> {format_currency(val['reuse_value'], currency, rate)}", styles["Normal"]))
        story.append(Paragraph(f"<b>Material recovery value:</b> {format_currency(val['material_value'], currency, rate)}", styles["Normal"]))
        story.append(Paragraph(f"<b>Processing cost:</b> {format_currency(val['processing_cost'], currency, rate)}", styles["Normal"]))
        story.append(Paragraph(f"<b>Net indicative recovery value:</b> {format_currency(val['net_value'], currency, rate)}", styles["Normal"]))
        story.append(Spacer(1, 12))
        story.append(Paragraph("All values are indicative estimates based on typical scrap composition and prevailing metal prices.", styles["Normal"]))
        doc.build(story)
        buf.seek(0)
        return buf.read(), "application/pdf"
    except Exception:
        text = (
            "TraceCircle - Recovery Report\n"
            "==============================\n"
            f"Board: {analysis['match'].get('record', {}).get('name', 'Unknown')}\n"
            f"Match status: {analysis['match']['status']}\n"
            f"Recommendation: {analysis['verdict']}\n"
            f"Reuse value: {format_currency(analysis['valuation']['reuse_value'], currency, rate)}\n"
            f"Material recovery value: {format_currency(analysis['valuation']['material_value'], currency, rate)}\n"
            f"Processing cost: {format_currency(analysis['valuation']['processing_cost'], currency, rate)}\n"
            f"Net indicative recovery value: {format_currency(analysis['valuation']['net_value'], currency, rate)}\n"
            "\nAll values are indicative estimates based on typical scrap composition and prevailing metal prices.\n"
        )
        return text.encode("utf-8"), "text/plain"


def main():
    st.set_page_config(page_title="TraceCircle", page_icon="\u267b", layout="wide", initial_sidebar_state="expanded")
    inject_css()

    parts = load_parts()
    board_db = load_board_db()
    assumptions = load_assumptions()
    weights_available = check_component_weights()

    # ---------- Session state ----------
    if "uploaded" not in st.session_state:
        st.session_state.uploaded = None
    if "last_file_key" not in st.session_state:
        st.session_state.last_file_key = None
    if "currency" not in st.session_state:
        st.session_state.currency = "USD"
    if "conversion_rate" not in st.session_state:
        st.session_state.conversion_rate = 83.0

    # ---------- Sidebar ----------
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:1.5rem;">
                <div style="width:32px;height:32px;background:var(--tc-primary);border-radius:8px;
                    display:flex;align-items:center;justify-content:center;font-weight:800;color:#fff;">TC</div>
                <div>
                    <div style="font-size:16px;font-weight:800;letter-spacing:-0.5px;">TraceCircle</div>
                    <div style="font-size:11px;color:#9FB3C8;letter-spacing:1px;">Scan \u2022 Analyze \u2022 Recover</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav = st.radio(
            "Navigation",
            ["Home", "How It Works", "Impact", "About", "Contact"],
            label_visibility="collapsed",
        )

        st.markdown('<hr class="tc-sidebar-divider">', unsafe_allow_html=True)

        st.markdown('<div style="font-size:11px;font-weight:700;letter-spacing:0.8px;color:#9FB3C8;text-transform:uppercase;margin-bottom:8px;">Settings</div>', unsafe_allow_html=True)
        weight = st.number_input(
            "Assumed board weight (kg)",
            min_value=0.05,
            max_value=5.0,
            value=float(assumptions["board_weight_kg"]),
            step=0.05,
            format="%.2f",
            label_visibility="collapsed",
        )

        st.markdown('<div style="font-size:11px;font-weight:700;letter-spacing:0.8px;color:#9FB3C8;text-transform:uppercase;margin-top:1rem;margin-bottom:8px;">Component model</div>', unsafe_allow_html=True)
        if weights_available:
            st.markdown(
                '<span style="display:inline-flex;align-items:center;gap:6px;padding:6px 10px;background:#E8F4EE;border:1px solid #BFE0CC;border-radius:6px;color:#156547;font-size:12px;font-weight:700;">'
                '<span style="width:6px;height:6px;background:#1B7F5C;border-radius:50%;display:inline-block;"></span> Weights loaded'
                '</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span style="display:inline-flex;align-items:center;gap:6px;padding:6px 10px;background:#FBF3E2;border:1px solid #F0DDB0;border-radius:6px;color:#7A5A14;font-size:12px;font-weight:700;">'
                '<span style="width:6px;height:6px;background:#B7791F;border-radius:50%;display:inline-block;"></span> Detection unavailable'
                '</span>',
                unsafe_allow_html=True,
            )
        with st.expander("Supported classes", expanded=False):
            st.caption(", ".join(COMPONENT_CLASSES))

        st.markdown('<hr class="tc-sidebar-divider">', unsafe_allow_html=True)
        st.caption("TraceCircle \u2022 indicative estimates only")

    # ---------- Header ----------
    st.markdown(
        """
        <div class="tc-header">
            <div class="tc-header-content">
                <h1>Smart Recovery for a Sustainable Future</h1>
                <p>AI-assisted analysis for responsible e-waste management</p>
            </div>
            <span class="tc-status-pill"><span class="tc-status-dot"></span> Analysis ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- Section 1: Upload ----------
    st.markdown(
        """
        <div class="tc-section">
            <div class="tc-section-header">
                <div class="tc-section-number">1</div>
                <h2 class="tc-section-title">Upload Motherboard Image</h2>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="tc-upload-zone">', unsafe_allow_html=True)
    st.markdown('<div class="tc-upload-icon">\u21AA</div>', unsafe_allow_html=True)
    st.markdown('<div class="tc-upload-title">Drag and drop your image here or Browse Files</div>', unsafe_allow_html=True)
    st.markdown('<div class="tc-upload-note">JPG, JPEG, PNG \u2022 Max 10 MB</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Motherboard photograph", type=["jpg", "jpeg", "png"], label_visibility="collapsed", accept_multiple_files=False)
    st.markdown('</div>', unsafe_allow_html=True)

    # Handle new file upload
    if uploaded is not None:
        file_key = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.last_file_key != file_key:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Could not read the uploaded image. Please upload a valid JPG, JPEG or PNG file.")
                st.session_state.uploaded = None
                st.session_state.last_file_key = None
            else:
                with st.spinner("Analyzing image\u2026"):
                    try:
                        full_results, crop_results = run_ocr(image)
                    except Exception as exc:
                        st.error(f"OCR failed: {exc}")
                        full_results, crop_results = [], []
                    match = identify_motherboard(full_results + crop_results, parts, board_db)
                    annotated = draw_boxes(image, full_results)
                    valuation = compute_valuation(match.get("record"), assumptions, weight)
                    verdict, summary, lines = recommendation(match.get("record"), match, valuation)

                st.session_state.uploaded = {
                    "name": uploaded.name,
                    "size": len(file_bytes),
                    "image": image,
                    "annotated": annotated,
                    "match": match,
                    "valuation": valuation,
                    "verdict": verdict,
                    "summary": summary,
                    "lines": lines,
                    "raw_text": match.get("raw_text", ""),
                }
                st.session_state.last_file_key = file_key
    else:
        st.session_state.uploaded = None
        st.session_state.last_file_key = None

    analysis = st.session_state.uploaded
    currency = st.session_state.currency
    rate = st.session_state.conversion_rate

    # ---------- Section 2: Analysis Results ----------
    if analysis is not None:
        st.markdown(
            """
            <div class="tc-section">
                <div class="tc-section-header">
                    <div class="tc-section-number">2</div>
                    <h2 class="tc-section-title">Analysis Results</h2>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        val = analysis["valuation"]
        match = analysis["match"]
        rec = match.get("record")

        # Recommendation banner
        st.markdown(
            f"""
            <div class="tc-rec-banner">
                <span class="tc-rec-icon">\u2713</span>
                <div class="tc-rec-content">
                    <h3>{analysis['verdict']}</h3>
                    <p>{analysis['summary']}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Detailed reasoning", expanded=False):
            for line in analysis["lines"]:
                st.write("\u2022 " + line)

        # Currency selector
        st.markdown('<div class="tc-currency-row">', unsafe_allow_html=True)
        st.markdown('<span style="font-size:12px;font-weight:600;color:var(--tc-text-secondary);">Currency:</span>', unsafe_allow_html=True)
        col_cur1, col_cur2, col_cur3 = st.columns([1, 1, 2])
        with col_cur1:
            currency = st.selectbox("Currency", ["USD", "INR"], index=0 if currency == "USD" else 1, label_visibility="collapsed")
        with col_cur2:
            rate = st.number_input("Rate", min_value=0.01, value=float(rate), step=0.1, format="%.2f", label_visibility="collapsed")
        st.session_state.currency = currency
        st.session_state.conversion_rate = rate
        st.markdown('</div>', unsafe_allow_html=True)

        # KPI cards
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f'<div class="tc-kpi-card">'
                f'<div class="tc-kpi-label">Estimated Reuse Value</div>'
                f'<div class="tc-kpi-value">{format_currency(val["reuse_value"], currency, rate)}</div>'
                f'<div class="tc-kpi-sub">indicative</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="tc-kpi-card">'
                f'<div class="tc-kpi-label">Material Recovery Value</div>'
                f'<div class="tc-kpi-value">{format_currency(val["material_value"], currency, rate)}</div>'
                f'<div class="tc-kpi-sub">indicative</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="tc-kpi-card">'
                f'<div class="tc-kpi-label">Processing Cost</div>'
                f'<div class="tc-kpi-value">{format_currency(val["processing_cost"], currency, rate)}</div>'
                f'<div class="tc-kpi-sub">per board</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f'<div class="tc-kpi-card">'
                f'<div class="tc-kpi-label">Net Indicative Recovery Value</div>'
                f'<div class="tc-kpi-value">{format_currency(val["net_value"], currency, rate)}</div>'
                f'<div class="tc-kpi-sub">reuse + materials - cost</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Two-column row: ID card + Material breakdown
        id_col, mat_col = st.columns([1, 1.15])

        with id_col:
            st.markdown('<div class="tc-card">', unsafe_allow_html=True)
            st.markdown('<div class="tc-card-title">Motherboard Identification</div>', unsafe_allow_html=True)
            if rec:
                spec_price = parse_price(rec.get("price"))
                st.markdown(f"<div style='font-size:15px;font-weight:700;margin-bottom:6px;'>{rec.get('name', 'Unknown board')}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:10px;'>{match['status']}</div>", unsafe_allow_html=True)
                if match["code"]:
                    st.markdown(f"<div style='font-size:13px;'><b>Board code:</b> {match['code']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:13px;'>{badge(match['confidence'])}</div>", unsafe_allow_html=True)
                st.markdown('<div style="margin-top:14px;"></div>', unsafe_allow_html=True)
                # Specs grid
                st.markdown(
                    f"""
                    <table class="tc-table">
                        <tr><td><b>Socket</b></td><td>{rec.get('socket', 'Not available')}</td></tr>
                        <tr><td><b>Form factor</b></td><td>{rec.get('form_factor', 'Not available')}</td></tr>
                        <tr><td><b>Max memory</b></td><td>{rec.get('max_memory', 'Not available')} GB</td></tr>
                        <tr><td><b>Memory slots</b></td><td>{rec.get('memory_slots', 'Not available')}</td></tr>
                        <tr><td><b>Market price</b></td><td>{format_currency(spec_price, currency, rate) if spec_price is not None else 'Not available'}</td></tr>
                    </table>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown("<div style='color:var(--tc-text-secondary);'>Not available</div>", unsafe_allow_html=True)
                st.markdown("<div style='color:var(--tc-text-secondary);font-size:13px;'>No matching board record found in the database.</div>", unsafe_allow_html=True)
            if match.get("raw_text"):
                with st.expander("Detected OCR text", expanded=False):
                    st.write(match["raw_text"])
            st.markdown('</div>', unsafe_allow_html=True)

        with mat_col:
            st.markdown('<div class="tc-card">', unsafe_allow_html=True)
            st.markdown('<div class="tc-card-title">Material Recovery Breakdown</div>', unsafe_allow_html=True)
            tbl_left, tbl_right = st.columns([1, 1])
            with tbl_left:
                st.markdown('<table class="tc-table">', unsafe_allow_html=True)
                st.markdown('<thead><tr><th>Material</th><th>Indicative value</th></tr></thead><tbody>', unsafe_allow_html=True)
                for b in val["breakdown"]:
                    if b["value"] > 0:
                        st.markdown(
                            f"<tr><td>{b['metal']}</td><td>{format_currency(b['value'], currency, rate)}</td></tr>",
                            unsafe_allow_html=True,
                        )
                st.markdown("</tbody></table>", unsafe_allow_html=True)
            with tbl_right:
                if val["breakdown"]:
                    total_val = sum(b["value"] for b in val["breakdown"])
                    st.markdown(f"<div style='font-size:12px;font-weight:600;color:var(--tc-text-secondary);text-align:right;'>Total: {format_currency(total_val, currency, rate)}</div>", unsafe_allow_html=True)
                for b in val["breakdown"]:
                    if b["value"] > 0:
                        st.markdown(f"<div style='font-size:12px;color:var(--tc-text-secondary);margin-bottom:2px;'>{b['note']}</div>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Donut chart full width below
            chart = metal_chart(val["breakdown"])
            if chart:
                st.markdown('<div class="tc-donut-container">', unsafe_allow_html=True)
                st.plotly_chart(chart, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # Component analysis
        st.markdown('<div class="tc-card">', unsafe_allow_html=True)
        st.markdown('<div class="tc-card-title">Component Analysis</div>', unsafe_allow_html=True)
        if not weights_available:
            st.markdown(
                '<div class="tc-notice-amber">'
                'Component detection unavailable. No detections are shown. No trained component-detection weights were found '
                'in the project, so no component counts or percentages are fabricated.'
                '</div>',
                unsafe_allow_html=True,
            )
            with st.expander("Supported classes", expanded=False):
                st.caption(", ".join(COMPONENT_CLASSES))
        else:
            st.info("Trained component-detection weights are available. Automatic detection can be enabled by wiring the model into this section.")
        st.markdown('</div>', unsafe_allow_html=True)

        # Action buttons
        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])
        with btn_col1:
            pdf_bytes, mime = build_pdf_report(analysis, currency, rate)
            ext = ".pdf" if mime == "application/pdf" else ".txt"
            st.download_button(
                label="\u21BB Export report (PDF)",
                data=pdf_bytes,
                file_name=f"tracecircle_report{ext}",
                mime=mime,
                use_container_width=True,
            )
        with btn_col2:
            if st.button("\u21BA Analyze another board", use_container_width=True):
                st.session_state.uploaded = None
                st.session_state.last_file_key = None
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------- Section 3: Visual Evidence ----------
    if analysis is not None:
        st.markdown(
            """
            <div class="tc-section">
                <div class="tc-section-header">
                    <div class="tc-section-number">3</div>
                    <h2 class="tc-section-title">Visual Evidence</h2>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.markdown('<div class="tc-image-card">', unsafe_allow_html=True)
            st.markdown('<div class="tc-image-card-header">Original Image</div>', unsafe_allow_html=True)
            st.markdown('<div class="tc-image-card-content">', unsafe_allow_html=True)
            st.image(cv2.cvtColor(analysis["image"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with img_col2:
            st.markdown('<div class="tc-image-card">', unsafe_allow_html=True)
            st.markdown('<div class="tc-image-card-header">OCR Text Regions</div>', unsafe_allow_html=True)
            st.markdown('<div class="tc-image-card-content">', unsafe_allow_html=True)
            st.image(cv2.cvtColor(analysis["annotated"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ---------- Footer ----------
    st.markdown(
        """
        <div class="tc-footer">
            Values are indicative estimates based on typical scrap composition and prevailing metal prices.
            Do not confuse market purchase price with scrap or recovered-metal value. Verify with physical
            inspection and a certified recycler before any action.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

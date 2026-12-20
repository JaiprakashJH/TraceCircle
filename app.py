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

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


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

    # Gold assumptions (editable via UI, stored in session state)
    gold_ppm = st.session_state.get("gold_ppm", assumptions.get("gold_ppm", 40))
    gold_price_per_g = st.session_state.get("gold_price_per_g", assumptions.get("gold_price_per_g", 66.00))
    gold_recovery_rate = st.session_state.get("gold_recovery_rate", assumptions.get("gold_recovery_rate", 0.85))

    for metal in metals:
        if metal["metal"].startswith("Gold"):
            # ppm = mg/kg.  gold_mg = weight_kg * ppm; gold_g = gold_mg / 1000
            gold_mass_g = weight * gold_ppm / 1000.0
            gold_value = gold_mass_g * gold_price_per_g * gold_recovery_rate
            # Range: low at 70% recovery, high at 95% recovery
            gold_low = gold_mass_g * gold_price_per_g * 0.70
            gold_high = gold_mass_g * gold_price_per_g * 0.95
            material_value += gold_value
            breakdown.append({
                "metal": metal["metal"],
                "qty_kg": gold_mass_g / 1000.0,
                "price_per_kg": gold_price_per_g * 1000.0,
                "value": gold_value,
                "note": metal.get("note", ""),
                "_gold_low": gold_low,
                "_gold_high": gold_high,
                "_gold_mass_g": gold_mass_g,
            })
        else:
            qty_kg = metal["fraction_of_weight"] * weight
            value = qty_kg * metal["price_per_kg"] if "price_per_kg" in metal else qty_kg * metal["price_usd_per_kg"]
            material_value += value
            breakdown.append({
                "metal": metal["metal"],
                "qty_kg": qty_kg,
                "price_per_kg": metal.get("price_per_kg", metal.get("price_usd_per_kg")),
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


def metal_chart(breakdown, exclude_gold=False):
    labels = [b["metal"] for b in breakdown if b["value"] > 0]
    values = [b["value"] for b in breakdown if b["value"] > 0]

    if exclude_gold:
        filtered = [(l, v) for l, v in zip(labels, values) if "Gold" not in l]
        if not filtered:
            return None
        labels, values = zip(*filtered)

    if not values:
        return None

    total = sum(values)
    # Categorical palette with clearly distinct hues
    palette = ["#D4A017", "#B87333", "#9CA3AF", "#3B82F6", "#475569", "#10B981", "#1B7F5C"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.45,
        textposition="inside",
        textinfo="label+percent",
        textfont=dict(size=11, color="#FFFFFF"),
        marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
        hovertemplate="<b>%{label}</b><br>Value: %{value:.2f}<br>Share: %{percent}<extra></extra>",
        showlegend=False,
    )])

    fig.add_annotation(
        text=f"<b>${total:.2f}</b><br>Total",
        x=0.5, y=0.5,
        font=dict(size=14, color="#1A2530", family="Inter, sans-serif"),
        showarrow=False
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#1A2530", size=12),
        margin=dict(t=20, b=20, l=20, r=150),
        showlegend=True,
        height=300,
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
            f"Board: {(analysis['match'].get('record') or {}).get('name', 'Unknown')}\n"
            f"Match status: {analysis['match']['status']}\n"
            f"Recommendation: {analysis['verdict']}\n"
            f"Reuse value: {format_currency(analysis['valuation']['reuse_value'], currency, rate)}\n"
            f"Material recovery value: {format_currency(analysis['valuation']['material_value'], currency, rate)}\n"
            f"Processing cost: {format_currency(analysis['valuation']['processing_cost'], currency, rate)}\n"
            f"Net indicative recovery value: {format_currency(analysis['valuation']['net_value'], currency, rate)}\n"
            "\nAll values are indicative estimates based on typical scrap composition and prevailing metal prices.\n"
        )
        return text.encode("utf-8"), "text/plain"


# ---------- Page renderers ----------

def render_sidebar(assumptions, weights_available):
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:1.5rem;">
                <div style="width:32px;height:32px;background:var(--tc-primary);border-radius:8px;
                    display:flex;align-items:center;justify-content:center;font-weight:800;color:#fff;">TC</div>
                <div>
                    <div style="font-size:16px;font-weight:800;letter-spacing:-0.5px;">TraceCircle</div>
                    <div style="font-size:11px;color:#E8EEF5;letter-spacing:1px;">Turn e-waste into recovered value</div>
                    <div style="font-size:10px;color:#9FB0C3;letter-spacing:0.5px;">Scan \u2022 Analyze \u2022 Recover</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_items = ["Home", "How It Works", "Impact", "About", "Contact"]
        current = st.session_state.page
        idx = nav_items.index(current) if current in nav_items else 0

        nav = st.radio(
            "Navigation",
            nav_items,
            index=idx,
            label_visibility="collapsed",
        )
        st.session_state.page = nav

        st.markdown('<hr class="tc-sidebar-divider">', unsafe_allow_html=True)

        st.markdown('<span class="tc-sidebar-heading">Settings</span>', unsafe_allow_html=True)
        weight = st.number_input(
            "Assumed board weight (kg)",
            min_value=0.05,
            max_value=5.0,
            value=float(assumptions["board_weight_kg"]),
            step=0.05,
            format="%.2f",
            label_visibility="collapsed",
        )
        st.session_state.board_weight = weight

        st.markdown('<span class="tc-sidebar-heading">Component model</span>', unsafe_allow_html=True)
        if weights_available:
            st.markdown(
                '<span class="tc-chip-available"><span class="tc-chip-dot" style="background:var(--tc-primary);"></span> Weights loaded</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="tc-chip-unavailable"><span class="tc-chip-dot" style="background:var(--tc-amber-text);"></span> Detection unavailable</span>',
                unsafe_allow_html=True,
            )
        with st.expander("Supported classes", expanded=False):
            st.caption(", ".join(COMPONENT_CLASSES))

        st.markdown('<hr class="tc-sidebar-divider">', unsafe_allow_html=True)
        st.caption("TraceCircle \u2022 indicative estimates only")
    return st.session_state.get("board_weight", assumptions["board_weight_kg"])


def render_header(currency, rate):
    st.markdown(
        """
        <div class="tc-header">
            <div class="tc-header-content">
                <h1>Smart Recovery for a Sustainable Future</h1>
                <p>Scan a motherboard. Identify it. Decide: reuse, harvest or recycle.</p>
            </div>
            <span class="tc-status-pill"><span class="tc-status-dot"></span> Analysis ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Currency selector as inline control in header area
    col_cur1, col_cur2, col_spacer = st.columns([1, 1, 4])
    with col_cur1:
        currency = st.selectbox("Currency", ["USD", "INR"], index=0 if currency == "USD" else 1, label_visibility="collapsed")
    with col_cur2:
        show_inr = currency == "INR"
        rate = st.number_input("Rate", min_value=0.01, value=float(rate), step=0.1, format="%.2f",
                               label_visibility="collapsed", disabled=not show_inr)
    st.session_state.currency = currency
    st.session_state.conversion_rate = rate
    return currency, rate


def render_upload_row():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge">1</div>
            <h3>Upload Motherboard Image</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    analysis = st.session_state.get("analysis")

    if analysis is None:
        uploaded = st.file_uploader(
            "Motherboard photograph",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            accept_multiple_files=False,
            key="main_uploader",
        )
        if uploaded is not None:
            if uploaded.size > MAX_FILE_SIZE_BYTES:
                st.error(f"File too large: {uploaded.size / (1024*1024):.1f} MB. Maximum {MAX_FILE_SIZE_MB} MB.")
                return None
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Could not read the uploaded image. Please upload a valid JPG, JPEG or PNG file.")
                return None
            return {
                "name": uploaded.name,
                "size": len(file_bytes),
                "image": image,
                "file_bytes": file_bytes,
            }
    else:
        # Collapsed strip showing uploaded file
        st.markdown(
            f'<div class="tc-upload-strip">'
            f'<span style="font-weight:700;">{analysis["name"]}</span>'
            f'<span style="color:var(--tc-text-secondary);">\u2022 {analysis["size"] / 1024:.1f} KB</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("Remove", key="remove_upload", type="secondary"):
            st.session_state.analysis = None
            st.session_state.upload_pending = None
            st.rerun()
    return None


def render_results_row(analysis, currency, rate):
    val = analysis["valuation"]
    match = analysis["match"]
    rec = match.get("record")

    # Row B: Recommendation banner (left ~40%) + KPI cards (right)
    rec_col, kpi_col = st.columns([1.5, 2.5])

    with rec_col:
        with st.container(border=True):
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

    with kpi_col:
        st.markdown('<div class="tc-kpi-grid">', unsafe_allow_html=True)
        kpis = [
            ("Estimated Reuse Value", val["reuse_value"], "indicative"),
            ("Material Recovery Value", val["material_value"], "indicative"),
            ("Processing Cost", val["processing_cost"], "per board"),
            ("Net Indicative Recovery Value", val["net_value"], "reuse + materials - cost"),
        ]
        for label, value, sub in kpis:
            st.markdown(
                f'<div class="tc-kpi-card">'
                f'<div class="tc-kpi-label">{label}</div>'
                f'<div class="tc-kpi-value">{format_currency(value, currency, rate)}</div>'
                f'<div class="tc-kpi-sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)
        st.caption(val["reuse_note"])


def render_cards_row(analysis, currency, rate, weights_available):
    val = analysis["valuation"]
    match = analysis["match"]
    rec = match.get("record")

    id_col, mat_col, mix_col = st.columns(3)

    # Left: Board Identification
    with id_col:
        with st.container(border=True):
            st.markdown('<div class="tc-section-compact"><div class="tc-section-badge">2a</div><h3>Board Identification</h3></div>', unsafe_allow_html=True)
            if rec:
                spec_price = parse_price(rec.get("price"))
                st.markdown(f"<div style='font-size:15px;font-weight:700;margin-bottom:6px;'>{rec.get('name', 'Unknown board')}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:8px;'>{match['status']}</div>", unsafe_allow_html=True)
                if match["code"]:
                    st.markdown(f"<div style='font-size:13px;margin-bottom:4px;'><b>Board code:</b> {match['code']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:13px;margin-bottom:10px;'>{badge(match['confidence'])}</div>", unsafe_allow_html=True)
                # Specs as compact 2-column key/value table
                st.markdown(
                    f"""
                    <table class="tc-table">
                        <tr><td style="width:45%;"><b>Socket</b></td><td>{rec.get('socket', 'Not available')}</td></tr>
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

    # Middle: Material Recovery table
    with mat_col:
        with st.container(border=True):
            st.markdown('<div class="tc-section-compact"><div class="tc-section-badge">2b</div><h3>Material Recovery</h3></div>', unsafe_allow_html=True)
            st.markdown('<table class="tc-table">', unsafe_allow_html=True)
            st.markdown('<thead><tr><th style="width:40%;">Material</th><th style="width:35%;">Indicative value</th><th style="width:25%;">Share %</th></tr></thead><tbody>', unsafe_allow_html=True)
            total_val = sum(b["value"] for b in val["breakdown"])
            for b in val["breakdown"]:
                if b["value"] > 0:
                    share = b["value"] / total_val * 100 if total_val > 0 else 0
                    # Gold range note
                    note = b.get("note", "")
                    if "_gold_low" in b:
                        note += f" (range {format_currency(b['_gold_low'], currency, rate)} \u2013 {format_currency(b['_gold_high'], currency, rate)})"
                    st.markdown(
                        f"<tr><td>{b['metal']}</td><td>{format_currency(b['value'], currency, rate)}</td><td>{share:.1f}%</td></tr>",
                        unsafe_allow_html=True,
                    )
            st.markdown(
                f'<tr class="tc-table-row-total"><td><b>Total</b></td><td><b>{format_currency(total_val, currency, rate)}</b></td><td><b>100.0%</b></td></tr>',
                unsafe_allow_html=True,
            )
            st.markdown("</tbody></table>", unsafe_allow_html=True)

    # Right: Material Mix donut chart
    with mix_col:
        with st.container(border=True):
            st.markdown('<div class="tc-section-compact"><div class="tc-section-badge">2c</div><h3>Material Mix</h3></div>', unsafe_allow_html=True)
            exclude_gold = st.checkbox("Show without gold", value=st.session_state.get("exclude_gold", False), key="exclude_gold_cb")
            st.session_state.exclude_gold = exclude_gold
            chart = metal_chart(val["breakdown"], exclude_gold=exclude_gold)
            if chart:
                st.markdown('<div class="tc-donut-wrap">', unsafe_allow_html=True)
                st.plotly_chart(chart, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            # Dominance caption
            total_val = sum(b["value"] for b in val["breakdown"])
            if total_val > 0:
                for b in val["breakdown"]:
                    if b["value"] > 0 and b["value"] / total_val > 0.80:
                        st.caption("Value is dominated by gold; estimate has high uncertainty.")
                        break


def render_visual_evidence(analysis):
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge">3</div>
            <h3>Visual Evidence</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        with st.container(border=True):
            st.markdown('<div style="font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;">Original Image</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(analysis["image"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.markdown('<div class="tc-image-caption">Uploaded motherboard photograph</div>', unsafe_allow_html=True)
    with img_col2:
        with st.container(border=True):
            st.markdown('<div style="font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;">OCR Text Regions</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(analysis["annotated"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.markdown('<div class="tc-image-caption">Detected text regions with bounding boxes</div>', unsafe_allow_html=True)


def render_component_row(analysis, weights_available):
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge">4</div>
            <h3>Component Analysis &amp; Actions</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Component analysis strip (single line)
    with st.container(border=True):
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

    # Action buttons right-aligned
    btn_col1, btn_col2, btn_spacer = st.columns([1, 1, 3])
    with btn_col1:
        pdf_bytes, mime = build_pdf_report(analysis, st.session_state.currency, st.session_state.conversion_rate)
        ext = ".pdf" if mime == "application/pdf" else ".txt"
        st.download_button(
            label="Export report (PDF)",
            data=pdf_bytes,
            file_name=f"tracecircle_report{ext}",
            mime=mime,
            use_container_width=True,
        )
    with btn_col2:
        if st.button("Analyze another board", use_container_width=True, type="secondary"):
            st.session_state.analysis = None
            st.session_state.upload_pending = None
            st.rerun()


def render_footer():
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


# ---------- Other pages ----------

def render_how_it_works():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>How It Works</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    steps = [
        ("Upload", "Upload a JPG, JPEG or PNG photograph of a motherboard (max 10 MB)."),
        ("OCR and board identification", "EasyOCR reads printed codes from the image. Detected codes are matched against the motherboard parts database using exact code matching and fuzzy name matching."),
        ("Value estimation", "Reuse value is estimated as a share of the board's market price. Material recovery value uses indicative scrap composition (copper, aluminum, steel, gold, silver) and prevailing metal prices. Processing costs are subtracted to give a net indicative recovery value."),
        ("Recommendation", "Based on the board's market value and estimated recovery potential, the platform suggests reuse, component harvesting, or material recovery."),
    ]
    for i, (title, desc) in enumerate(steps, 1):
        with st.container(border=True):
            st.markdown(f"<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:4px;'>{i}. {title}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:13px;color:var(--tc-text-secondary);'>{desc}</div>", unsafe_allow_html=True)

    st.markdown('<div style="margin-top:16px;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Data sources and assumptions</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);'>"
            "Motherboard specifications and market prices come from <code>motherboard_parts.csv</code> "
            "and <code>motherboard_database.csv</code>. Material recovery assumptions (metal fractions, "
            "prices, processing cost) come from <code>recovery_assumptions.json</code>. "
            "Component classes come from <code>datasets/pcb_components/data.yaml</code>."
            "</div>",
            unsafe_allow_html=True,
        )


def render_impact():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>Impact</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:16px;'>"
        "Motherboards contain recoverable materials including copper, aluminum, steel, and trace precious metals. "
        "Identifying a board's model and estimating its recovery value helps decide whether to reuse, harvest "
        "components, or recycle for material value &mdash; reducing e-waste and recovering resources."
        "</div>",
        unsafe_allow_html=True,
    )

    # Estimate section computed only from real inputs
    analysis = st.session_state.get("analysis")
    if analysis is not None:
        val = analysis["valuation"]
        currency = st.session_state.currency
        rate = st.session_state.conversion_rate
        with st.container(border=True):
            st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Indicative recovery estimate (from your uploaded board)</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:8px;'>"
                f"Board: {(analysis['match'].get('record') or {}).get('name', 'Unknown')}<br>"
                f"Net indicative recovery value: <b>{format_currency(val['net_value'], currency, rate)}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption("All values are indicative estimates based on typical scrap composition and prevailing metal prices. No invention of statistics.")
    else:
        with st.container(border=True):
            st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Indicative recovery estimate</div>", unsafe_allow_html=True)
            st.info("Upload and analyze a motherboard on the Home page to see an indicative recovery estimate here.")


def render_about():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>About</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:12px;'>"
        "TraceCircle is an AI-assisted electronic waste analysis and economic recovery platform. "
        "It analyzes motherboard photographs to identify the model, estimate reuse and material "
        "recovery value, and recommend whether to reuse, harvest components, or recycle."
        "</div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Scope</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);'>"
            "Supports JPG, JPEG, PNG motherboard images. OCR-based identification using EasyOCR. "
            "Database matching against ~5,000 motherboard records. Material recovery estimates "
            "based on indicative scrap composition assumptions."
            "</div>",
            unsafe_allow_html=True,
        )
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Limitations</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);'>"
            "\u2022 All recovery values are indicative estimates, not valuation quotes.<br>"
            "\u2022 Component detection requires trained weights that are not present in this project.<br>"
            "\u2022 OCR identification depends on visible printed codes in the image.<br>"
            "\u2022 Metal composition assumptions are typical values, not measured data.<br>"
            "\u2022 Runs on CPU; EasyOCR model downloads on first use."
            "</div>",
            unsafe_allow_html=True,
        )


def render_contact():
    st.markdown(
        """
        <div class="tc-section-compact">
            <div class="tc-section-badge"></div>
            <h3>Contact</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown("<div style='font-size:13px;font-weight:700;color:var(--tc-text);margin-bottom:8px;'>Get in touch</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:13px;color:var(--tc-text-secondary);margin-bottom:12px;'>"
            "TraceCircle &mdash; Intelligent E-Waste Analysis &amp; Recovery<br>"
            "Email: tracecircle@example.com<br>"
            "GitHub: github.com/tracecircle"
            "</div>",
            unsafe_allow_html=True,
        )


def main():
    st.set_page_config(page_title="TraceCircle", page_icon="\u267b", layout="wide", initial_sidebar_state="expanded")
    inject_css()

    parts = load_parts()
    board_db = load_board_db()
    assumptions = load_assumptions()
    weights_available = check_component_weights()

    # ---------- Session state ----------
    if "page" not in st.session_state:
        st.session_state.page = "Home"
    if "analysis" not in st.session_state:
        st.session_state.analysis = None
    if "currency" not in st.session_state:
        st.session_state.currency = "USD"
    if "conversion_rate" not in st.session_state:
        st.session_state.conversion_rate = 83.0
    if "board_weight" not in st.session_state:
        st.session_state.board_weight = float(assumptions["board_weight_kg"])
    if "gold_ppm" not in st.session_state:
        st.session_state.gold_ppm = float(assumptions.get("gold_ppm", 40))
    if "gold_price_per_g" not in st.session_state:
        st.session_state.gold_price_per_g = float(assumptions.get("gold_price_per_g", 66.00))
    if "gold_recovery_rate" not in st.session_state:
        st.session_state.gold_recovery_rate = float(assumptions.get("gold_recovery_rate", 0.85))
    if "exclude_gold" not in st.session_state:
        st.session_state.exclude_gold = False

    # ---------- Sidebar ----------
    weight = render_sidebar(assumptions, weights_available)

    # ---------- Route ----------
    page = st.session_state.page

    if page == "Home":
        currency = st.session_state.currency
        rate = st.session_state.conversion_rate

        # Header
        render_header(currency, rate)

        # Row A: Upload strip
        upload_result = render_upload_row()

        # Handle new upload → run analysis
        if upload_result is not None and st.session_state.analysis is None:
            image = upload_result["image"]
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

            st.session_state.analysis = {
                "name": upload_result["name"],
                "size": upload_result["size"],
                "image": image,
                "annotated": annotated,
                "match": match,
                "valuation": valuation,
                "verdict": verdict,
                "summary": summary,
                "lines": lines,
                "raw_text": match.get("raw_text", ""),
            }
            st.rerun()

        analysis = st.session_state.get("analysis")

        # Rows B-E (only when analysis exists)
        if analysis is not None:
            # Row B
            render_results_row(analysis, currency, rate)

            # Row C
            render_cards_row(analysis, currency, rate, weights_available)

            # Assumptions expander (gold)
            with st.expander("Assumptions (gold recovery)", expanded=False):
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.session_state.gold_ppm = st.number_input(
                        "Gold ppm (mg/kg)", min_value=0.0, value=float(st.session_state.gold_ppm), step=1.0, format="%.1f")
                with col_b:
                    st.session_state.gold_price_per_g = st.number_input(
                        "Gold price (USD/g)", min_value=0.01, value=float(st.session_state.gold_price_per_g), step=0.01, format="%.2f")
                with col_c:
                    st.session_state.gold_recovery_rate = st.number_input(
                        "Gold recovery rate", min_value=0.0, max_value=1.0, value=float(st.session_state.gold_recovery_rate), step=0.05, format="%.2f")
                st.caption("Gold value = weight (kg) x ppm / 1000 x price per gram x recovery rate. Range shown at 70-95% recovery.")

            # Row D
            render_visual_evidence(analysis)

            # Row E
            render_component_row(analysis, weights_available)

            # Footer
            render_footer()

    elif page == "How It Works":
        render_how_it_works()
    elif page == "Impact":
        render_impact()
    elif page == "About":
        render_about()
    elif page == "Contact":
        render_contact()


if __name__ == "__main__":
    main()

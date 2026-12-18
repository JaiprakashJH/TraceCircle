import csv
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
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.45,
                                 marker=dict(colors=[
                                     "#176B50", "#38A77A", "#5CB89A", "#8CCFBD", "#BFE6D6", "#E8F4EE"
                                 ]))])
    fig.update_layout(template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      font=dict(family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
                                color="#182824", size=11),
                      margin=dict(t=10, b=10, l=10, r=10),
                      showlegend=True, height=250, legend=dict(font=dict(size=10), orientation="h", y=-0.15))
    fig.update_traces(textposition="inside", textinfo="label+percent", textfont=dict(size=10, color="#FFFFFF"),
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


def main():
    st.set_page_config(page_title="TraceCircle", page_icon="\u267b", layout="wide")
    inject_css()

    parts = load_parts()
    board_db = load_board_db()
    assumptions = load_assumptions()

    # ---------- Header ----------
    st.markdown(
        """
        <div class="tc-header">
            <div class="tc-brand-mark">TC</div>
            <div>
                <div class="tc-brand-text">TraceCircle</div>
                <div class="tc-brand-sub">Intelligent E-Waste Analysis &amp; Recovery</div>
            </div>
            <span class="tc-status-badge"><span class="tc-status-dot"></span> AI analysis ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- Introduction ----------
    st.markdown(
        """
        <div class="tc-intro">
            <h2>Give Electronic Waste a Second Life</h2>
            <p>
                Upload a photograph of a motherboard. TraceCircle reads the printed codes with OCR,
                matches the model against our parts database, and estimates indicative reuse and material
                recovery value &mdash; helping you decide between reuse, component harvesting, and recycling.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- Sidebar controls ----------
    with st.sidebar:
        st.markdown('<div class="tc-section-label">Image upload</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Motherboard photograph", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        st.markdown('<div class="tc-section-label">Assumed board weight (kg)</div>', unsafe_allow_html=True)
        weight = st.number_input("Board weight (kg)",
                                 min_value=0.05, max_value=5.0,
                                 value=float(assumptions["board_weight_kg"]),
                                 step=0.05, format="%.2f", label_visibility="collapsed")
        st.markdown('<hr class="tc-divider">', unsafe_allow_html=True)
        st.markdown('<div class="tc-section-label">Component model</div>', unsafe_allow_html=True)
        st.info(
            "No trained component-detection weights were found in the project. "
            "Automatic component identification is unavailable. Supported classes (from data.yaml):\n"
            + ", ".join(COMPONENT_CLASSES)
        )
        st.markdown('<hr class="tc-divider">', unsafe_allow_html=True)
        st.caption("TraceCircle \u2022 indicative estimates only")

    if uploaded is None:
        st.markdown(
            """
            <div class="tc-card" style="text-align:center; padding: 3rem 1rem;">
                <div style="font-size:2.6rem; margin-bottom:1rem;">\u267b</div>
                <div style="font-size:1.1rem; font-weight:700; color:var(--tc-text); margin-bottom:0.4rem;">Upload a motherboard image</div>
                <div style="color:var(--tc-text-secondary);">JPG, JPEG or PNG &bull; analysis runs on CPU</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not read the uploaded image. Please upload a valid JPG, JPEG or PNG file.")
        return

    # ---------- Run OCR + identification ----------
    with st.spinner("Analyzing image\u2026"):
        try:
            full_results, crop_results = run_ocr(image)
        except Exception as exc:
            st.error(f"OCR failed: {exc}")
            full_results, crop_results = [], []
        match = identify_motherboard(full_results + crop_results, parts, board_db)

    annotated = draw_boxes(image, full_results)

    # ---------- Image analysis section ----------
    st.markdown('<div class="tc-section-label">Image analysis</div>', unsafe_allow_html=True)
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.markdown('<div class="tc-image-frame">', unsafe_allow_html=True)
        st.subheader("Uploaded image")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with img_col2:
        st.markdown('<div class="tc-image-frame">', unsafe_allow_html=True)
        st.subheader("OCR text regions")
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="tc-divider">', unsafe_allow_html=True)

    # ---------- Motherboard identification ----------
    st.markdown('<div class="tc-section-label">Motherboard identification</div>', unsafe_allow_html=True)
    ident_col, spec_col = st.columns([1.3, 1])
    with ident_col:
        st.markdown('<div class="tc-card">', unsafe_allow_html=True)
        st.markdown('<div class="tc-card-title">Identification result</div>', unsafe_allow_html=True)
        st.markdown(f"**Status:** {match['status']}", unsafe_allow_html=False)
        if match["code"]:
            st.markdown(f"**Detected board code:** {match['code']}")
        st.markdown(f"**Match confidence:** {badge(match['confidence'])}", unsafe_allow_html=True)
        if match["raw_text"]:
            with st.expander("Detected OCR text"):
                st.write(match["raw_text"])
        if match["candidates"]:
            st.markdown("**Closest database matches:**")
            for c in match["candidates"]:
                price_txt = f"${c.get('price','')}" if c.get('price') else "\u2014"
                st.markdown(
                    f"- {c['name']} \u2014 score {c['score']:.2f} "
                    f"({c.get('socket','')}, {c.get('form_factor','')}, {price_txt})"
                )
        st.markdown('</div>', unsafe_allow_html=True)

    with spec_col:
        if match["record"]:
            rec = match["record"]
            spec_price = parse_price(rec.get("price"))
            st.markdown('<div class="tc-card">', unsafe_allow_html=True)
            st.markdown('<div class="tc-card-title">Specifications</div>', unsafe_allow_html=True)
            spec_a, spec_b = st.columns(2)
            spec_a.metric("Model", rec.get("name", "\u2014"))
            spec_b.metric("Market price", f"${spec_price:.2f}" if spec_price is not None else "\u2014")
            spec_a.metric("Socket", rec.get("socket", "\u2014"))
            spec_b.metric("Form factor", rec.get("form_factor", "\u2014"))
            spec_a.metric("Max memory", f"{rec.get('max_memory', '\u2014')} GB")
            spec_b.metric("Memory slots", rec.get("memory_slots", "\u2014"))
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="tc-card">', unsafe_allow_html=True)
            st.markdown('<div class="tc-card-title">Specifications</div>', unsafe_allow_html=True)
            st.info("No matching board record found in the database.")
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="tc-divider">', unsafe_allow_html=True)

    # ---------- Component analysis ----------
    st.markdown('<div class="tc-section-label">Component analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="tc-card">', unsafe_allow_html=True)
    st.warning(
        "Component detection unavailable: no trained weights found in the project. "
        "No component detections are shown (no fabrication). Add a trained model (e.g. .pt weights) "
        "pointing at datasets/pcb_components/data.yaml to enable automatic detection of: "
        + ", ".join(COMPONENT_CLASSES) + "."
    )
    st.markdown("**Supported component classes:** " + ", ".join(COMPONENT_CLASSES))
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="tc-divider">', unsafe_allow_html=True)

    # ---------- Economic valuation ----------
    st.markdown('<div class="tc-section-label">Economic recovery dashboard</div>', unsafe_allow_html=True)
    valuation = compute_valuation(match.get("record"), assumptions, weight)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="tc-metric positive">'
            f'<span class="tc-metric-label">Estimated reuse value</span>'
            f'<span class="tc-metric-value">${valuation["reuse_value"]:.2f}</span>'
            f'<span class="tc-metric-sub">indicative</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="tc-metric positive">'
            f'<span class="tc-metric-label">Material recovery value</span>'
            f'<span class="tc-metric-value">${valuation["material_value"]:.2f}</span>'
            f'<span class="tc-metric-sub">indicative</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="tc-metric cost">'
            f'<span class="tc-metric-label">Processing cost</span>'
            f'<span class="tc-metric-value">${valuation["processing_cost"]:.2f}</span>'
            f'<span class="tc-metric-sub">per board</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="tc-metric positive">'
            f'<span class="tc-metric-label">Net indicative recovery value</span>'
            f'<span class="tc-metric-value">${valuation["net_value"]:.2f}</span>'
            f'<span class="tc-metric-sub">reuse + materials - cost</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.caption(valuation["reuse_note"])

    chart = metal_chart(valuation["breakdown"])
    b_left, b_right = st.columns([1, 1])
    with b_left:
        st.markdown('<div class="tc-card">', unsafe_allow_html=True)
        st.markdown('<div class="tc-card-title">Material recovery breakdown</div>', unsafe_allow_html=True)
        for b in valuation["breakdown"]:
            if b["value"] > 0:
                st.markdown(
                    f'<div class="tc-breakdown-item">'
                    f'<div><div class="tc-metal-name">{b["metal"]}</div>'
                    f'<div class="tc-metal-meta">{b["note"]}</div></div>'
                    f'<div class="tc-metal-value">${b["value"]:.2f}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        st.markdown('</div>', unsafe_allow_html=True)
    with b_right:
        if chart:
            st.markdown('<div class="tc-card">', unsafe_allow_html=True)
            st.markdown('<div class="tc-card-title">Material value mix</div>', unsafe_allow_html=True)
            st.plotly_chart(chart, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="tc-divider">', unsafe_allow_html=True)

    # ---------- Recommendation ----------
    st.markdown('<div class="tc-section-label">Recommendation</div>', unsafe_allow_html=True)
    verdict, summary, lines = recommendation(match.get("record"), match, valuation)
    st.markdown(
        f"""
        <div class="tc-recommendation">
            <div class="tc-section-label">Suggested action</div>
            <h2>{verdict}</h2>
            <p>{summary}</p>
            <span class="tc-verdict-tag">{verdict}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Detailed reasoning"):
        for line in lines:
            st.write("\u2022 " + line)

    # ---------- Disclaimer ----------
    st.markdown(
        f"""
        <div class="tc-disclaimer">
            <b>Disclaimer:</b> All OCR-based identifications, component detections, metal quantities,
            prices and recovery values are indicative estimates and provisional assumptions, not measured
            data or a valuation quote. Do not confuse market purchase price with scrap or recovered-metal
            value. Verify with physical inspection and a certified recycler before any action.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

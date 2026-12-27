import io
import json
import os
import re
from datetime import datetime, timezone
from typing import List

import streamlit as st
from pydantic import BaseModel, Field
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Page Config & Minimal Modern Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Think Before Speak",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .app-header {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 1.1rem;
        margin-bottom: 1.5rem;
    }
    .app-title {
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #0F172A;
        margin: 0;
    }
    .app-sub {
        color: #475569;
        font-size: 0.96rem;
        margin: 0.35rem 0 0 0;
    }
    .synthesis-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0F766E;
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        margin: 1rem 0 1.25rem 0;
    }
    .synthesis-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #0F766E;
        margin-bottom: 0.35rem;
    }
    .panel-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    .meta-note {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.6rem;
    }
    .minimal-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
        color: #64748B;
        font-size: 0.85rem;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    div[data-testid="stDownloadButton"] > button {
        background: #0F766E;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    div[data-testid="stDownloadButton"] > button:hover {
        background: #115E59;
        color: #FFFFFF;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class WorldviewItem(BaseModel):
    perspective: str = Field(..., description="Name of the school of thought or viewpoint")
    core_logic: str = Field(..., description="Underlying reasoning supporting this viewpoint")
    strength: str = Field(..., description="Key evidence or practical merit")


class WorldviewList(BaseModel):
    worldviews: List[WorldviewItem]


class CriticalQuestionItem(BaseModel):
    target_view: str = Field(..., description="Which viewpoint or assumption is being challenged")
    question: str = Field(..., description="Sharp probing counter-question")
    blind_spot: str = Field(..., description="Hidden flaw or alternative lens to inspect")


class CriticalQuestionList(BaseModel):
    critical_questions: List[CriticalQuestionItem]


class SynthesisResult(BaseModel):
    truth_synthesis_title: str
    truth_synthesis_paragraph: str
    confidence_note: str


class PerspectiveReport(BaseModel):
    topic: str
    neutral_baseline: str
    worldviews: List[WorldviewItem]
    critical_questions: List[CriticalQuestionItem]
    truth_synthesis_title: str
    truth_synthesis_paragraph: str
    confidence_note: str
    mode: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:48] or "think-before-speak-report"


def _extract_json_block(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _get_gemini_api_key(user_key: str) -> str:
    if user_key and user_key.strip():
        return user_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def _normalize_model_name(model: str) -> str:
    cleaned = (model or "").strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned.split("/", 1)[1]
    return cleaned or "gemini-3.5-flash-lite"


# ---------------------------------------------------------------------------
# Multi-Agent Pipeline
# ---------------------------------------------------------------------------
def _run_demo_pipeline(topic: str, depth: str) -> PerspectiveReport:
    clean_topic = topic.strip()
    views = [
        WorldviewItem(
            perspective="Empirical & Systems Realists",
            core_logic="Prioritizes measurable outcomes, incentives, second-order effects, and historical baselines over rhetoric.",
            strength="Strongest at predicting operational bottlenecks and unintended consequences.",
        ),
        WorldviewItem(
            perspective="Ethical & Human-Centered Advocates",
            core_logic="Evaluates decisions by distribution of harm, fairness, autonomy, and long-term public trust.",
            strength="Surfaces equity blind spots that pure efficiency metrics often ignore.",
        ),
        WorldviewItem(
            perspective="Contrarian & Market/Evolutionary Skeptics",
            core_logic="Assumes institutions adapt slowly and that rigid consensus fails under regime shifts or tail risks.",
            strength="Useful for stress-testing fragile assumptions before committing capital.",
        ),
    ]
    if depth == "Deep Audit":
        views.append(
            WorldviewItem(
                perspective="Institutional & Governance Pragmatists",
                core_logic="Focuses on enforceability, auditability, regulatory friction, and real-world compliance costs.",
                strength="Bridges theoretical ideals with what teams can actually sustain.",
            )
        )

    questions = [
        CriticalQuestionItem(
            target_view="Neutral Baseline & Consensus",
            question=f"Which premise in the standard framing of '{clean_topic}' remains true only if incentives stay unchanged?",
            blind_spot="Conflating current averages with structural durability.",
        ),
        CriticalQuestionItem(
            target_view="Empirical & Systems Realists",
            question="What crucial qualitative factor cannot be captured by today's lagging KPIs?",
            blind_spot="Goodhart's law—optimizing a proxy while degrading the real objective.",
        ),
        CriticalQuestionItem(
            target_view="Ethical & Human-Centered Advocates",
            question="Who absorbs the transition cost if the recommended path takes twice as long as projected?",
            blind_spot="Asymmetric burden-sharing across stakeholders.",
        ),
    ]

    synthesis_paragraph = (
        f"Closest to truth on '{clean_topic}' is a conditional, evidence-gated position rather than a binary slogan: "
        "its durable value depends on whether measurable gains outpace hidden transition costs under adversarial incentives. "
        "Where data is verifiable, act incrementally with explicit falsification criteria; where values collide, separate "
        "non-negotiable guardrails from reversible experiments so conclusions update as new evidence arrives."
    )

    return PerspectiveReport(
        topic=clean_topic,
        neutral_baseline=(
            f"At a baseline level, '{clean_topic}' involves competing trade-offs between short-term performance, "
            "long-term resilience, and stakeholder constraints. No single metric resolves the debate without defining "
            "time horizon, scope, and risk tolerance."
        ),
        worldviews=views,
        critical_questions=questions,
        truth_synthesis_title=f"Conditional Synthesis: {clean_topic[:70]}",
        truth_synthesis_paragraph=synthesis_paragraph,
        confidence_note="Demo Mode — add GEMINI_API_KEY in Secrets or sidebar for live runs.",
        mode="Demo Mode",
    )


def _gemini_generate(client, model: str, system_instruction: str, prompt: str, schema_cls=None):
    from google.genai import types

    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": 0.35,
    }
    if schema_cls is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = schema_cls

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return (response.text or "").strip()


def run_multi_agent_pipeline(
    topic: str,
    api_key: str,
    model: str,
    depth: str,
    allow_demo_fallback: bool = True,
) -> PerspectiveReport:
    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Please enter a topic or question first.")

    resolved_key = _get_gemini_api_key(api_key)
    if not resolved_key:
        if allow_demo_fallback:
            return _run_demo_pipeline(clean_topic, depth)
        raise RuntimeError("GEMINI_API_KEY is missing.")

    active_model = _normalize_model_name(model)

    try:
        from google import genai

        client = genai.Client(api_key=resolved_key)
        view_count = "4 to 5" if depth == "Deep Audit" else "3 to 4"

        baseline_text = _gemini_generate(
            client=client,
            model=active_model,
            system_instruction=(
                "You are the Neutral Baseline Agent. Provide a concise, factual, bias-free baseline answer "
                "without taking sides or using loaded language."
            ),
            prompt=f"Topic/Question: {clean_topic}",
        )

        mapper_raw = _gemini_generate(
            client=client,
            model=active_model,
            system_instruction=(
                f"You are the Worldview Mapper Agent. Identify {view_count} distinct global perspectives on the topic, "
                "their underlying logic, and their strongest supporting evidence."
            ),
            prompt=f"Topic: {clean_topic}\nBaseline: {baseline_text}",
            schema_cls=WorldviewList,
        )
        mapper_data = _extract_json_block(mapper_raw)
        worldviews = [WorldviewItem(**item) for item in mapper_data.get("worldviews", [])]

        critic_raw = _gemini_generate(
            client=client,
            model=active_model,
            system_instruction=(
                "You are the Critical Inquiry Agent. Challenge the baseline and every mapped perspective with sharp "
                "counter-questions, hidden assumptions, and alternative lenses."
            ),
            prompt=(
                f"Topic: {clean_topic}\n"
                f"Baseline: {baseline_text}\n"
                f"Worldviews: {json.dumps([w.model_dump() for w in worldviews])}"
            ),
            schema_cls=CriticalQuestionList,
        )
        critic_data = _extract_json_block(critic_raw)
        questions = [CriticalQuestionItem(**item) for item in critic_data.get("critical_questions", [])]

        synth_raw = _gemini_generate(
            client=client,
            model=active_model,
            system_instruction=(
                "You are the Truth Synthesizer Agent. Weigh all perspectives, logic, and critical questions to produce "
                "the single closest-to-truth, nuanced synthesis as ONE cohesive English paragraph plus a concise title."
            ),
            prompt=(
                f"Topic: {clean_topic}\n"
                f"Baseline: {baseline_text}\n"
                f"Worldviews: {json.dumps([w.model_dump() for w in worldviews])}\n"
                f"Critical Questions: {json.dumps([q.model_dump() for q in questions])}"
            ),
            schema_cls=SynthesisResult,
        )
        synth_data = _extract_json_block(synth_raw)

        return PerspectiveReport(
            topic=clean_topic,
            neutral_baseline=baseline_text,
            worldviews=worldviews,
            critical_questions=questions,
            truth_synthesis_title=synth_data.get("truth_synthesis_title", f"Synthesis: {clean_topic[:60]}"),
            truth_synthesis_paragraph=synth_data.get("truth_synthesis_paragraph", baseline_text),
            confidence_note=synth_data.get("confidence_note", f"Live Gemini ({active_model})"),
            mode=f"Gemini ({active_model})",
        )
    except Exception as exc:
        if allow_demo_fallback:
            fallback = _run_demo_pipeline(clean_topic, depth)
            fallback.confidence_note = f"Fallback Demo Mode ({type(exc).__name__}: {exc})"
            fallback.mode = "Fallback Demo"
            return fallback
        raise


# ---------------------------------------------------------------------------
# PDF Generator
# ---------------------------------------------------------------------------
def build_pdf_bytes(report: PerspectiveReport, include_full_debate: bool = True) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title=report.truth_synthesis_title,
        author="Hammad Hafeez",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PFTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=23,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "PFMeta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    sec_style = ParagraphStyle(
        "PFSec",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0F766E"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "PFBody",
        parent=styles["Normal"],
        fontSize=10.2,
        leading=15,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=8,
    )

    story = [
        Paragraph("Think Before Speak — Truth Synthesizer Report", title_style),
        Paragraph(
            f"Mode: {report.mode} | Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            meta_style,
        ),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0F766E")),
        Spacer(1, 10),
        Paragraph(f"Topic: {report.topic}", styles["Heading3"]),
        Paragraph(report.truth_synthesis_title, sec_style),
    ]

    synth_table = Table(
        [[Paragraph(report.truth_synthesis_paragraph, body_style)]],
        colWidths=[7.06 * inch],
    )
    synth_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0FDFA")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#0F766E")),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(synth_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"Note: {report.confidence_note}", meta_style))

    if include_full_debate:
        story.append(Paragraph("1. Neutral Baseline", sec_style))
        story.append(Paragraph(report.neutral_baseline, body_style))

        story.append(Paragraph("2. Worldviews & Logic", sec_style))
        for w in report.worldviews:
            story.append(
                Paragraph(
                    f"<b>{w.perspective}:</b> {w.core_logic} <i>({w.strength})</i>",
                    body_style,
                )
            )

        story.append(Paragraph("3. Critical Questions", sec_style))
        for idx, q in enumerate(report.critical_questions, start=1):
            story.append(
                Paragraph(
                    f"<b>Q{idx} [{q.target_view}]:</b> {q.question} <i>(Blind spot: {q.blind_spot})</i>",
                    body_style,
                )
            )

    doc.build(story)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Sidebar (Essential Controls Only)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Settings")
    api_key_input = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Uses Secrets if blank",
    )
    model_name = st.selectbox(
        "Model",
        options=["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-pro"],
        index=0,
    )
    analysis_depth = st.radio(
        "Depth",
        options=["Standard (4 Agents)", "Deep Audit"],
        index=0,
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1 class="app-title">Think Before Speak</h1>
        <p class="app-sub">4-agent dialectical synthesis with critical inquiry and PDF export.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
topic = st.text_area(
    "Topic or question",
    value=st.session_state.get("topic_draft", "Should governments regulate open-weight AI models strictly?"),
    height=90,
    placeholder="Enter a question to analyze...",
)

col_run, col_pdf = st.columns([3, 1])
with col_run:
    run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

if run_clicked:
    with st.spinner("Running 4-agent analysis..."):
        try:
            report = run_multi_agent_pipeline(
                topic=topic,
                api_key=api_key_input,
                model=model_name,
                depth=analysis_depth,
                allow_demo_fallback=True,
            )
            st.session_state["latest_report"] = report.model_dump()
        except Exception as err:
            st.error(str(err))

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
if "latest_report" in st.session_state:
    report = PerspectiveReport(**st.session_state["latest_report"])

    with col_pdf:
        pdf_bytes = build_pdf_bytes(report, include_full_debate=True)
        st.download_button(
            label="Export PDF",
            data=pdf_bytes,
            file_name=f"{_safe_slug(report.topic)}-synthesis.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Worldviews", len(report.worldviews))
    c2.metric("Critiques", len(report.critical_questions))
    c3.metric("Mode", report.mode)

    st.markdown(
        f"""
        <div class="synthesis-card">
            <div class="synthesis-label">Truth Synthesis</div>
            <h3 style="margin:0 0 0.45rem 0;color:#0F172A;">{report.truth_synthesis_title}</h3>
            <p style="margin:0;line-height:1.65;color:#1E293B;">{report.truth_synthesis_paragraph}</p>
            <div class="meta-note">{report.confidence_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_base, tab_views, tab_critique, tab_json = st.tabs(
        ["Baseline", "Worldviews", "Critical Questions", "JSON"]
    )

    with tab_base:
        st.markdown(f'<div class="panel-card">{report.neutral_baseline}</div>', unsafe_allow_html=True)

    with tab_views:
        for w in report.worldviews:
            st.markdown(
                f"""
                <div class="panel-card">
                    <strong>{w.perspective}</strong>
                    <div style="margin-top:0.35rem;color:#334155;">{w.core_logic}</div>
                    <div class="meta-note">Strength: {w.strength}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_critique:
        for i, q in enumerate(report.critical_questions, start=1):
            st.markdown(
                f"""
                <div class="panel-card">
                    <div class="meta-note" style="margin:0 0 0.2rem 0;">Q{i} · {q.target_view}</div>
                    <strong>{q.question}</strong>
                    <div class="meta-note">Blind spot: {q.blind_spot}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_json:
        st.json(report.model_dump())

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="minimal-footer">
        <span>Hammad Hafeez</span>
        <a href="mailto:hammaddaula05@gmail.com">hammaddaula05@gmail.com</a>
    </div>
    """,
    unsafe_allow_html=True,
)

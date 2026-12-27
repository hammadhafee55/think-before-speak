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
    .reframe-hook {
        font-style: italic;
        color: #0F766E;
        margin: 0.25rem 0 0.35rem 0;
        font-size: 0.96rem;
    }
    .rtl-text {
        direction: rtl;
        text-align: right;
        unicode-bidi: isolate;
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
    perspective: str = Field(..., description="Distinct intellectual point of view or lens")
    core_logic: str = Field(..., description="Causal chain, incentives, and structural reasoning")
    strength: str = Field(..., description="Strongest evidence, boundary condition, or merit")


class WorldviewList(BaseModel):
    worldviews: List[WorldviewItem]


class CriticalQuestionItem(BaseModel):
    target_view: str = Field(..., description="Which viewpoint or premise is being reframed")
    reframe_hook: str = Field(
        ...,
        description="Thoughtful opening like 'Don't you think this could also be read...' or 'کیا یہ زاویہ بھی زیرِ غور نہیں آنا چاہیے...'",
    )
    question: str = Field(..., description="Sharp, high-level probing question testing causal assumptions")
    blind_spot: str = Field(..., description="Hidden premise, incentive distortion, or falsification test")


class CriticalQuestionList(BaseModel):
    critical_questions: List[CriticalQuestionItem]


class SynthesisResult(BaseModel):
    truth_synthesis_title: str
    truth_synthesis_paragraph: str
    confidence_note: str


class PerspectiveReport(BaseModel):
    topic: str
    language: str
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


def _escape_pdf_text(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _extract_json_block(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _get_gemini_api_key() -> str:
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


def _lang_directive(language: str) -> str:
    if language == "Urdu":
        return (
            "Write ALL output fields in natural, intellectually mature Urdu script (اردو). "
            "Keep phrasing thoughtful and reflective rather than robotic or textbook-heavy."
        )
    return (
        "Write ALL output fields in clear, sharp, intellectually mature English "
        "with natural dialectical nuance."
    )


# ---------------------------------------------------------------------------
# Multi-Agent Pipeline
# ---------------------------------------------------------------------------
def _run_demo_pipeline(topic: str, depth: str, language: str) -> PerspectiveReport:
    clean_topic = topic.strip()
    is_urdu = language == "Urdu"

    if is_urdu:
        views = [
            WorldviewItem(
                perspective="ساختی اور ترغیباتی زاویہ (Structural & Incentive Lens)",
                core_logic="یہ نقطہ نظر الفاظ کے بجائے دیکھتا ہے کہ نظام میں اصل انعام اور سزا کس عمل پر ملتی ہے۔",
                strength="طویل المدتی انحراف اور ادارہ جاتی دھوکے کو جلد پکڑ لیتا ہے۔",
            ),
            WorldviewItem(
                perspective="معرفتی تشکیک (Epistemic Humility)",
                core_logic="مانتا ہے کہ پیچیدہ مسائل میں اکثر ڈیٹا تاخیر سے آتا ہے اور ابتدائی یقین سب سے بڑا خطرہ ہوتا ہے۔",
                strength="جلد بازی کے فیصلوں اور غلط قطعیت کو روکتا ہے۔",
            ),
            WorldviewItem(
                perspective="تاریخی اور ارتقائی تناظر",
                core_logic="مشابہ ادوار کا موازنہ کر کے دکھاتا ہے کہ نئے دباؤ پرانے اداروں کو کیسے توڑتے یا ڈھالتے ہیں۔",
                strength="عارضی شور اور پائیدار تبدیلی میں فرق واضح کرتا ہے۔",
            ),
        ]
        if depth == "Deep Audit":
            views.append(
                WorldviewItem(
                    perspective="اخلاقی اور تقسیمِ بار کا زاویہ",
                    core_logic="پوچھتا ہے کہ فائدہ کس کے حصے میں جاتا ہے اور ناکامی کی قیمت کون چکاتا ہے۔",
                    strength="ظاہری اوسط کے پیچھے چھپی ناانصافی سامنے لاتا ہے۔",
                )
            )
        questions = [
            CriticalQuestionItem(
                target_view="بنیادی مفروضہ",
                reframe_hook="کیا یہ زاویہ بھی زیرِ غور نہیں آنا چاہیے کہ ہم مسئلے کی تعریف ہی شاید بہت تنگ کر رہے ہیں؟",
                question=f"'{clean_topic}' میں اگر محرکات بدل جائیں تو کون سا دعویٰ فوراً بے معنی ہو جائے گا؟",
                blind_spot="عارضی اوسط کو ساختی سچ سمجھ لینا؛ کون سا نیا ثبوت اس رائے کو بدلے گا؟",
            ),
            CriticalQuestionItem(
                target_view="ساختی اور ترغیباتی زاویہ",
                reframe_hook="تمہیں نہیں لگتا اس چیز کو اس طرح بھی سوچا جا سکتا ہے کہ اصل رکاوٹ علم نہیں بلکہ نفاذ کی قیمت ہے؟",
                question="جب لوگ ظاہری معیار کے مطابق خود کو ڈھال لیں تو دوسرے درجے کا نقصان کہاں ابھرے گا؟",
                blind_spot="گڈہارٹ کے اثر کو نظر انداز کرنا۔",
            ),
        ]
        baseline = (
            f"'{clean_topic}' کے پیچھے اصل کشمکش محض درست اور غلط کی نہیں، بلکہ رفتار، "
            "ذمہ داری اور غیر متوقع نتائج کے بوجھ کو بانٹنے کی ہے۔"
        )
        synthesis = (
            f"'{clean_topic}' پر سب سے پختہ نقطہ نظر مشروط اور شواہد پر مبنی ہے: "
            "مضبوط اصولوں کے اندر قابلِ الٹ تجربات کیے جائیں اور پہلے سے طے کیا جائے کہ کون سا ثبوت اس موقف کو غلط ثابت کرے گا۔"
        )
        title = f"مشروط فکری خلاصہ: {clean_topic[:60]}"
        note = "ڈیمو موڈ — لائیو تجزیے کے لیے Streamlit Secrets میں GEMINI_API_KEY شامل کریں۔"
    else:
        views = [
            WorldviewItem(
                perspective="Incentive & Second-Order Realists",
                core_logic="Traces who is rewarded, who absorbs tail risk, and how actors game metrics over time.",
                strength="Exposes structural failure modes that surface debates miss.",
            ),
            WorldviewItem(
                perspective="Epistemic & Bayesian Skeptics",
                core_logic="Treats high-conviction narratives as hypotheses until adversarial evidence survives.",
                strength="Prevents premature consensus under incomplete information.",
            ),
            WorldviewItem(
                perspective="Historical & Regime-Shift Lens",
                core_logic="Compares current assumptions against prior transitions where baselines broke down.",
                strength="Separates durable mechanics from cyclical noise.",
            ),
        ]
        if depth == "Deep Audit":
            views.append(
                WorldviewItem(
                    perspective="Distributional & Governance Lens",
                    core_logic="Examines enforceability, compliance friction, and asymmetric burden-sharing.",
                    strength="Grounds ideals in what institutions can actually sustain.",
                )
            )
        questions = [
            CriticalQuestionItem(
                target_view="Neutral Baseline",
                reframe_hook="Don't you think this could also be examined as a framing trap rather than a settled debate?",
                question=f"Which hidden premise in '{clean_topic}' only holds if incentives stay frozen?",
                blind_spot="Conflating short-term averages with structural durability; name the falsifying evidence.",
            ),
            CriticalQuestionItem(
                target_view="Incentive & Second-Order Realists",
                reframe_hook="Don't you think the sharper question is what happens once every actor optimizes for the rule?",
                question="Where does the second-order distortion accumulate before lagging indicators show it?",
                blind_spot="Goodhart dynamics and delayed feedback loops.",
            ),
        ]
        baseline = (
            f"Beneath '{clean_topic}' sits a deeper tension over incentives, time horizons, "
            "and who bears error costs when models meet reality."
        )
        synthesis = (
            f"The most intellectually honest view on '{clean_topic}' is conditional: separate non-negotiable "
            "guardrails from reversible experiments, track second-order incentives, and state upfront what evidence would overturn it."
        )
        title = f"Dialectical Synthesis: {clean_topic[:65]}"
        note = "Demo Mode — configure GEMINI_API_KEY in Streamlit Secrets for live runs."

    return PerspectiveReport(
        topic=clean_topic,
        language=language,
        neutral_baseline=baseline,
        worldviews=views,
        critical_questions=questions,
        truth_synthesis_title=title,
        truth_synthesis_paragraph=synthesis,
        confidence_note=note,
        mode="Demo Mode",
    )


def _gemini_generate(client, model: str, system_instruction: str, prompt: str, schema_cls=None):
    from google.genai import types

    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": 0.55,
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
    model: str,
    depth: str,
    language: str,
    allow_demo_fallback: bool = True,
) -> PerspectiveReport:
    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Please enter a topic or question first.")

    resolved_key = _get_gemini_api_key()
    if not resolved_key:
        if allow_demo_fallback:
            return _run_demo_pipeline(clean_topic, depth, language)
        raise RuntimeError("GEMINI_API_KEY is missing in Streamlit Secrets.")

    active_model = _normalize_model_name(model)
    lang_rule = _lang_directive(language)

    try:
        from google import genai

        client = genai.Client(api_key=resolved_key)
        view_count = "4 to 5" if depth == "Deep Audit" else "3 to 4"

        baseline_text = _gemini_generate(
            client=client,
            model=active_model,
            system_instruction=(
                "You are a sharp intellectual baseline analyst. Strip away slogans, expose the core "
                "philosophical or structural tension, and state what is genuinely contested. " + lang_rule
            ),
            prompt=f"Topic/Question: {clean_topic}",
        )

        mapper_raw = _gemini_generate(
            client=client,
            model=active_model,
            system_instruction=(
                f"You are a high-level intellectual POV council. Surface {view_count} genuinely distinct, "
                "non-obvious points of view (incentives, epistemology, historical trajectories, ethics). "
                "Explain each causal mechanism and where it holds strongest. " + lang_rule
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
                "You are a master dialectical critic. Do not ask shallow checklist questions. "
                "For each POV, craft a reflective reframe_hook ('Don't you think this could also be examined...' "
                "or in Urdu 'کیا یہ زاویہ بھی زیرِ غور نہیں آنا چاہیے…'), a probing second-order question, "
                "and a blind spot / falsification condition. " + lang_rule
            ),
            prompt=(
                f"Topic: {clean_topic}\n"
                f"Baseline: {baseline_text}\n"
                f"Points of View: {json.dumps([w.model_dump() for w in worldviews], ensure_ascii=False)}"
            ),
            schema_cls=CriticalQuestionList,
        )
        critic_data = _extract_json_block(critic_raw)
        questions = [CriticalQuestionItem(**item) for item in critic_data.get("critical_questions", [])]

        synth_raw = _gemini_generate(
            client=client,
            model=active_model,
            system_instruction=(
                "You are a Truth Synthesizer with PhD-level clarity. Weigh competing POVs and reframes to "
                "articulate the most intellectually honest point of view closest to truth in one cohesive "
                "paragraph plus a concise title, including boundary conditions and falsification triggers. " + lang_rule
            ),
            prompt=(
                f"Topic: {clean_topic}\n"
                f"Baseline: {baseline_text}\n"
                f"Points of View: {json.dumps([w.model_dump() for w in worldviews], ensure_ascii=False)}\n"
                f"Critiques: {json.dumps([q.model_dump() for q in questions], ensure_ascii=False)}"
            ),
            schema_cls=SynthesisResult,
        )
        synth_data = _extract_json_block(synth_raw)

        return PerspectiveReport(
            topic=clean_topic,
            language=language,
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
            fallback = _run_demo_pipeline(clean_topic, depth, language)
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
            f"Language: {report.language} | Mode: {report.mode} | "
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            meta_style,
        ),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0F766E")),
        Spacer(1, 10),
        Paragraph(f"Topic: {_escape_pdf_text(report.topic)}", styles["Heading3"]),
        Paragraph(_escape_pdf_text(report.truth_synthesis_title), sec_style),
    ]

    synth_table = Table(
        [[Paragraph(_escape_pdf_text(report.truth_synthesis_paragraph), body_style)]],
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
    story.append(Paragraph(f"Note: {_escape_pdf_text(report.confidence_note)}", meta_style))

    if include_full_debate:
        story.append(Paragraph("1. Neutral Baseline", sec_style))
        story.append(Paragraph(_escape_pdf_text(report.neutral_baseline), body_style))

        story.append(Paragraph("2. Points of View", sec_style))
        for w in report.worldviews:
            story.append(
                Paragraph(
                    f"<b>{_escape_pdf_text(w.perspective)}:</b> {_escape_pdf_text(w.core_logic)} "
                    f"<i>({_escape_pdf_text(w.strength)})</i>",
                    body_style,
                )
            )

        story.append(Paragraph("3. Critical Questions", sec_style))
        for idx, q in enumerate(report.critical_questions, start=1):
            story.append(
                Paragraph(
                    f"<b>Q{idx} [{_escape_pdf_text(q.target_view)}]:</b> "
                    f"<i>{_escape_pdf_text(q.reframe_hook)}</i> "
                    f"{_escape_pdf_text(q.question)} "
                    f"<i>(Blind spot: {_escape_pdf_text(q.blind_spot)})</i>",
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
    language = st.selectbox(
        "Language",
        options=["English", "Urdu"],
        index=0,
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
        <p class="app-sub">Deep multi-agent POV synthesis with critical inquiry in English or Urdu.</p>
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
    with st.spinner("Running deep multi-agent analysis..."):
        try:
            report = run_multi_agent_pipeline(
                topic=topic,
                model=model_name,
                depth=analysis_depth,
                language=language,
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
    rtl_class = " rtl-text" if report.language == "Urdu" else ""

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
    c1.metric("POVs", len(report.worldviews))
    c2.metric("Critiques", len(report.critical_questions))
    c3.metric("Mode", report.mode)

    st.markdown(
        f"""
        <div class="synthesis-card{rtl_class}">
            <div class="synthesis-label">Truth Synthesis</div>
            <h3 style="margin:0 0 0.45rem 0;color:#0F172A;">{report.truth_synthesis_title}</h3>
            <p style="margin:0;line-height:1.75;color:#1E293B;">{report.truth_synthesis_paragraph}</p>
            <div class="meta-note">{report.confidence_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_base, tab_views, tab_critique = st.tabs(
        ["Baseline", "Points of View", "Critical Questions"]
    )

    with tab_base:
        st.markdown(
            f'<div class="panel-card{rtl_class}">{report.neutral_baseline}</div>',
            unsafe_allow_html=True,
        )

    with tab_views:
        for w in report.worldviews:
            st.markdown(
                f"""
                <div class="panel-card{rtl_class}">
                    <strong>{w.perspective}</strong>
                    <div style="margin-top:0.35rem;color:#334155;">{w.core_logic}</div>
                    <div class="meta-note">{w.strength}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_critique:
        for i, q in enumerate(report.critical_questions, start=1):
            st.markdown(
                f"""
                <div class="panel-card{rtl_class}">
                    <div class="meta-note" style="margin:0 0 0.2rem 0;">Q{i} · {q.target_view}</div>
                    <div class="reframe-hook">{q.reframe_hook}</div>
                    <strong>{q.question}</strong>
                    <div class="meta-note">{q.blind_spot}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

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

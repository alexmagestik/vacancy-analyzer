"""Streamlit-компоненты: оформление и отчёт по вакансии."""

from __future__ import annotations

import html

import streamlit as st

from .models import AnalysisRecord
from .report import (
    RECOMMENDATION_LABELS,
    SENIORITY_LABELS,
    WORK_FORMAT_LABELS,
    confidence_label,
    format_salary,
    record_to_markdown,
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }
    .va-hero {
        background: linear-gradient(120deg, rgba(37,99,235,.12), rgba(16,185,129,.10));
        border: 1px solid rgba(37,99,235,.18);
        border-radius: 18px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .va-hero h1 { margin: 0 0 .2rem 0; font-size: 1.55rem; }
    .va-hero p { margin: 0; opacity: .78; }
    .va-badge {
        display: inline-block;
        padding: .28rem .75rem;
        border-radius: 999px;
        font-size: .85rem;
        font-weight: 600;
        border: 1px solid transparent;
    }
    .va-apply { background: rgba(22,163,74,.13); color: #15803d; border-color: rgba(22,163,74,.3); }
    .va-consider { background: rgba(217,119,6,.13); color: #b45309; border-color: rgba(217,119,6,.3); }
    .va-skip { background: rgba(220,38,38,.12); color: #b91c1c; border-color: rgba(220,38,38,.3); }
    .va-salary {
        background: rgba(16,185,129,.09);
        border: 1px solid rgba(16,185,129,.25);
        border-radius: 14px;
        padding: .8rem 1rem;
        margin: .4rem 0 .9rem 0;
    }
    .va-salary-label { display:block; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; opacity:.7; }
    .va-salary-value { display:block; font-size:1.35rem; font-weight:700; margin-top:.15rem; }
    .va-score-card {
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 14px;
        padding: .75rem .85rem;
        background: rgba(128,128,128,.045);
        min-height: 110px;
    }
    .va-score-label { font-size:.78rem; opacity:.75; text-transform:uppercase; letter-spacing:.04em; }
    .va-score-value { font-size:1.55rem; font-weight:750; line-height:1.2; margin-top:.15rem; }
    .va-score-value span { font-size:.85rem; font-weight:500; opacity:.6; }
    .va-score-bar { height:5px; border-radius:99px; background:rgba(128,128,128,.18); margin:.45rem 0 .35rem 0; overflow:hidden; }
    .va-score-bar > div { height:100%; border-radius:99px; }
    .va-score-hint { font-size:.74rem; opacity:.7; line-height:1.25; }
    .va-skill {
        display:inline-block; padding:.2rem .55rem; margin:.15rem .25rem .15rem 0;
        border-radius:8px; background:rgba(37,99,235,.10);
        border:1px solid rgba(37,99,235,.20); font-size:.82rem;
    }
    .va-redflags {
        border-left: 4px solid #dc2626;
        background: rgba(220,38,38,.07);
        border-radius: 8px;
        padding: .7rem .9rem;
        margin: .3rem 0 .8rem 0;
    }
    .va-redflags ul { margin:.25rem 0 0 1rem; padding:0; }
    .va-redflags li { margin:.15rem 0; }
    .va-meta { font-size:.78rem; opacity:.62; }
    div[data-testid="stMetricValue"] { font-size:1.5rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        """
        <div class="va-hero">
            <h1>💼 Анализатор вакансий</h1>
            <p>Вставьте описание или загрузите файл — LangChain и OpenAI разберут требования,
            зарплату, риски и дадут рекомендацию.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _score_color(value: int) -> str:
    if value >= 70:
        return "#16a34a"
    if value >= 40:
        return "#d97706"
    return "#dc2626"


def _score_card(label: str, value: int, hint: str) -> None:
    color = _score_color(value)
    st.markdown(
        f"""
        <div class="va-score-card">
            <div class="va-score-label">{html.escape(label)}</div>
            <div class="va-score-value" style="color:{color}">{value}<span>/100</span></div>
            <div class="va-score-bar"><div style="width:{max(0, min(100, value))}%;background:{color}"></div></div>
            <div class="va-score-hint">{html.escape(hint)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_list(items: list[str], empty: str = "Не указано") -> None:
    if not items:
        st.caption(empty)
        return
    for item in items:
        st.markdown(f"- {item}")


def _render_skills(items: list[str]) -> None:
    if not items:
        st.caption("Не указано")
        return
    badges = "".join(
        f'<span class="va-skill">{html.escape(item)}</span>' for item in items
    )
    st.markdown(badges, unsafe_allow_html=True)


def _render_red_flags(items: list[str]) -> None:
    if not items:
        st.success("Явных тревожных сигналов не найдено.")
        return
    rows = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    st.markdown(f'<div class="va-redflags"><strong>⚠️ На что обратить внимание</strong><ul>{rows}</ul></div>', unsafe_allow_html=True)


def render_report(record: AnalysisRecord, *, key_prefix: str = "current") -> None:
    analysis = record.analysis
    recommendation = analysis.recommendation
    badge_class = f"va-{recommendation}" if recommendation in {"apply", "consider", "skip"} else "va-consider"
    badge_text = RECOMMENDATION_LABELS.get(recommendation, recommendation)

    st.markdown(f"### {html.escape(analysis.title)}")

    details = [
        analysis.company or "Компания не указана",
        analysis.location or "Локация не указана",
        WORK_FORMAT_LABELS.get(analysis.work_format, analysis.work_format),
        SENIORITY_LABELS.get(analysis.seniority, analysis.seniority),
    ]
    if analysis.employment_type:
        details.append(analysis.employment_type)
    st.caption(" · ".join(details))

    st.markdown(
        f'<span class="va-badge {badge_class}">{html.escape(badge_text)}</span>'
        f'&nbsp;&nbsp;<span class="va-meta">Уверенность модели: '
        f"{analysis.confidence:.0%} ({confidence_label(analysis.confidence)})</span>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="va-salary"><span class="va-salary-label">Зарплата</span>'
        f'<span class="va-salary-value">{html.escape(format_salary(analysis.salary))}</span></div>',
        unsafe_allow_html=True,
    )

    has_match = bool(analysis.match_score or analysis.match_summary)
    columns = st.columns(4 if has_match else 3)
    with columns[0]:
        _score_card(
            "Привлекательность",
            analysis.attractiveness_score,
            "Зарплата, условия и конкретность вакансии",
        )
    with columns[1]:
        _score_card(
            "Ясность требований",
            analysis.requirements_clarity_score,
            "Насколько однозначно описан профиль",
        )
    with columns[2]:
        _score_card(
            "Сложность",
            analysis.difficulty_score,
            "Чем выше, тем больше требований",
        )
    if has_match:
        with columns[3]:
            _score_card(
                "Соответствие профилю",
                analysis.match_score,
                analysis.match_summary or "Оценка по переданному профилю",
            )

    st.markdown("#### 📋 Краткое содержание")
    st.write(analysis.summary)

    st.markdown("#### 🎯 Требования")
    must_col, nice_col = st.columns(2)
    with must_col:
        st.markdown("**✅ Обязательные**")
        _render_list(analysis.must_have)
    with nice_col:
        st.markdown("**➕ Желательные**")
        _render_list(analysis.nice_to_have)

    resp_col, skills_col = st.columns(2)
    with resp_col:
        st.markdown("#### 🛠 Обязанности")
        _render_list(analysis.responsibilities)
    with skills_col:
        st.markdown("#### 🧰 Ключевые навыки")
        _render_skills(analysis.key_skills)

    st.markdown("#### 🎁 Условия и бонусы")
    _render_list(analysis.benefits, "Условия не описаны")
    st.markdown("#### 🚩 Риски")
    _render_red_flags(analysis.red_flags)

    st.markdown("#### ❓ Вопросы работодателю")
    if analysis.questions_to_ask:
        for index, question in enumerate(analysis.questions_to_ask, 1):
            st.markdown(f"{index}. {question}")
    else:
        st.caption("Вопросы не сформированы")

    with st.expander("🧠 Обоснование модели"):
        st.write(analysis.reasoning or "Обоснование не приведено.")

    with st.expander("🔗 LangChain-пайплайн"):
        st.caption(
            f"LLM-вызовов: {record.llm_calls} · шагов: {len(record.stages)}"
        )
        if record.stages:
            for index, stage in enumerate(record.stages, 1):
                st.markdown(f"{index}. {stage}")
        else:
            st.caption("Данные о шагах пайплайна не сохранены.")
        if record.review_summary:
            st.markdown(f"**Итог LLM-ревью:** {record.review_summary}")
        if record.review_issues:
            st.caption(
                f"Замечаний ревью: {record.review_issues} · "
                f"уверенность ревью: {record.review_confidence:.0%}"
            )

    with st.expander(
        f"🛡 Проверка данных — {len(record.warnings)} замечаний"
        if record.warnings
        else "🛡 Проверка данных — замечаний нет"
    ):
        st.caption(
            "Проверены Pydantic-схема, диапазоны оценок, формат зарплаты, "
            "дубликаты и согласованность рекомендации."
        )
        if record.warnings:
            for warning in record.warnings:
                st.markdown(f"- {warning}")
        else:
            st.success("Все автоматические проверки пройдены.")

    st.markdown("---")
    download_col, meta_col = st.columns([2, 3], vertical_alignment="center")
    with download_col:
        col_json, col_md = st.columns(2)
        with col_json:
            st.download_button(
                "⬇️ JSON",
                data=record.model_dump_json(indent=2).encode("utf-8"),
                file_name=f"vacancy_{record.id}.json",
                mime="application/json",
                use_container_width=True,
                key=f"{key_prefix}_download_json",
            )
        with col_md:
            st.download_button(
                "⬇️ Markdown",
                data=record_to_markdown(record).encode("utf-8"),
                file_name=f"vacancy_{record.id}.md",
                mime="text/markdown",
                use_container_width=True,
                key=f"{key_prefix}_download_md",
            )
    with meta_col:
        st.markdown(
            f'<div class="va-meta">ID {record.id} · {record.created_at} · '
            f"{html.escape(record.model)} · {record.duration_sec} с · "
            f"LLM-вызовов: {record.llm_calls} · "
            f"токены {record.prompt_tokens} + {record.completion_tokens} · "
            f"повторный проход: {'да' if record.repaired else 'нет'}</div>",
            unsafe_allow_html=True,
        )

    with st.expander("📄 Исходный текст вакансии"):
        st.text_area(
            "Исходный текст",
            value=record.source_text,
            height=320,
            disabled=True,
            label_visibility="collapsed",
            key=f"{key_prefix}_source_text",
        )

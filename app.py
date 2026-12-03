"""Streamlit-интерфейс анализатора вакансий."""

from __future__ import annotations

import streamlit as st

from vacancy_analyzer.analyzer import AnalysisError, VacancyAnalyzer
from vacancy_analyzer.config import Settings, get_settings
from vacancy_analyzer.extractors import (
    InputValidationError,
    extract_from_file,
    validate_vacancy_text,
)
from vacancy_analyzer.models import AnalysisRecord
from vacancy_analyzer.report import RECOMMENDATION_LABELS
from vacancy_analyzer.samples import SAMPLE_PROFILE, SAMPLE_VACANCY
from vacancy_analyzer.storage import (
    StorageError,
    count_records,
    delete_record,
    ensure_db,
    list_records,
    save_record,
)
from vacancy_analyzer.ui import inject_css, render_hero, render_report

st.set_page_config(
    page_title="Анализатор вакансий",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

@st.cache_resource(show_spinner=False)
def _get_analyzer(settings: Settings) -> VacancyAnalyzer:
    return VacancyAnalyzer(settings)


def _format_history_label(record: AnalysisRecord) -> str:
    created = record.created_at.replace("T", " ")[:16]
    company = record.analysis.company or "—"
    recommendation = RECOMMENDATION_LABELS.get(
        record.analysis.recommendation, record.analysis.recommendation
    )
    return (
        f"{created} · {record.analysis.title} · {company} · "
        f"{record.analysis.attractiveness_score}/100 · {recommendation}"
    )


def _render_sidebar(settings: Settings) -> None:
    with st.sidebar:
        st.markdown("### ⚙️ Настройки")
        if settings.api_key_configured:
            st.success("Ключ OpenAI найден")
        else:
            st.error("OPENAI_API_KEY не задан")

        st.markdown(f"**Модель:** `{settings.openai_model}`")
        if settings.openai_base_url:
            st.caption(f"Base URL: `{settings.openai_base_url}`")
        st.caption(f"Температура: {settings.temperature}")

        st.divider()
        st.markdown("**Ограничения ввода**")
        st.caption(f"Текст: {settings.min_input_chars:,}–{settings.max_input_chars:,} символов")
        st.caption(f"Файл: до {settings.max_file_size_mb} МБ (.txt, .md, .pdf, .docx)")

        st.divider()
        st.markdown("**Хранилище**")
        try:
            total = count_records(settings)
            st.caption(f"SQLite: `{settings.db_path}`")
            st.caption(f"Сохранено анализов: {total}")
        except StorageError as exc:
            st.caption(f"Хранилище недоступно: {exc}")

        st.divider()
        st.caption(
            "🔒 Текст вакансии и необязательный профиль отправляются в OpenAI. "
            "История хранится локально в SQLite."
        )


def _render_analyze_tab(settings: Settings) -> None:
    st.markdown("#### Входные данные")
    mode = st.radio(
        "Источник вакансии",
        ["📝 Вставить текст", "📎 Загрузить файл"],
        horizontal=True,
        label_visibility="collapsed",
    )

    source_type = "text"
    source_name = "Вставленный текст"
    vacancy_text = ""
    uploaded = None

    if mode == "📝 Вставить текст":
        heading_left, heading_right = st.columns([4, 1], vertical_alignment="center")
        with heading_left:
            st.markdown("**Текст вакансии**")
        with heading_right:
            if st.button("Вставить пример", use_container_width=True, key="fill_sample"):
                st.session_state["vacancy_text_input"] = SAMPLE_VACANCY
                st.rerun()

        vacancy_text = st.text_area(
            "Текст вакансии",
            height=330,
            placeholder=(
                "Вставьте полное описание вакансии: должность, компанию, обязанности, "
                "требования, условия и зарплату…"
            ),
            key="vacancy_text_input",
            label_visibility="collapsed",
        )
        st.caption(f"{len(vacancy_text):,} символов")
    else:
        uploaded = st.file_uploader(
            "Файл с описанием вакансии",
            type=["txt", "md", "pdf", "docx"],
            accept_multiple_files=False,
            help="Поддерживаются текстовые файлы, PDF с текстовым слоем и DOCX.",
        )
        st.caption("Если PDF — это скан без текстового слоя, сначала распознайте его через OCR.")

    with st.expander("👤 Профиль кандидата (необязательно)"):
        profile_left, profile_right = st.columns([4, 1], vertical_alignment="center")
        with profile_left:
            st.caption(
                "Если заполнить профиль, в отчёте появится оценка соответствия match_score."
            )
        with profile_right:
            if st.button("Вставить пример", use_container_width=True, key="fill_profile"):
                st.session_state["candidate_profile_input"] = SAMPLE_PROFILE
                st.rerun()
        candidate_profile = st.text_area(
            "Профиль кандидата",
            height=170,
            placeholder="Опыт, стек, ключевые проекты, ожидания по формату работы…",
            key="candidate_profile_input",
            label_visibility="collapsed",
        )
        st.caption(
            f"{len(candidate_profile):,} / {settings.max_profile_chars:,} символов"
        )

    analyze_clicked = st.button(
        "🚀 Анализировать вакансию",
        type="primary",
        use_container_width=True,
        key="analyze_button",
    )

    if analyze_clicked:
        st.session_state.pop("last_record", None)

        if not settings.api_key_configured:
            st.error("Не задан OPENAI_API_KEY. Добавьте ключ в .env и перезапустите приложение.")
            return
        if len(candidate_profile) > settings.max_profile_chars:
            st.error(
                f"Профиль кандидата слишком длинный: {len(candidate_profile):,} символов. "
                f"Максимум — {settings.max_profile_chars:,}."
            )
            return

        record: AnalysisRecord | None = None
        saved = False

        with st.status("Анализируем вакансию…", expanded=True) as status:
            try:
                st.write("1/6 · Проверка входных данных…")
                if mode == "📎 Загрузить файл":
                    if uploaded is None:
                        raise InputValidationError("Файл не выбран. Загрузите описание вакансии.")
                    if len(candidate_profile) > settings.max_profile_chars:
                        raise InputValidationError("Профиль кандидата слишком длинный.")

                st.write("2/6 · Извлечение текста…")
                if mode == "📎 Загрузить файл":
                    assert uploaded is not None
                    extracted = extract_from_file(uploaded.name, uploaded.getvalue(), settings)
                    text = extracted.text
                    source_type = "file"
                    source_name = extracted.source_name
                    st.write(
                        f"Файл «{extracted.source_name}»: {len(text):,} символов"
                        + (f", {extracted.details}" if extracted.details else "")
                    )
                else:
                    text = validate_vacancy_text(vacancy_text, settings)
                    st.write(f"Текст проверен: {len(text):,} символов")

                st.write(
                    "3/6 · LangChain pipeline: факты + оценка → LLM-ревью → "
                    f"исправление при необходимости ({settings.openai_model})…"
                )
                run = _get_analyzer(settings).analyze(
                    text, candidate_profile.strip()
                )

                st.write(
                    f"4/6 · Валидация структуры: {len(run.warnings)} замечаний, "
                    f"LLM-вызовов: {run.llm_calls}…"
                )
                record = AnalysisRecord(
                    model=settings.openai_model,
                    source_type=source_type,
                    source_name=source_name,
                    duration_sec=run.duration_sec,
                    prompt_tokens=run.prompt_tokens,
                    completion_tokens=run.completion_tokens,
                    repaired=run.repaired,
                    warnings=run.warnings,
                    stages=run.stages,
                    review_summary=run.review_summary,
                    review_issues=run.review_issues,
                    review_confidence=run.review_confidence,
                    llm_calls=run.llm_calls,
                    analysis=run.analysis,
                    source_text=text,
                )

                st.write("5/6 · Сохранение результата…")
                try:
                    save_record(record, settings)
                    saved = True
                    st.write(f"Сохранено в SQLite · ID {record.id}")
                except StorageError as exc:
                    st.warning(f"Не удалось сохранить анализ: {exc}")

                st.write("6/6 · Формирование отчёта…")
                status.update(label="Анализ готов", state="complete", expanded=False)
            except (InputValidationError, AnalysisError) as exc:
                status.update(label="Ошибка анализа", state="error", expanded=True)
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001  # pragma: no cover - защита UI
                status.update(label="Непредвиденная ошибка", state="error", expanded=True)
                st.error(f"Непредвиденная ошибка: {exc}")

        if record is not None:
            st.session_state["last_record"] = record
            if saved:
                st.success(f"Готово. Анализ сохранён в историю · ID {record.id}")
            else:
                st.warning("Готово, но результат не сохранён в историю.")

    record = st.session_state.get("last_record")
    if record is not None:
        st.divider()
        render_report(record, key_prefix=f"current_{record.id}")
    else:
        _render_onboarding()


def _render_onboarding() -> None:
    st.divider()
    left, middle, right = st.columns(3)
    with left:
        st.markdown("#### 1. Добавьте вакансию")
        st.caption("Вставьте текст или загрузите .txt, .md, .pdf, .docx.")
    with middle:
        st.markdown("#### 2. Получите разбор")
        st.caption("Требования, зарплата, риски, оценки и рекомендация от LLM.")
    with right:
        st.markdown("#### 3. Сохраните отчёт")
        st.caption("Результат попадёт в историю; JSON и Markdown можно скачать.")


def _render_history_tab(settings: Settings) -> None:
    try:
        records = list_records(settings, limit=200)
    except StorageError as exc:
        st.error(f"Не удалось загрузить историю: {exc}")
        return

    flash = st.session_state.pop("history_flash", None)
    if flash:
        st.success(flash)

    if not records:
        st.info(
            "История пока пуста. Проанализируйте первую вакансию на вкладке «Анализ» — "
            "результат сохранится автоматически."
        )
        return

    st.caption(f"Сохранённых анализов: {len(records)}")
    query = st.text_input(
        "Поиск по названию или компании",
        placeholder="Например, Python или DataFlow",
        key="history_search",
    ).strip().casefold()

    filtered = [
        record
        for record in records
        if not query
        or query in record.analysis.title.casefold()
        or query in record.analysis.company.casefold()
    ]

    if not filtered:
        st.warning("По запросу ничего не найдено.")
        return

    ids = [record.id for record in filtered]
    by_id = {record.id: record for record in filtered}
    if st.session_state.get("history_select") not in ids:
        st.session_state["history_select"] = ids[0]
    selected_id = st.selectbox(
        "Выберите анализ",
        options=ids,
        format_func=lambda record_id: _format_history_label(by_id[record_id]),
        key="history_select",
    )
    record = by_id[selected_id]

    st.divider()
    render_report(record, key_prefix=f"history_{record.id}")
    st.divider()

    with st.expander("🗑 Удалить эту запись"):
        confirmed = st.checkbox(
            "Подтверждаю удаление — восстановить запись будет нельзя",
            key=f"confirm_delete_{record.id}",
        )
        if st.button(
            "Удалить запись",
            disabled=not confirmed,
            key=f"delete_{record.id}",
        ):
            try:
                delete_record(record.id, settings)
            except StorageError as exc:
                st.error(f"Не удалось удалить запись: {exc}")
            else:
                st.session_state["history_flash"] = "Запись удалена."
                st.rerun()


def _render_about_tab(settings: Settings) -> None:
    st.markdown(
        """
### Как это работает

Приложение построено на **LangChain** и **OpenAI** (модель задаётся в `.env`).

```
Ввод текста / файла
      ↓
extractors.py  — извлечение .txt/.md/.pdf/.docx + проверка размера и кодировки
      ↓
LangChain LCEL pipeline:
  prepare
    ├── facts_chain ────────┐
    └── assessment_chain ───┤ параллельно
                            ↓
  merge + нормализация
    ↓
  rescue (RunnableBranch, если парсинг не удался)
    ↓
  LLM-ревью (QualityReview)
    ↓
  repair (RunnableBranch, если есть замечания)
    ↓
  финальная валидация
      ↓
SQLite (data/analyses.db) + JSON/Markdown-экспорт
      ↓
Streamlit-отчёт
```

**Структурированный ответ.** Модель не пишет свободный текст: каждая цепочка
возвращает Pydantic-объект — `VacancyFacts`, `VacancyAssessment`, `QualityReview`
и итоговую `VacancyAnalysis`.

**LLM-ревью.** Отдельная цепочка проверяет, что факты и суммы есть в тексте,
нет выдуманных технологий и льгот, а оценки не противоречат рекомендации.
При существенных проблемах `RunnableBranch` запускает repair-цепочку.

**Детерминированная проверка.** После LLM приложение:
- валидирует типы и обязательные поля через Pydantic;
- ограничивает оценки диапазоном 0–100;
- проверяет, что нижняя граница зарплаты не больше верхней;
- сверяет суммы зарплаты с исходным текстом;
- убирает дубликаты и пересечения must_have / nice_to_have;
- проверяет согласованность рекомендации и оценок;
- при сбое структурированного ответа запускает rescue-цепочку.

Все замечания и шаги пайплайна видны в отчёте, поэтому результат не выглядит
«магическим» — видно, что именно проверила система.
        """
    )

    st.markdown("#### Настройки окружения")
    st.table(
        [
            {"Переменная": "OPENAI_API_KEY", "Обязательно": "да", "Назначение": "API-ключ OpenAI"},
            {"Переменная": "OPENAI_MODEL", "Обязательно": "да", "Назначение": "Модель, например gpt-4o-mini"},
            {"Переменная": "OPENAI_BASE_URL", "Обязательно": "нет", "Назначение": "Совместимый endpoint"},
            {"Переменная": "OPENAI_TEMPERATURE", "Обязательно": "нет", "Назначение": "Температура, по умолчанию 0.1"},
            {"Переменная": "MAX_INPUT_CHARS", "Обязательно": "нет", "Назначение": "Лимит текста, по умолчанию 50 000"},
            {"Переменная": "MAX_FILE_SIZE_MB", "Обязательно": "нет", "Назначение": "Лимит файла, по умолчанию 10 МБ"},
            {"Переменная": "MAX_PROFILE_CHARS", "Обязательно": "нет", "Назначение": "Лимит профиля, по умолчанию 20 000"},
            {"Переменная": "DATA_DIR", "Обязательно": "нет", "Назначение": "Папка для SQLite, по умолчанию data/"},
        ]
    )

    st.markdown("#### Ограничения")
    st.markdown(
        """
- Приложение анализирует **вакансию**, а не проверяет резюме на правдивость.
- PDF должен иметь текстовый слой: сканы без OCR не поддерживаются.
- LLM может ошибаться; автоматические проверки снижают риск, но финальное решение — за человеком.
- История и исходные тексты хранятся локально в `data/analyses.db` и не отправляются никуда, кроме OpenAI.
        """
    )
    st.caption(f"Версия 1.1.0 · модель `{settings.openai_model}` · Python + Streamlit + LangChain")


def main() -> None:
    settings = get_settings()

    try:
        ensure_db(settings)
    except StorageError as exc:
        st.error(f"Не удалось инициализировать локальное хранилище: {exc}")
        st.stop()

    _render_sidebar(settings)
    render_hero()

    analyze_tab, history_tab, about_tab = st.tabs(
        ["🔍 Анализ", "🗂 История", "ℹ️ О приложении"]
    )
    with analyze_tab:
        _render_analyze_tab(settings)
    with history_tab:
        _render_history_tab(settings)
    with about_tab:
        _render_about_tab(settings)

    st.markdown(
        '<div class="va-meta" style="text-align:center;margin-top:2rem">'
        "Локальное приложение · текст вакансии отправляется в OpenAI только для анализа"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

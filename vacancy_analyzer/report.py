"""Форматирование отчёта: подписи, зарплата, Markdown-экспорт."""

from __future__ import annotations

from .models import AnalysisRecord, SalaryInfo

WORK_FORMAT_LABELS = {
    "remote": "Удалённо",
    "office": "Офис",
    "hybrid": "Гибрид",
    "unknown": "Формат не указан",
}

SENIORITY_LABELS = {
    "intern": "Стажировка",
    "junior": "Junior",
    "middle": "Middle",
    "senior": "Senior",
    "lead": "Lead",
    "unknown": "Уровень не указан",
}

RECOMMENDATION_LABELS = {
    "apply": "Стоит откликаться",
    "consider": "Стоит подумать",
    "skip": "Лучше пропустить",
}

PERIOD_LABELS = {
    "month": "в месяц",
    "year": "в год",
    "day": "в день",
    "hour": "в час",
    "project": "за проект",
    "unknown": "",
}

CURRENCY_SYMBOLS = {
    "RUB": "₽",
    "USD": "$",
    "EUR": "€",
    "KZT": "₸",
    "GBP": "£",
    "BYN": "Br",
    "UAH": "₴",
    "GEL": "₾",
}


def format_money(amount: int) -> str:
    return f"{amount:,}".replace(",", " ")


def format_salary(salary: SalaryInfo) -> str:
    if not salary.is_specified:
        return "Не указана"

    if salary.min_amount and salary.max_amount and salary.min_amount == salary.max_amount:
        amount = format_money(salary.min_amount)
    elif salary.min_amount and salary.max_amount:
        amount = f"{format_money(salary.min_amount)} – {format_money(salary.max_amount)}"
    elif salary.min_amount:
        amount = f"от {format_money(salary.min_amount)}"
    elif salary.max_amount:
        amount = f"до {format_money(salary.max_amount)}"
    else:
        return "Не указана"

    currency = CURRENCY_SYMBOLS.get(salary.currency.upper(), salary.currency.upper())
    if currency:
        amount = f"{amount} {currency}"

    period = PERIOD_LABELS.get(salary.period, "")
    result = f"{amount} {period}".strip()
    if salary.comment:
        result += f" ({salary.comment})"
    return result


def confidence_label(value: float) -> str:
    if value >= 0.8:
        return "высокая"
    if value >= 0.55:
        return "средняя"
    return "низкая"


def _bullets(items: list[str], empty: str = "Не указано") -> str:
    if not items:
        return f"_{empty}_\n"
    return "\n".join(f"- {item}" for item in items) + "\n"


def _numbered(items: list[str], empty: str = "Нет вопросов") -> str:
    if not items:
        return f"_{empty}_\n"
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1)) + "\n"


def record_to_markdown(record: AnalysisRecord) -> str:
    analysis = record.analysis

    score_rows = [
        ("Привлекательность", analysis.attractiveness_score),
        ("Ясность требований", analysis.requirements_clarity_score),
        ("Сложность", analysis.difficulty_score),
    ]
    if analysis.match_score or analysis.match_summary:
        score_rows.append(("Соответствие профилю", analysis.match_score))
    scores_table = "| Критерий | Балл |\n|---|---:|\n" + "\n".join(
        f"| {label} | {value}/100 |" for label, value in score_rows
    )

    match_section = ""
    if analysis.match_score or analysis.match_summary:
        match_section = (
            f"\n**Соответствие профилю:** {analysis.match_score}/100"
            + (f" — {analysis.match_summary}" if analysis.match_summary else "")
            + "\n"
        )

    red_flags = _bullets(analysis.red_flags, "Не обнаружено")
    warnings = _bullets(record.warnings, "Замечаний нет")
    benefits = _bullets(analysis.benefits)
    skills = ", ".join(analysis.key_skills) if analysis.key_skills else "_Не указано_"
    source_block = "\n".join(
        f"    {line}" if line.strip() else "    "
        for line in (record.source_text.splitlines() or [""])
    )

    return f"""# {analysis.title}

**Компания:** {analysis.company or "Не указана"}
**Локация:** {analysis.location or "Не указана"}
**Формат работы:** {WORK_FORMAT_LABELS.get(analysis.work_format, analysis.work_format)}
**Уровень:** {SENIORITY_LABELS.get(analysis.seniority, analysis.seniority)}
**Тип занятости:** {analysis.employment_type or "Не указан"}
**Зарплата:** {format_salary(analysis.salary)}
**Рекомендация:** {RECOMMENDATION_LABELS.get(analysis.recommendation, analysis.recommendation)}
**Уверенность модели:** {analysis.confidence:.0%} ({confidence_label(analysis.confidence)})

## Оценки

{scores_table}
{match_section}
## Кратко

{analysis.summary}

## Ключевые навыки

{skills}

## Обязательные требования

{_bullets(analysis.must_have)}

## Желательные требования

{_bullets(analysis.nice_to_have)}

## Обязанности

{_bullets(analysis.responsibilities)}

## Условия и бонусы

{benefits}
## Тревожные сигналы

{red_flags}
## Вопросы работодателю

{_numbered(analysis.questions_to_ask)}

## Обоснование

{analysis.reasoning or "_Модель не привела обоснование._"}

## LangChain-пайплайн

{_bullets(record.stages, "Нет данных")}
**LLM-вызовов:** {record.llm_calls}
**Итог LLM-ревью:** {record.review_summary or "—"}
**Замечаний ревью:** {record.review_issues} (уверенность {record.review_confidence:.0%})

## Проверка данных

{warnings}
## Метаданные

- **ID:** {record.id}
- **Дата:** {record.created_at}
- **Модель:** {record.model}
- **Источник:** {record.source_type} / {record.source_name or "—"}
- **Время анализа:** {record.duration_sec} с
- **LLM-вызовов:** {record.llm_calls}
- **Токены:** {record.prompt_tokens} + {record.completion_tokens}
- **Повторный проход:** {"да" if record.repaired else "нет"}

## Исходный текст

{source_block}
"""

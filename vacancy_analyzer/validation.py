"""Валидация и нормализация структурированного ответа LLM."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any

from .models import SalaryInfo, VacancyAnalysis

WORK_FORMAT_ALIASES = {
    "remote": "remote",
    "удалённо": "remote",
    "удаленно": "remote",
    "удалённая": "remote",
    "удаленная": "remote",
    "удалённая работа": "remote",
    "удаленная работа": "remote",
    "дистанционно": "remote",
    "дистанционная": "remote",
    "home office": "remote",
    "office": "office",
    "офис": "office",
    "в офисе": "office",
    "офисная": "office",
    "onsite": "office",
    "on-site": "office",
    "hybrid": "hybrid",
    "гибрид": "hybrid",
    "гибридный": "hybrid",
    "гибридный формат": "hybrid",
    "unknown": "unknown",
    "не указан": "unknown",
    "не указано": "unknown",
    "": "unknown",
}

SENIORITY_ALIASES = {
    "intern": "intern",
    "internship": "intern",
    "стажёр": "intern",
    "стажер": "intern",
    "стажировка": "intern",
    "junior": "junior",
    "jr": "junior",
    "джун": "junior",
    "младший": "junior",
    "middle": "middle",
    "mid": "middle",
    "мидл": "middle",
    "средний": "middle",
    "senior": "senior",
    "sr": "senior",
    "сеньор": "senior",
    "старший": "senior",
    "lead": "lead",
    "team lead": "lead",
    "teamlead": "lead",
    "tech lead": "lead",
    "techlead": "lead",
    "лид": "lead",
    "ведущий": "lead",
    "principal": "lead",
    "staff": "lead",
    "unknown": "unknown",
    "не указан": "unknown",
    "": "unknown",
}

PERIOD_ALIASES = {
    "month": "month",
    "месяц": "month",
    "в месяц": "month",
    "monthly": "month",
    "year": "year",
    "год": "year",
    "в год": "year",
    "yearly": "year",
    "annual": "year",
    "day": "day",
    "день": "day",
    "в день": "day",
    "daily": "day",
    "hour": "hour",
    "час": "hour",
    "в час": "hour",
    "hourly": "hour",
    "project": "project",
    "проект": "project",
    "за проект": "project",
    "unknown": "unknown",
    "не указан": "unknown",
    "": "unknown",
}

RECOMMENDATION_ALIASES = {
    "apply": "apply",
    "откликаться": "apply",
    "откликнуться": "apply",
    "стоит откликнуться": "apply",
    "рекомендую": "apply",
    "consider": "consider",
    "рассмотреть": "consider",
    "подумать": "consider",
    "осторожно": "consider",
    "skip": "skip",
    "не откликаться": "skip",
    "пропустить": "skip",
    "не рекомендую": "skip",
}

CURRENCY_ALIASES = {
    "₽": "RUB",
    "руб": "RUB",
    "руб.": "RUB",
    "рублей": "RUB",
    "rur": "RUB",
    "rub": "RUB",
    "р.": "RUB",
    "$": "USD",
    "usd": "USD",
    "доллар": "USD",
    "долларов": "USD",
    "€": "EUR",
    "eur": "EUR",
    "евро": "EUR",
    "₸": "KZT",
    "kzt": "KZT",
    "тенге": "KZT",
    "£": "GBP",
    "gbp": "GBP",
    "фунт": "GBP",
}

LIST_FIELDS: dict[str, tuple[int, int]] = {
    "key_skills": (20, 120),
    "must_have": (20, 300),
    "nice_to_have": (20, 300),
    "responsibilities": (20, 300),
    "benefits": (15, 300),
    "red_flags": (15, 300),
    "questions_to_ask": (12, 300),
}


def normalize_analysis(
    analysis: VacancyAnalysis,
    source_text: str,
    *,
    has_candidate_profile: bool = False,
) -> tuple[VacancyAnalysis, list[str]]:
    """Проверяет и приводит ответ LLM к предсказуемому виду.

    Возвращает нормализованный анализ и список замечаний валидатора.
    """
    warnings: list[str] = []
    data: dict[str, Any] = analysis.model_dump()

    raw_title = _clean_text(data.get("title"))
    if not raw_title:
        warnings.append("Не удалось определить название вакансии — подставлена заглушка.")
    data["title"] = _truncate(raw_title or "Вакансия без названия", 200)

    data["company"] = _truncate(_clean_text(data.get("company")), 200)
    data["location"] = _truncate(_clean_text(data.get("location")), 200)
    data["employment_type"] = _truncate(_clean_text(data.get("employment_type")), 120)

    data["work_format"] = _normalize_choice(
        data.get("work_format"), WORK_FORMAT_ALIASES, "unknown", "формат работы", warnings
    )
    data["seniority"] = _normalize_choice(
        data.get("seniority"), SENIORITY_ALIASES, "unknown", "уровень специалиста", warnings
    )
    data["recommendation"] = _normalize_choice(
        data.get("recommendation"),
        RECOMMENDATION_ALIASES,
        "consider",
        "рекомендация",
        warnings,
    )

    summary = _clean_text(data.get("summary"))
    if len(summary) < 20:
        warnings.append("Краткое описание вакансии получилось слишком коротким или пустым.")
    data["summary"] = _truncate(summary or "Краткое описание не сформировано.", 2000)

    data["reasoning"] = _truncate(_clean_text(data.get("reasoning")), 4000)
    data["match_summary"] = _truncate(_clean_text(data.get("match_summary")), 2000)

    for field, (max_items, max_len) in LIST_FIELDS.items():
        data[field] = _clean_list(data.get(field), max_items=max_items, max_len=max_len)

    data["must_have"], data["nice_to_have"], overlap = _dedupe_across_lists(
        data["must_have"], data["nice_to_have"]
    )
    if overlap:
        warnings.append(
            "Часть пунктов одновременно попала в обязательные и желательные требования — "
            "оставлены только в обязательных."
        )

    if not data["must_have"] and not data["nice_to_have"]:
        warnings.append("Список требований пуст — проверьте, что в тексте есть требования к кандидату.")
    if not data["responsibilities"]:
        warnings.append("Список обязанностей пуст — возможно, вакансия описана неполно.")

    data["salary"] = _normalize_salary(data.get("salary"), source_text, warnings)

    for score_field in (
        "attractiveness_score",
        "requirements_clarity_score",
        "difficulty_score",
        "match_score",
    ):
        data[score_field] = _clamp_score(data.get(score_field), score_field, warnings)

    if has_candidate_profile:
        if data["match_score"] == 0:
            warnings.append(
                "Профиль кандидата передан, но оценка соответствия равна 0 — проверьте результат."
            )
        if not data["match_summary"]:
            warnings.append("Профиль кандидата передан, но пояснение соответствия пустое.")
    else:
        if data["match_score"] != 0 or data["match_summary"]:
            warnings.append(
                "Профиль кандидата не передавался — оценка соответствия обнулена."
            )
        data["match_score"] = 0
        data["match_summary"] = ""

    data["confidence"] = _normalize_confidence(data.get("confidence"), warnings)

    _check_consistency(data, warnings)

    try:
        normalized = VacancyAnalysis.model_validate(data)
    except Exception as exc:  # pragma: no cover - защита от неожиданных типов
        raise ValueError(f"Не удалось нормализовать ответ LLM: {exc}") from exc

    return normalized, _dedupe_strings(warnings)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def _clean_list(value: Any, *, max_items: int, max_len: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, Iterable):
        return []

    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _clean_text(item)
        text = re.sub(r"^(?:[-*•–—]|\d+[.)])\s*", "", text).strip()
        if not text:
            continue
        text = _truncate(text, max_len)
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= max_items:
            break
    return result


def _dedupe_across_lists(
    must_have: list[str], nice_to_have: list[str]
) -> tuple[list[str], list[str], bool]:
    must_keys = {item.casefold() for item in must_have}
    filtered: list[str] = []
    overlap = False
    for item in nice_to_have:
        if item.casefold() in must_keys:
            overlap = True
            continue
        filtered.append(item)
    return must_have, filtered, overlap


def _dedupe_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _normalize_choice(
    value: Any,
    aliases: dict[str, str],
    default: str,
    label: str,
    warnings: list[str],
) -> str:
    raw = _clean_text(value).casefold()
    if raw in aliases:
        return aliases[raw]
    for alias, normalized in aliases.items():
        if alias and (alias in raw or raw in alias):
            return normalized
    if raw:
        warnings.append(f"Нераспознанное значение «{label}»: «{_truncate(raw, 80)}» — заменено на {default}.")
    return default


def _normalize_salary(
    value: Any, source_text: str, warnings: list[str]
) -> SalaryInfo:
    if isinstance(value, SalaryInfo):
        salary = value.model_copy(deep=True)
    elif isinstance(value, dict):
        try:
            salary = SalaryInfo.model_validate(value)
        except (TypeError, ValueError):
            warnings.append("Блок зарплаты имел неверный формат — данные сброшены.")
            salary = SalaryInfo()
    else:
        salary = SalaryInfo()

    salary.min_amount = _non_negative_int(salary.min_amount)
    salary.max_amount = _non_negative_int(salary.max_amount)
    salary.comment = _truncate(_clean_text(salary.comment), 300)

    if salary.min_amount and salary.max_amount and salary.min_amount > salary.max_amount:
        salary.min_amount, salary.max_amount = salary.max_amount, salary.min_amount
        warnings.append("Нижняя граница зарплаты была больше верхней — значения поменяны местами.")

    if not salary.is_specified and (salary.min_amount or salary.max_amount):
        salary.is_specified = True
        warnings.append("В тексте есть суммы зарплаты — признак «зарплата не указана» исправлен.")

    if salary.is_specified and not (salary.min_amount or salary.max_amount):
        salary.is_specified = False
        warnings.append("Зарплата отмечена как указанная, но суммы отсутствуют — признак исправлен.")

    if not salary.is_specified:
        salary.currency = ""
        salary.period = "unknown"
        salary.comment = ""
        return salary

    currency_raw = _clean_text(salary.currency).casefold().rstrip(".")
    currency = CURRENCY_ALIASES.get(currency_raw)
    if not currency:
        for alias, code in CURRENCY_ALIASES.items():
            if alias and alias in currency_raw:
                currency = code
                break
    salary.currency = currency or salary.currency.strip().upper()
    if not salary.currency:
        warnings.append("Зарплата указана без валюты — уточните валюту у работодателя.")

    period = _normalize_choice(
        salary.period, PERIOD_ALIASES, "unknown", "период оплаты", warnings
    )
    if period == "unknown":
        warnings.append("Не удалось определить период оплаты (месяц/год/час).")
    salary.period = period

    if not _amounts_mentioned(salary.min_amount, salary.max_amount, source_text):
        warnings.append(
            "Суммы зарплаты не найдены дословно в тексте вакансии — проверьте, не добавила ли их модель."
        )

    return salary


def _non_negative_int(value: Any) -> int:
    try:
        number = round(float(value))
    except (TypeError, ValueError):
        return 0
    return max(0, number)


def _clamp_score(value: Any, field: str, warnings: list[str]) -> int:
    try:
        number = round(float(value))
    except (TypeError, ValueError):
        warnings.append(f"Оценка «{field}» была не числом — установлена в 0.")
        return 0
    clamped = min(100, max(0, number))
    if clamped != number:
        warnings.append(f"Оценка «{field}» выходила за диапазон 0–100 — ограничена значением {clamped}.")
    return clamped


def _normalize_confidence(value: Any, warnings: list[str]) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        warnings.append("Уверенность модели была не числом — установлена в 0.0.")
        return 0.0
    if 1.0 < number <= 100.0:
        number /= 100.0
        warnings.append("Уверенность модели была указана в процентах — переведена в диапазон 0–1.")
    clamped = round(min(1.0, max(0.0, number)), 2)
    if clamped == 0.0:
        warnings.append("Модель указала нулевую уверенность в результате.")
    return clamped


def _amounts_mentioned(min_amount: int, max_amount: int, source_text: str) -> bool:
    if not (min_amount or max_amount):
        return True

    digits = re.sub(r"\D", "", source_text)
    if not digits:
        return False

    candidates: set[int] = set()
    for amount in (min_amount, max_amount):
        if amount > 0:
            candidates.add(amount)
            if amount % 1000 == 0:
                candidates.add(amount // 1000)
            if amount % 1_000_000 == 0:
                candidates.add(amount // 1_000_000)

    return any(str(candidate) in digits for candidate in candidates)


def _check_consistency(data: dict[str, Any], warnings: list[str]) -> None:
    attractiveness = data["attractiveness_score"]
    recommendation = data["recommendation"]

    if recommendation == "apply" and attractiveness < 40:
        warnings.append(
            "Рекомендация «откликаться» плохо согласуется с низкой привлекательностью — проверьте вывод."
        )
    if recommendation == "skip" and attractiveness > 80:
        warnings.append(
            "Рекомендация «пропустить» плохо согласуется с высокой привлекательностью — проверьте вывод."
        )

    if data["difficulty_score"] > 85 and data["seniority"] in {"intern", "junior"}:
        warnings.append(
            "Высокая сложность требований не согласуется с уровнем intern/junior — проверьте оценку."
        )

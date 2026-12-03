"""Pydantic-модели: схема ответа LLM и запись сохранённого анализа."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field


class SalaryInfo(BaseModel):
    """Зарплата, извлечённая из текста вакансии."""

    is_specified: bool = Field(
        description="True, только если зарплата явно указана в тексте вакансии."
    )
    min_amount: int = Field(
        default=0,
        description="Нижняя граница в единицах валюты (200000, не 200). 0 — не указана.",
    )
    max_amount: int = Field(
        default=0,
        description="Верхняя граница в единицах валюты (300000, не 300). 0 — не указана.",
    )
    currency: str = Field(
        default="", description="Валюта: RUB, USD, EUR, KZT и т. п. Пустая строка — не указана."
    )
    period: str = Field(
        default="unknown",
        description="Период оплаты: month | year | day | hour | project | unknown.",
    )
    comment: str = Field(
        default="", description="Уточнения: «на руки», «gross», бонусы, вилка и т. п."
    )


class VacancyFacts(BaseModel):
    """Факты, извлечённые из текста вакансии отдельной LLM-цепочкой."""

    title: str = Field(description="Название вакансии/должности.")
    company: str = Field(default="", description="Компания. Пустая строка, если не указана.")
    location: str = Field(default="", description="Город/страна/регион. Пустая строка, если не указано.")
    work_format: str = Field(
        default="unknown", description="Формат работы: remote | office | hybrid | unknown."
    )
    employment_type: str = Field(
        default="", description="Тип занятости: полная, частичная, проект, стажировка и т. п."
    )
    seniority: str = Field(
        default="unknown", description="Уровень: intern | junior | middle | senior | lead | unknown."
    )
    salary: SalaryInfo = Field(default_factory=SalaryInfo, description="Информация о зарплате.")
    summary: str = Field(default="", description="Краткое содержание вакансии в 2–4 предложениях.")
    key_skills: list[str] = Field(
        default_factory=list, description="Ключевые технологии и навыки (до 15 пунктов)."
    )
    must_have: list[str] = Field(
        default_factory=list, description="Обязательные требования (до 15 пунктов)."
    )
    nice_to_have: list[str] = Field(
        default_factory=list, description="Желательные требования (до 15 пунктов)."
    )
    responsibilities: list[str] = Field(
        default_factory=list, description="Обязанности (до 15 пунктов)."
    )
    benefits: list[str] = Field(
        default_factory=list, description="Бонусы и условия: ДМС, обучение, отпуск и т. п. (до 12 пунктов)."
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Тревожные сигналы: размытые требования, переработки, отсутствие зарплаты и т. п.",
    )
    questions_to_ask: list[str] = Field(
        default_factory=list, description="Вопросы работодателю на собеседовании (до 10)."
    )


class VacancyAssessment(BaseModel):
    """Оценки и рекомендация, которые формирует отдельная LLM-цепочка."""

    attractiveness_score: int = Field(
        default=0,
        description="Привлекательность вакансии по шкале 0–100: условия, зарплата, конкретность.",
    )
    requirements_clarity_score: int = Field(
        default=0, description="Ясность и конкретность требований по шкале 0–100."
    )
    difficulty_score: int = Field(
        default=0, description="Сложность требований по шкале 0–100 (выше — сложнее)."
    )
    match_score: int = Field(
        default=0,
        description="Соответствие профилю кандидата по шкале 0–100. 0, если профиль не предоставлен.",
    )
    match_summary: str = Field(
        default="",
        description="Короткое объяснение соответствия профилю. Пусто, если профиль не предоставлен.",
    )
    recommendation: str = Field(
        default="consider", description="Рекомендация: apply | consider | skip."
    )
    reasoning: str = Field(
        default="", description="Обоснование оценки и рекомендации в 3–6 предложениях."
    )
    confidence: float = Field(
        default=0.0,
        description="Уверенность в результате от 0.0 до 1.0 с учётом полноты исходного текста.",
    )


class ReviewIssue(BaseModel):
    """Одно замечание LLM-ревью."""

    severity: str = Field(default="medium", description="Важность: low | medium | high.")
    field: str = Field(default="", description="Поле анализа, к которому относится замечание.")
    description: str = Field(default="", description="Что именно не так.")
    suggestion: str = Field(default="", description="Как исправить.")


class QualityReview(BaseModel):
    """Результат отдельной LLM-цепочки проверки качества."""

    needs_repair: bool = Field(
        default=False,
        description="True, если есть существенные фактические или логические проблемы.",
    )
    summary: str = Field(default="", description="Короткий итог проверки.")
    issues: list[ReviewIssue] = Field(
        default_factory=list, description="Найденные проблемы (до 10)."
    )
    confidence: float = Field(
        default=0.0, description="Уверенность ревьюера в проверке от 0.0 до 1.0."
    )


class VacancyAnalysis(BaseModel):
    """Структурированный результат анализа вакансии."""

    title: str = Field(description="Название вакансии/должности.")
    company: str = Field(default="", description="Компания. Пустая строка, если не указана.")
    location: str = Field(default="", description="Город/страна/регион. Пустая строка, если не указано.")
    work_format: str = Field(
        default="unknown", description="Формат работы: remote | office | hybrid | unknown."
    )
    employment_type: str = Field(
        default="", description="Тип занятости: полная, частичная, проект, стажировка и т. п."
    )
    seniority: str = Field(
        default="unknown", description="Уровень: intern | junior | middle | senior | lead | unknown."
    )
    salary: SalaryInfo = Field(description="Информация о зарплате.")
    summary: str = Field(description="Краткое содержание вакансии в 2–4 предложениях.")
    key_skills: list[str] = Field(
        default_factory=list, description="Ключевые технологии и навыки (до 15 пунктов)."
    )
    must_have: list[str] = Field(
        default_factory=list, description="Обязательные требования (до 15 пунктов)."
    )
    nice_to_have: list[str] = Field(
        default_factory=list, description="Желательные требования (до 15 пунктов)."
    )
    responsibilities: list[str] = Field(
        default_factory=list, description="Обязанности (до 15 пунктов)."
    )
    benefits: list[str] = Field(
        default_factory=list, description="Бонусы и условия: ДМС, обучение, отпуск и т. п. (до 12 пунктов)."
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Тревожные сигналы: размытые требования, переработки, отсутствие зарплаты и т. п.",
    )
    questions_to_ask: list[str] = Field(
        default_factory=list, description="Вопросы работодателю на собеседовании (до 10)."
    )
    attractiveness_score: int = Field(
        default=0,
        description="Привлекательность вакансии по шкале 0–100: условия, зарплата, конкретность.",
    )
    requirements_clarity_score: int = Field(
        default=0,
        description="Ясность и конкретность требований по шкале 0–100.",
    )
    difficulty_score: int = Field(
        default=0,
        description="Сложность требований по шкале 0–100 (выше — сложнее).",
    )
    match_score: int = Field(
        default=0,
        description="Соответствие профилю кандидата по шкале 0–100. 0, если профиль не предоставлен.",
    )
    match_summary: str = Field(
        default="",
        description="Короткое объяснение соответствия профилю. Пусто, если профиль не предоставлен.",
    )
    recommendation: str = Field(
        default="consider", description="Рекомендация: apply | consider | skip."
    )
    reasoning: str = Field(
        default="", description="Обоснование оценки и рекомендации в 3–6 предложениях."
    )
    confidence: float = Field(
        default=0.0,
        description="Уверенность в результате от 0.0 до 1.0 с учётом полноты исходного текста.",
    )


class AnalysisRecord(BaseModel):
    """Полная запись анализа для сохранения в SQLite и отображения в UI."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    model: str = ""
    source_type: str = "text"  # text | file
    source_name: str = ""
    duration_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    repaired: bool = False
    warnings: list[str] = Field(default_factory=list)
    stages: list[str] = Field(default_factory=list)
    review_summary: str = ""
    review_issues: int = 0
    review_confidence: float = 0.0
    llm_calls: int = 0
    analysis: VacancyAnalysis
    source_text: str = ""

    @property
    def title(self) -> str:
        return self.analysis.title

    @property
    def company(self) -> str:
        return self.analysis.company


class AnalysisRun(BaseModel):
    """Результат одного запуска анализатора (без сохранения)."""

    analysis: VacancyAnalysis
    warnings: list[str] = Field(default_factory=list)
    duration_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    repaired: bool = False
    stages: list[str] = Field(default_factory=list)
    review_summary: str = ""
    review_issues: int = 0
    review_confidence: float = 0.0
    llm_calls: int = 0

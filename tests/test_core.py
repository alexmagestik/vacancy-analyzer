"""Быстрые тесты без обращения к OpenAI."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from docx import Document

from vacancy_analyzer.analyzer import AnalysisError, VacancyAnalyzer, _friendly_error
from vacancy_analyzer.config import Settings
from vacancy_analyzer.extractors import (
    InputValidationError,
    extract_from_file,
    normalize_text,
    validate_vacancy_text,
)
from vacancy_analyzer.models import AnalysisRecord, SalaryInfo, VacancyAnalysis
from vacancy_analyzer.report import format_salary, record_to_markdown
from vacancy_analyzer.samples import SAMPLE_VACANCY
from vacancy_analyzer.storage import delete_record, ensure_db, list_records, save_record
from vacancy_analyzer.validation import normalize_analysis


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        openai_api_key="sk-test",
        openai_model="gpt-4o-mini",
        openai_base_url=None,
        temperature=0.1,
        request_timeout=30,
        min_input_chars=50,
        max_input_chars=50_000,
        max_file_size_mb=5,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "analyses.db",
    )


def make_analysis(**overrides) -> VacancyAnalysis:
    data = {
        "title": "Senior Python Developer",
        "company": "DataFlow Labs",
        "location": "Москва",
        "work_format": "remote",
        "seniority": "senior",
        "salary": SalaryInfo(
            is_specified=True,
            min_amount=280_000,
            max_amount=380_000,
            currency="RUB",
            period="month",
        ),
        "summary": "Разработка backend-сервисов на Python и FastAPI в продуктовой команде.",
        "key_skills": ["Python", "FastAPI", "PostgreSQL"],
        "must_have": ["5+ лет опыта", "Python"],
        "nice_to_have": ["LangChain"],
        "responsibilities": ["Разрабатывать сервисы"],
        "benefits": ["ДМС"],
        "red_flags": ["Возможны переработки"],
        "questions_to_ask": ["Как организовано дежурство?"],
        "attractiveness_score": 78,
        "requirements_clarity_score": 85,
        "difficulty_score": 72,
        "recommendation": "apply",
        "reasoning": "Хорошая зарплата и понятные требования.",
        "confidence": 0.9,
    }
    data.update(overrides)
    return VacancyAnalysis(**data)


def test_validate_text_accepts_sample(settings: Settings) -> None:
    cleaned = validate_vacancy_text(SAMPLE_VACANCY, settings)
    assert len(cleaned) > 1000
    assert "DataFlow" in cleaned


def test_validate_text_rejects_short_and_empty(settings: Settings) -> None:
    with pytest.raises(InputValidationError):
        validate_vacancy_text("   ", settings)
    with pytest.raises(InputValidationError):
        validate_vacancy_text("Python developer", settings)


def test_normalize_text_cleans_whitespace() -> None:
    assert normalize_text("  Python\r\n\r\n\r\nFastAPI  ") == "Python\n\nFastAPI"


def test_extract_txt_file(settings: Settings) -> None:
    document = extract_from_file("vacancy.txt", SAMPLE_VACANCY.encode("utf-8"), settings)
    assert document.file_type == "txt"
    assert "DataFlow Labs" in document.text


def test_extract_docx_file(settings: Settings) -> None:
    doc = Document()
    doc.add_heading("Python Developer", level=1)
    doc.add_paragraph("Компания: Example")
    doc.add_paragraph("Требования: Python, FastAPI, PostgreSQL, Docker, pytest, Redis.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Зарплата"
    table.rows[0].cells[1].text = "от 200 000 ₽"
    buffer = io.BytesIO()
    doc.save(buffer)

    document = extract_from_file("vacancy.docx", buffer.getvalue(), settings)
    assert "Python Developer" in document.text
    assert "Зарплата | от 200 000 ₽" in document.text


def test_extract_rejects_wrong_format_and_fake_pdf(settings: Settings) -> None:
    with pytest.raises(InputValidationError):
        extract_from_file("vacancy.exe", b"binary", settings)
    with pytest.raises(InputValidationError):
        extract_from_file("vacancy.pdf", b"not a pdf", settings)


def test_normalize_analysis_fixes_scores_salary_and_duplicates() -> None:
    analysis = make_analysis(
        work_format="Удалённо",
        seniority="сеньор",
        recommendation="откликнуться",
        attractiveness_score=130,
        confidence=85,
        salary=SalaryInfo(
            is_specified=False,
            min_amount=380_000,
            max_amount=280_000,
            currency="руб.",
            period="в месяц",
        ),
        nice_to_have=["python"],
    )
    normalized, warnings = normalize_analysis(analysis, SAMPLE_VACANCY)

    assert normalized.work_format == "remote"
    assert normalized.seniority == "senior"
    assert normalized.recommendation == "apply"
    assert normalized.attractiveness_score == 100
    assert normalized.confidence == 0.85
    assert normalized.salary.min_amount == 280_000
    assert normalized.salary.max_amount == 380_000
    assert normalized.salary.currency == "RUB"
    assert "python" not in [item.casefold() for item in normalized.nice_to_have]
    assert warnings


def test_match_score_reset_without_profile() -> None:
    analysis = make_analysis(match_score=90, match_summary="Полное совпадение")
    normalized, warnings = normalize_analysis(analysis, SAMPLE_VACANCY)
    assert normalized.match_score == 0
    assert normalized.match_summary == ""
    assert any("обнулена" in warning for warning in warnings)


def test_format_salary() -> None:
    assert format_salary(SalaryInfo(is_specified=False)) == "Не указана"
    assert "280 000 – 380 000 ₽" in format_salary(make_analysis().salary)


def test_storage_roundtrip(settings: Settings) -> None:
    ensure_db(settings)
    record = AnalysisRecord(
        model="gpt-4o-mini",
        source_type="text",
        source_name="test",
        analysis=make_analysis(),
        source_text=SAMPLE_VACANCY,
        warnings=["тестовое замечание"],
    )
    save_record(record, settings)
    loaded = list_records(settings)
    assert len(loaded) == 1
    assert loaded[0].id == record.id
    assert loaded[0].analysis.title == "Senior Python Developer"
    assert delete_record(record.id, settings) is True
    assert list_records(settings) == []


def test_markdown_export_contains_sections(settings: Settings) -> None:
    record = AnalysisRecord(
        model="gpt-4o-mini",
        source_type="text",
        source_name="test",
        analysis=make_analysis(),
        source_text=SAMPLE_VACANCY,
        warnings=["тестовое замечание"],
    )
    markdown = record_to_markdown(record)
    assert "# Senior Python Developer" in markdown
    assert "## Обязательные требования" in markdown
    assert "## Проверка данных" in markdown
    assert "тестовое замечание" in markdown


def test_analyzer_with_fake_llm(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer = VacancyAnalyzer(settings)
    analysis = make_analysis()

    class FakeMessage:
        content = "{}"

        def __init__(self) -> None:
            self.usage_metadata = {"input_tokens": 100, "output_tokens": 200}

    def fake_invoke(chain, payload):
        return {"parsed": analysis, "raw": FakeMessage(), "parsing_error": None}

    monkeypatch.setattr(VacancyAnalyzer, "_invoke", staticmethod(fake_invoke))
    run = analyzer.analyze(SAMPLE_VACANCY, "Python-разработчик, 6 лет опыта")

    assert run.analysis.title == "Senior Python Developer"
    assert run.prompt_tokens == 100
    assert run.completion_tokens == 200
    assert run.duration_sec >= 0


def test_analyzer_without_api_key(tmp_path: Path) -> None:
    settings = Settings(
        openai_api_key="",
        openai_model="gpt-4o-mini",
        openai_base_url=None,
        temperature=0.1,
        request_timeout=30,
        min_input_chars=50,
        max_input_chars=50_000,
        max_file_size_mb=5,
        data_dir=tmp_path,
        db_path=tmp_path / "db.sqlite",
    )
    with pytest.raises(AnalysisError, match="OPENAI_API_KEY"):
        VacancyAnalyzer(settings)


def test_analyzer_repairs_broken_structured_response(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    analyzer = VacancyAnalyzer(settings)
    analysis = make_analysis()
    calls: list[str] = []

    class FakeMessage:
        content = "{}"

        def __init__(self) -> None:
            self.usage_metadata = {"input_tokens": 10, "output_tokens": 20}

    def fake_invoke(chain, payload):
        calls.append("repair" if "problem" in payload else "primary")
        if len(calls) == 1:
            return {
                "parsed": None,
                "raw": FakeMessage(),
                "parsing_error": ValueError("invalid json"),
            }
        return {"parsed": analysis, "raw": FakeMessage(), "parsing_error": None}

    monkeypatch.setattr(VacancyAnalyzer, "_invoke", staticmethod(fake_invoke))
    run = analyzer.analyze(SAMPLE_VACANCY)

    assert calls == ["primary", "repair"]
    assert run.repaired is True
    assert run.analysis.title == "Senior Python Developer"
    assert run.prompt_tokens == 20  # оба вызова


def test_analyzer_repairs_critical_gaps(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    analyzer = VacancyAnalyzer(settings)
    incomplete = make_analysis(
        title="",
        summary="",
        must_have=[],
        nice_to_have=[],
        responsibilities=[],
    )
    complete = make_analysis()
    calls: list[str] = []

    class FakeMessage:
        content = "{}"

        def __init__(self) -> None:
            self.usage_metadata = {}

    def fake_invoke(chain, payload):
        calls.append("repair" if "problem" in payload else "primary")
        return {
            "parsed": incomplete if len(calls) == 1 else complete,
            "raw": FakeMessage(),
            "parsing_error": None,
        }

    monkeypatch.setattr(VacancyAnalyzer, "_invoke", staticmethod(fake_invoke))
    run = analyzer.analyze(SAMPLE_VACANCY)

    assert calls == ["primary", "repair"]
    assert run.repaired is True
    assert run.analysis.responsibilities == ["Разрабатывать сервисы"]


def test_region_error_is_explained() -> None:
    message = _friendly_error(
        RuntimeError("Error code: 403 - Country, region, or territory not supported")
    )
    assert "регион" in message
    assert "OPENAI_BASE_URL" in message

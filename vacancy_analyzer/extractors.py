"""Извлечение и базовая валидация текста вакансии из строки или файла."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .config import Settings

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1251", "koi8-r", "latin-1")


class InputValidationError(ValueError):
    """Ошибка входных данных, которую можно показать пользователю как есть."""


@dataclass
class ExtractedDocument:
    text: str
    source_name: str
    file_type: str
    details: str = ""


def normalize_text(text: str) -> str:
    """Приводит переводы строк и пробелы к аккуратному виду."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    text = "".join(
        ch for ch in text if ch in "\n\t" or ch.isprintable() or ch == "\u00a0"
    )
    text = text.replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_vacancy_text(text: str, settings: Settings) -> str:
    """Проверяет, что текст пригоден для анализа. Возвращает очищенный текст."""
    if not text or not text.strip():
        raise InputValidationError("Текст вакансии пуст. Вставьте описание или загрузите файл.")

    cleaned = normalize_text(text)
    length = len(cleaned)

    if length < settings.min_input_chars:
        raise InputValidationError(
            f"Текст слишком короткий: {length} символов. "
            f"Нужно не менее {settings.min_input_chars} символов — вставьте полное описание вакансии."
        )

    if length > settings.max_input_chars:
        raise InputValidationError(
            f"Текст слишком длинный: {length:,} символов. "
            f"Максимум — {settings.max_input_chars:,}. Сократите описание до ключевой части."
        )

    letters = sum(1 for ch in cleaned if ch.isalpha())
    if letters < 20:
        raise InputValidationError(
            "Текст не похож на описание вакансии: в нём почти нет букв. "
            "Проверьте, что вставлено содержимое вакансии, а не ссылка или файл с картинкой."
        )

    non_printable = sum(1 for ch in cleaned if not ch.isprintable() and ch not in "\n\t")
    if non_printable / max(length, 1) > 0.02:
        raise InputValidationError(
            "В тексте много непечатаемых символов. Похоже, файл повреждён или имеет неподдерживаемый формат."
        )

    return cleaned


def extract_from_file(filename: str, data: bytes, settings: Settings) -> ExtractedDocument:
    """Извлекает текст из .txt/.md/.pdf/.docx с проверкой расширения, размера и сигнатуры."""
    name = Path(filename or "vacancy").name
    suffix = Path(name).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise InputValidationError(
            f"Формат «{suffix or 'без расширения'}» не поддерживается. Доступные форматы: {allowed}."
        )

    if not data:
        raise InputValidationError("Файл пуст. Загрузите описание вакансии.")

    if len(data) > settings.max_file_size_bytes:
        raise InputValidationError(
            f"Файл больше {settings.max_file_size_mb} МБ. Загрузите файл меньшего размера."
        )

    file_type = suffix.lstrip(".")
    details = ""

    if suffix == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise InputValidationError("Файл не является корректным PDF (не найдена PDF-сигнатура).")
        text, pages = _read_pdf(data)
        details = f"{pages} стр."
    elif suffix == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise InputValidationError("Файл не является корректным DOCX (не найден ZIP-контейнер).")
        if not _is_docx_zip(data):
            raise InputValidationError(
                "Файл с расширением .docx не содержит документ Word. "
                "Если это старый .doc, пересохраните его в .docx."
            )
        text = _read_docx(data)
    else:
        if b"\x00" in data[:4096]:
            raise InputValidationError("Текстовый файл содержит двоичные данные. Загрузите обычный .txt или .md.")
        text = _read_text_file(data)
        details = "текстовый файл"

    cleaned = validate_vacancy_text(text, settings)
    return ExtractedDocument(
        text=cleaned,
        source_name=name,
        file_type=file_type,
        details=details,
    )


def _read_text_file(data: bytes) -> str:
    for encoding in _TEXT_ENCODINGS:
        try:
            candidate = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if _looks_like_text(candidate):
            return candidate
    raise InputValidationError(
        "Не удалось определить кодировку текстового файла. "
        "Сохраните его в UTF-8 и попробуйте снова."
    )


def _looks_like_text(text: str) -> bool:
    if not text:
        return False
    suspicious = sum(
        1 for ch in text if not ch.isprintable() and ch not in "\n\r\t"
    )
    return suspicious / len(text) <= 0.05


def _read_pdf(data: bytes) -> tuple[str, int]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:  # pragma: no cover - зависит от файла
                raise InputValidationError(
                    "PDF защищён паролем. Загрузите версию без пароля."
                ) from exc
            if not decrypted:
                raise InputValidationError(
                    "PDF защищён паролем. Загрузите версию без пароля."
                )
        pages_text: list[str] = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001 - одна битая страница не должна ломать PDF
                pages_text.append("")
        text = "\n\n".join(pages_text).strip()
    except InputValidationError:
        raise
    except Exception as exc:
        raise InputValidationError(
            "Не удалось прочитать PDF. Возможно, файл повреждён."
        ) from exc

    if len(normalize_text(text)) < 30:
        raise InputValidationError(
            "В PDF не найден текстовый слой (вероятно, это скан или картинка). "
            "Загрузите PDF с текстом либо распознайте его через OCR."
        )
    return text, len(reader.pages)


def _is_docx_zip(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return "word/document.xml" in archive.namelist()
    except zipfile.BadZipFile:
        return False


def _read_docx(data: bytes) -> str:
    from docx import Document

    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:
        raise InputValidationError("Не удалось прочитать DOCX. Возможно, файл повреждён.") from exc

    blocks: list[str] = []
    for paragraph in document.paragraphs:
        value = paragraph.text.strip()
        if value:
            blocks.append(value)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            cells = [cell for cell in cells if cell]
            if cells:
                blocks.append(" | ".join(cells))

    for section in document.sections:
        for part in (section.header, section.footer):
            try:
                for paragraph in part.paragraphs:
                    value = paragraph.text.strip()
                    if value and value not in blocks:
                        blocks.append(value)
            except Exception:  # noqa: BLE001, S112 - колонтитул не критичен
                continue

    text = "\n".join(blocks)
    if not normalize_text(text):
        raise InputValidationError("DOCX не содержит текста. Проверьте документ.")
    return text

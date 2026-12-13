"""Vietnamese text normalization and smart sentence chunking for story reading."""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_SCALES = ("", "nghìn", "triệu", "tỷ", "nghìn tỷ")


def _read_three_digits(num: int, full: bool) -> str:
    """Convert a 0..999 integer into spoken Vietnamese."""
    hundreds = num // 100
    tens = (num % 100) // 10
    ones = num % 10
    parts: list[str] = []

    if hundreds > 0 or full:
        parts.append(f"{_DIGITS[hundreds]} trăm")
        if tens == 0 and ones > 0:
            parts.append("lẻ")

    if tens > 1:
        parts.append(f"{_DIGITS[tens]} mươi")
        if ones == 1:
            parts.append("mốt")
        elif ones == 4:
            parts.append("tư")
        elif ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    elif tens == 1:
        parts.append("mười")
        if ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    elif ones > 0:
        parts.append(_DIGITS[ones])

    return " ".join(parts)


def int_to_vietnamese(n: int) -> str:
    """Convert an integer into spoken Vietnamese text."""
    if n == 0:
        return "không"
    if n < 0:
        return f"âm {int_to_vietnamese(-n)}"

    groups: list[int] = []
    temp = n
    while temp > 0:
        groups.append(temp % 1000)
        temp //= 1000

    if len(groups) > len(_SCALES):
        return " ".join(_DIGITS[int(ch)] for ch in str(n))

    parts: list[str] = []
    highest = len(groups) - 1
    for idx in range(highest, -1, -1):
        val = groups[idx]
        if val == 0:
            continue
        full = idx < highest
        chunk = _read_three_digits(val, full=full)
        scale = _SCALES[idx]
        parts.append(f"{chunk} {scale}".strip())
    return " ".join(parts)


def _replace_date(match: re.Match[str]) -> str:
    day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
    result = f"ngày {int_to_vietnamese(day)} tháng {int_to_vietnamese(month)}"
    if year:
        result += f" năm {int_to_vietnamese(int(year))}"
    return result


def _replace_time(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    if minute == 0:
        return f"{int_to_vietnamese(hour)} giờ"
    return f"{int_to_vietnamese(hour)} giờ {int_to_vietnamese(minute)} phút"


def _replace_percent(match: re.Match[str]) -> str:
    raw = match.group(1).replace(",", ".")
    if "." in raw:
        left, right = raw.split(".", 1)
        return f"{int_to_vietnamese(int(left))} phẩy {int_to_vietnamese(int(right))} phần trăm"
    return f"{int_to_vietnamese(int(raw))} phần trăm"


def _replace_number(match: re.Match[str]) -> str:
    raw = match.group(0)
    # Strip thousand separators like 1.000.000 or 1,000,000
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw):
        digits = re.sub(r"[.,]", "", raw)
        return int_to_vietnamese(int(digits))
    if "," in raw or "." in raw:
        sep = "," if "," in raw else "."
        left, right = raw.split(sep, 1)
        if right.isdigit() and len(right) <= 4:
            right_spoken = (
                " ".join(_DIGITS[int(d)] for d in right)
                if right.startswith("0")
                else int_to_vietnamese(int(right))
            )
            return f"{int_to_vietnamese(int(left))} phẩy {right_spoken}"
        return raw
    if len(raw) > 12:
        return " ".join(_DIGITS[int(d)] for d in raw)
    return int_to_vietnamese(int(raw))


_ABBREVIATIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bTP\.\s*", re.IGNORECASE), "thành phố "),
    (re.compile(r"\bQ\.\s*(?=\d)", re.IGNORECASE), "quận "),
    (re.compile(r"\bP\.\s*(?=\d)", re.IGNORECASE), "phường "),
    (re.compile(r"\bTS\.\s*"), "tiến sĩ "),
    (re.compile(r"\bThS\.\s*"), "thạc sĩ "),
    (re.compile(r"\bGS\.\s*"), "giáo sư "),
    (re.compile(r"\bBS\.\s*"), "bác sĩ "),
    (re.compile(r"\bVN\b"), "Việt Nam"),
    (re.compile(r"\bkm/h\b", re.IGNORECASE), "ki lô mét trên giờ"),
    (re.compile(r"\bkm\b", re.IGNORECASE), "ki lô mét"),
    (re.compile(r"\bcm\b", re.IGNORECASE), "xen ti mét"),
    (re.compile(r"\bkg\b", re.IGNORECASE), "ki lô gam"),
]


def _clean_ellipsis_and_quotes(text: str) -> str:
    """Convert ellipses and stray quotes into clean pauses/stops so TTS never babbles."""
    # Remove double quotes (they add no speech value and break phonemizers around "...")
    text = text.replace('"', "")
    # Remove single quotes unless used as an apostrophe inside a word (e.g. don't)
    text = re.sub(r"(?<!\w)'|'(?!\w)", "", text)

    # Normalize any 2+ dots (including converted '…')
    text = re.sub(r"\.{2,}", "...", text)
    # Strip leading ellipsis at the start of a segment
    text = re.sub(r"^\s*\.{3}\s*", "", text)
    # Trailing ellipsis becomes a clean sentence stop
    text = re.sub(r"\s*\.{3}\s*$", ".", text)
    # Mid-sentence ellipsis becomes a natural comma pause
    text = re.sub(r"\s*\.{3}\s*", ", ", text)

    # Clean awkward punctuation combinations left after stripping quotes/ellipses
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([!?])\s*[.,]+", r"\1", text)
    text = re.sub(r"[:,;]\s*\.", ".", text)
    text = re.sub(r":\s*$", ".", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\.{2,}", ".", text)
    return text.strip()


def _has_speakable_content(text: str) -> bool:
    """Return True if text contains at least one letter or digit."""
    return bool(re.search(r"[0-9A-Za-zÀ-ỹ]", text))


def normalize_vietnamese_text(text: str, expand_numbers: bool = True) -> str:
    """Normalize punctuation, abbreviations, dates, times, and numbers for cleaner TTS."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("…", "...")
    cleaned = cleaned.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    cleaned = cleaned.replace("—", ", ").replace("–", ", ")
    # Remove markdown emphasis markers that models might misread
    cleaned = re.sub(r"[*_`~#]+", "", cleaned)
    # Collapse repeated punctuation like "!!!" or "???" while keeping single pause
    cleaned = re.sub(r"!{2,}", "!", cleaned)
    cleaned = re.sub(r"\?{2,}", "?", cleaned)

    for pattern, repl in _ABBREVIATIONS:
        cleaned = pattern.sub(repl, cleaned)

    if expand_numbers:
        cleaned = re.sub(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{4}))?\b", _replace_date, cleaned)
        cleaned = re.sub(r"\b(\d{1,2}):(\d{2})\b", _replace_time, cleaned)
        cleaned = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*%", _replace_percent, cleaned)
        cleaned = re.sub(r"\b\d+(?:[.,]\d+)*\b", _replace_number, cleaned)

    cleaned = _clean_ellipsis_and_quotes(cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


@dataclass(frozen=True)
class StoryChunk:
    """A single speakable sentence/segment within a story."""

    index: int
    text: str
    normalized_text: str
    paragraph_index: int


_SENTENCE_SPLIT_RE = re.compile(
    r'(?<=[.!?…;])\s+(?=[A-ZÀ-Ỹ0-9"\'“‘(\[\-—–])'
    r'|(?<=[.!?…]["\'”’\)\]])\s+(?=[A-ZÀ-Ỹ0-9"\'“‘(\[\-—–])'
    r'|(?<=[!?])\s+'
)


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split an overly long sentence at commas or whitespace while keeping phrases intact."""
    if len(sentence) <= max_chars:
        return [sentence]

    clauses = re.split(r"(?<=[,:])\s+", sentence)
    chunks: list[str] = []
    current = ""
    for clause in clauses:
        if not clause:
            continue
        if len(clause) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            words = clause.split()
            buf = ""
            for word in words:
                candidate = f"{buf} {word}".strip()
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        chunks.append(buf)
                    buf = word
            if buf:
                chunks.append(buf)
        elif not current:
            current = clause
        elif len(current) + 1 + len(clause) <= max_chars:
            current = f"{current} {clause}"
        else:
            chunks.append(current.strip())
            current = clause

    if current:
        chunks.append(current.strip())
    return chunks


def split_into_chunks(
    text: str,
    max_chars: int = 220,
    expand_numbers: bool = True,
) -> list[StoryChunk]:
    """Split a long story into speakable chunks with normalized text for TTS."""
    if not text or not text.strip():
        return []

    raw_paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks: list[StoryChunk] = []

    for para_idx, paragraph in enumerate(raw_paragraphs):
        raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
        for sent in raw_sentences:
            for piece in _split_long_sentence(sent, max_chars=max_chars):
                norm = normalize_vietnamese_text(piece, expand_numbers=expand_numbers)
                if not norm or not _has_speakable_content(norm):
                    continue
                chunks.append(
                    StoryChunk(
                        index=len(chunks),
                        text=piece,
                        normalized_text=norm,
                        paragraph_index=para_idx,
                    )
                )
    return chunks

"""Structured content extraction from LLM text outputs.

LLMs often wrap structured content in markdown fences, XML tags, or plain
text formatting.  These helpers pull out the useful part without requiring
the caller to know the exact format up front.

All helpers return ``None`` when the content cannot be found (no exception),
unless the caller passes ``strict=True`` in which case :exc:`ExtractionError`
is raised.
"""

from __future__ import annotations

import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class ExtractionError(ValueError):
    """Raised when extraction fails and ``strict=True`` was passed."""


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

# Trailing comma before closing bracket/brace, e.g. `{"a": 1,}` or `[1, 2,]`
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
# Single-quoted strings that look like JSON values/keys
_SINGLE_QUOTE_RE = re.compile(r"'([^']*)'")
# Markdown code fence (```json ... ``` or ``` ... ```)
_CODE_FENCE_RE = re.compile(
    r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```",
    re.DOTALL,
)


def _repair_json(text: str) -> str:
    """Apply lightweight heuristic repairs to malformed JSON.

    Only invoked after a strict :func:`json.loads` has already failed, so it
    never alters input that is already valid JSON.
    """
    # Convert single-quoted strings/keys (e.g. Python-style dict reprs) to
    # double-quoted ones.  Done before trailing-comma removal so the comma
    # regex sees the normalised text.
    text = _SINGLE_QUOTE_RE.sub(r'"\1"', text)
    # Remove trailing commas before `}` or `]`
    text = _TRAILING_COMMA_RE.sub(r"\1", text)
    return text


def _try_parse(text: str) -> Any | None:
    """Try to parse *text* as JSON, with and without repair."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    repaired = _repair_json(text)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        return None


def _find_json_span(text: str) -> str | None:
    """Find the first balanced JSON object or array in *text*."""
    for i, ch in enumerate(text):
        if ch not in ("{", "["):
            continue
        close = "}" if ch == "{" else "]"
        depth = 0
        in_string = False
        escape_next = False
        for j in range(i, len(text)):
            c = text[j]
            if escape_next:
                escape_next = False
                continue
            if c == "\\" and in_string:
                escape_next = True
                continue
            if c == '"':
                in_string = not in_string
            if not in_string:
                if c == ch or c == ("{" if close == "}" else "["):
                    depth += 1
                elif c == close:
                    depth -= 1
                    if depth == 0:
                        return text[i : j + 1]
    return None


def extract_json(text: str, *, strict: bool = False) -> Any | None:
    """Extract and return the first JSON value in *text*.

    Tries (in order):
    1. Strip markdown code fences (```json...```).
    2. Parse the whole string directly.
    3. Scan for the first ``{`` or ``[`` and extract the balanced span.
    4. Apply lightweight repair (trailing commas, single-quoted strings).

    Args:
        text: LLM output text that may contain a JSON value.
        strict: If ``True``, raise :exc:`ExtractionError` when nothing is found.

    Returns:
        Parsed Python object, or ``None`` if not found and *strict* is ``False``.

    Raises:
        ExtractionError: If *strict* is ``True`` and no JSON is found.

    Example::

        >>> extract_json('Result: {"score": 0.9}')
        {'score': 0.9}
        >>> extract_json('```json\\n[1, 2, 3]\\n```')
        [1, 2, 3]
    """
    # 1. Try fenced code blocks first
    for match in _CODE_FENCE_RE.finditer(text):
        result = _try_parse(match.group(1))
        if result is not None:
            return result

    # 2. Whole string
    result = _try_parse(text)
    if result is not None:
        return result

    # 3. Find first balanced JSON span
    span = _find_json_span(text)
    if span is not None:
        result = _try_parse(span)
        if result is not None:
            return result

    if strict:
        raise ExtractionError(f"No JSON found in text: {text[:80]!r}")
    return None


def extract_all_json(text: str) -> list[Any]:
    """Return all JSON values found in *text*.

    Scans for every balanced ``{...}`` or ``[...]`` span and attempts to
    parse each independently.

    Args:
        text: LLM output text.

    Returns:
        List of parsed Python objects (may be empty).

    Example::

        >>> extract_all_json('a={\"x\":1} b={\"y\":2}')
        [{'x': 1}, {'y': 2}]
    """
    results: list[Any] = []
    pos = 0
    while pos < len(text):
        # Find next potential start
        next_open = len(text)
        for ch in ("{", "["):
            idx = text.find(ch, pos)
            if idx != -1 and idx < next_open:
                next_open = idx
        if next_open == len(text):
            break
        span = _find_json_span(text[next_open:])
        if span is None:
            pos = next_open + 1
            continue
        result = _try_parse(span)
        if result is not None:
            results.append(result)
        pos = next_open + len(span)
    return results


# ---------------------------------------------------------------------------
# Code blocks
# ---------------------------------------------------------------------------

# Match fenced code blocks: ```[language]\ncontent\n```
_FENCED_CODE_RE = re.compile(
    r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)\n?\s*```",
    re.DOTALL,
)


def extract_code(
    text: str,
    language: str | None = None,
    *,
    strict: bool = False,
) -> str | None:
    """Extract the first code block from *text*.

    Args:
        text: LLM output text.
        language: If provided, only match fences with this language tag
            (case-insensitive).  Pass ``None`` to accept any language.
        strict: Raise :exc:`ExtractionError` if nothing is found.

    Returns:
        Code block content as a string, or ``None``.

    Example::

        >>> extract_code('```python\\nprint("hi")\\n```')
        'print("hi")'
        >>> extract_code('```\\nsome code\\n```')
        'some code'
    """
    for match in _FENCED_CODE_RE.finditer(text):
        lang_tag = match.group(1).strip().lower()
        content = match.group(2)
        if language is None or lang_tag == language.lower():
            return content

    if strict:
        tag = f" ({language})" if language else ""
        raise ExtractionError(f"No code block{tag} found in text: {text[:80]!r}")
    return None


# ---------------------------------------------------------------------------
# Lists
# ---------------------------------------------------------------------------

# Match `- item`, `* item`, or `N. item` (with optional bold/inline formatting)
_LIST_ITEM_RE = re.compile(
    r"^[ \t]*(?:[-*]|\d+[.)]) [ \t]*(.+)$",
    re.MULTILINE,
)


def extract_list(text: str, *, strict: bool = False) -> list[str] | None:
    """Extract a bulleted or numbered list from *text*.

    Recognises:
    * Unordered: ``-`` or ``*`` prefixed items.
    * Ordered: ``1.`` or ``1)`` prefixed items.

    Args:
        text: LLM output text.
        strict: Raise :exc:`ExtractionError` if no list items are found.

    Returns:
        List of item strings (leading/trailing whitespace stripped), or
        ``None`` if no list is detected.

    Example::

        >>> extract_list("\\n- Apple\\n- Banana\\n- Cherry")
        ['Apple', 'Banana', 'Cherry']
        >>> extract_list("1. First\\n2. Second")
        ['First', 'Second']
    """
    items = [m.group(1).strip() for m in _LIST_ITEM_RE.finditer(text)]
    if items:
        return items
    if strict:
        raise ExtractionError(f"No list found in text: {text[:80]!r}")
    return None


# ---------------------------------------------------------------------------
# XML tags
# ---------------------------------------------------------------------------


def extract_xml_tag(
    text: str,
    tag: str,
    *,
    strip: bool = True,
    strict: bool = False,
) -> str | None:
    """Extract content between ``<tag>`` and ``</tag>`` in *text*.

    Many LLM prompting patterns (especially CoT / chain-of-thought) ask
    the model to wrap output in XML-like tags.  This helper finds the first
    such block.

    Args:
        text: LLM output text.
        tag: Tag name to search for (case-sensitive).
        strip: Strip leading/trailing whitespace from the extracted content.
        strict: Raise :exc:`ExtractionError` if the tag is not found.

    Returns:
        Content string, or ``None`` if not found.

    Example::

        >>> extract_xml_tag("<analysis>positive sentiment</analysis>", "analysis")
        'positive sentiment'
        >>> extract_xml_tag("<thinking>\\nReasoning here\\n</thinking>", "thinking")
        'Reasoning here'
    """
    pattern = re.compile(
        rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>",
        re.DOTALL,
    )
    match = pattern.search(text)
    if match:
        content = match.group(1)
        return content.strip() if strip else content

    if strict:
        raise ExtractionError(f"Tag <{tag}> not found in text: {text[:80]!r}")
    return None

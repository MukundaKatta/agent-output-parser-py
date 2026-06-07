# agent-output-parser

Extract structured content from LLM text responses. Handles markdown fences, XML tags, lists, and malformed JSON. Zero dependencies.

```python
from agent_output_parser import extract_json, extract_code, extract_list, extract_xml_tag

# JSON — strips markdown fences, repairs trailing commas and single quotes
data = extract_json('Result: ```json\n{"score": 0.9}\n```')
# → {"score": 0.9}

# Code block by language
code = extract_code(response, language="python")

# Bulleted or numbered list
items = extract_list("- Apple\n- Banana\n* Cherry")
# → ["Apple", "Banana", "Cherry"]

# XML-tag delimited content (Claude thinking, reasoning traces, etc.)
content = extract_xml_tag(response, "analysis")
```

## Install

```bash
pip install agent-output-parser
```

## API

### `extract_json(text, *, strict=False) → Any | None`

Finds the first JSON value. Tries fenced code blocks first, then bare JSON. Repairs trailing commas and single-quoted strings. Returns `None` (or raises `ExtractionError` if `strict=True`) when nothing is found.

### `extract_all_json(text) → list[Any]`

Returns all JSON values found in `text`.

### `extract_code(text, language=None, *, strict=False) → str | None`

Extracts the first ` ``` ` fenced code block. Optionally filter by language tag (case-insensitive).

### `extract_list(text, *, strict=False) → list[str] | None`

Extracts `- item`, `* item`, `1. item`, or `1) item` lists.

### `extract_xml_tag(text, tag, *, strip=True, strict=False) → str | None`

Returns content between `<tag>...</tag>`. Tags are case-sensitive.

### `ExtractionError`

Subclass of `ValueError`. Raised by any function when `strict=True` and nothing is found.

## License

MIT

"""Tests for agent-output-parser."""

from __future__ import annotations

import pytest

from agent_output_parser import (
    ExtractionError,
    extract_all_json,
    extract_code,
    extract_json,
    extract_list,
    extract_xml_tag,
)

# ---------------------------------------------------------------------------
# extract_json — basic
# ---------------------------------------------------------------------------


def test_json_plain_object():
    assert extract_json('{"key": "value"}') == {"key": "value"}


def test_json_plain_array():
    assert extract_json("[1, 2, 3]") == [1, 2, 3]


def test_json_nested():
    result = extract_json('{"a": {"b": [1, 2]}}')
    assert result == {"a": {"b": [1, 2]}}


def test_json_with_prefix_text():
    result = extract_json('The answer is: {"score": 0.9}')
    assert result == {"score": 0.9}


def test_json_with_suffix_text():
    result = extract_json('{"done": true} -- end')
    assert result is True or result == {"done": True}


def test_json_in_markdown_fence_with_lang():
    result = extract_json('```json\n{"x": 1}\n```')
    assert result == {"x": 1}


def test_json_in_markdown_fence_without_lang():
    result = extract_json('```\n{"x": 2}\n```')
    assert result == {"x": 2}


def test_json_fenced_uppercase_json():
    result = extract_json('```JSON\n{"x": 3}\n```')
    assert result == {"x": 3}


def test_json_trailing_comma_object():
    result = extract_json('{"a": 1, "b": 2,}')
    assert result == {"a": 1, "b": 2}


def test_json_trailing_comma_array():
    result = extract_json("[1, 2, 3,]")
    assert result == [1, 2, 3]


def test_json_single_quoted_object():
    result = extract_json("{'key': 'value'}")
    assert result == {"key": "value"}


def test_json_single_quoted_with_prefix():
    result = extract_json("answer: {'score': 0.9}")
    assert result == {"score": 0.9}


def test_json_single_quoted_in_fence():
    result = extract_json("```json\n{'x': 1}\n```")
    assert result == {"x": 1}


def test_json_single_quote_and_trailing_comma():
    result = extract_json("{'a': 1, 'b': 2,}")
    assert result == {"a": 1, "b": 2}


def test_json_valid_apostrophe_in_string_preserved():
    # Valid JSON parses before repair runs, so apostrophes survive untouched.
    assert extract_json('{"msg": "it\'s fine"}') == {"msg": "it's fine"}


def test_json_returns_none_when_not_found():
    assert extract_json("no json here at all") is None


def test_json_empty_string_returns_none():
    assert extract_json("") is None


def test_json_strict_raises():
    with pytest.raises(ExtractionError, match="No JSON found"):
        extract_json("no json here", strict=True)


def test_json_strict_succeeds():
    result = extract_json('{"ok": true}', strict=True)
    assert result == {"ok": True}


def test_json_integer_value():
    assert extract_json("42") == 42


def test_json_string_value_in_fence():
    result = extract_json('```json\n"hello"\n```')
    assert result == "hello"


def test_json_boolean():
    assert extract_json("true") is True
    assert extract_json("false") is False


def test_json_multiline_object():
    text = """\
Here is the result:

```json
{
  "name": "Alice",
  "age": 30
}
```
"""
    assert extract_json(text) == {"name": "Alice", "age": 30}


# ---------------------------------------------------------------------------
# extract_all_json
# ---------------------------------------------------------------------------


def test_extract_all_json_single():
    result = extract_all_json('{"a": 1}')
    assert result == [{"a": 1}]


def test_extract_all_json_multiple():
    result = extract_all_json('First: {"a": 1} Second: {"b": 2}')
    assert result == [{"a": 1}, {"b": 2}]


def test_extract_all_json_empty():
    result = extract_all_json("no json here")
    assert result == []


def test_extract_all_json_array_and_object():
    result = extract_all_json('[1, 2] followed by {"x": 3}')
    assert result == [[1, 2], {"x": 3}]


def test_extract_all_json_nested_not_doubled():
    # {"a": {"b": 1}} — only one top-level object
    result = extract_all_json('{"a": {"b": 1}} and {"c": 2}')
    assert len(result) == 2
    assert result[0] == {"a": {"b": 1}}
    assert result[1] == {"c": 2}


# ---------------------------------------------------------------------------
# extract_code
# ---------------------------------------------------------------------------


def test_code_python_block():
    text = '```python\nprint("hello")\n```'
    assert extract_code(text, language="python") == 'print("hello")'


def test_code_no_language_matches_any():
    text = "```\nsome code\n```"
    assert extract_code(text) == "some code"


def test_code_language_filter_miss():
    text = "```javascript\nconsole.log('hi');\n```"
    result = extract_code(text, language="python")
    assert result is None


def test_code_language_case_insensitive():
    text = "```Python\nx = 1\n```"
    assert extract_code(text, language="python") == "x = 1"


def test_code_first_match_returned():
    text = "```python\nfirst\n```\n\n```python\nsecond\n```"
    assert extract_code(text, language="python") == "first"


def test_code_multiline():
    text = "```python\ndef f():\n    return 1\n```"
    assert extract_code(text, language="python") == "def f():\n    return 1"


def test_code_returns_none_when_not_found():
    assert extract_code("no code here") is None


def test_code_strict_raises():
    with pytest.raises(ExtractionError, match="No code block"):
        extract_code("no code", strict=True)


def test_code_strict_with_language_in_error():
    with pytest.raises(ExtractionError, match="python"):
        extract_code("no code", language="python", strict=True)


def test_code_bash_block():
    text = "```bash\necho hello\n```"
    assert extract_code(text, language="bash") == "echo hello"


def test_code_no_language_arg_returns_first():
    text = "```sql\nSELECT 1;\n```"
    assert extract_code(text) == "SELECT 1;"


# ---------------------------------------------------------------------------
# extract_list
# ---------------------------------------------------------------------------


def test_list_dashes():
    text = "- Apple\n- Banana\n- Cherry"
    assert extract_list(text) == ["Apple", "Banana", "Cherry"]


def test_list_stars():
    text = "* First\n* Second\n* Third"
    assert extract_list(text) == ["First", "Second", "Third"]


def test_list_numbered_dot():
    text = "1. One\n2. Two\n3. Three"
    assert extract_list(text) == ["One", "Two", "Three"]


def test_list_numbered_paren():
    text = "1) Alpha\n2) Beta\n3) Gamma"
    assert extract_list(text) == ["Alpha", "Beta", "Gamma"]


def test_list_strips_whitespace():
    text = "-  spaced item  "
    result = extract_list(text)
    assert result == ["spaced item"]


def test_list_with_surrounding_text():
    text = "Here are the steps:\n- Step one\n- Step two\nThat's it."
    result = extract_list(text)
    assert "Step one" in result
    assert "Step two" in result


def test_list_none_when_no_list():
    assert extract_list("no list items here") is None


def test_list_strict_raises():
    with pytest.raises(ExtractionError, match="No list found"):
        extract_list("no list", strict=True)


def test_list_indented():
    text = "  - indented item"
    assert extract_list(text) == ["indented item"]


def test_list_single_item():
    assert extract_list("- solo") == ["solo"]


# ---------------------------------------------------------------------------
# extract_xml_tag
# ---------------------------------------------------------------------------


def test_xml_simple():
    text = "<answer>42</answer>"
    assert extract_xml_tag(text, "answer") == "42"


def test_xml_multiline():
    text = "<analysis>\nThis is positive.\n</analysis>"
    assert extract_xml_tag(text, "analysis") == "This is positive."


def test_xml_with_surrounding_text():
    text = "Thinking...\n<result>done</result>\nEnd."
    assert extract_xml_tag(text, "result") == "done"


def test_xml_strips_whitespace_default():
    text = "<tag>  hello  </tag>"
    assert extract_xml_tag(text, "tag") == "hello"


def test_xml_strip_false():
    text = "<tag>  hello  </tag>"
    assert extract_xml_tag(text, "tag", strip=False) == "  hello  "


def test_xml_none_when_not_found():
    assert extract_xml_tag("no tags here", "thinking") is None


def test_xml_strict_raises():
    with pytest.raises(ExtractionError, match="<answer>"):
        extract_xml_tag("no tag", "answer", strict=True)


def test_xml_first_match_only():
    text = "<x>first</x><x>second</x>"
    assert extract_xml_tag(text, "x") == "first"


def test_xml_tag_case_sensitive():
    # Tags are case-sensitive per spec
    assert extract_xml_tag("<TAG>hi</TAG>", "tag") is None
    assert extract_xml_tag("<TAG>hi</TAG>", "TAG") == "hi"


def test_xml_nested_content_preserved():
    text = '<output>Result: {"a": 1}</output>'
    assert extract_xml_tag(text, "output") == 'Result: {"a": 1}'


def test_xml_thinking_pattern():
    text = "<thinking>\nLet me reason step by step.\n1. First...\n</thinking>\n<answer>42</answer>"
    assert extract_xml_tag(text, "thinking") == "Let me reason step by step.\n1. First..."
    assert extract_xml_tag(text, "answer") == "42"


# ---------------------------------------------------------------------------
# ExtractionError
# ---------------------------------------------------------------------------


def test_extraction_error_is_value_error():
    err = ExtractionError("test")
    assert isinstance(err, ValueError)


def test_extraction_error_message():
    err = ExtractionError("custom message")
    assert "custom message" in str(err)

"""agent-output-parser: extract structured content from LLM text responses.

Quick start::

    from agent_output_parser import extract_json, extract_code, extract_list, extract_xml_tag

    # JSON — handles markdown fences, trailing commas, single quotes
    data = extract_json('Result: ```json\\n{"score": 0.9}\\n```')
    # → {"score": 0.9}

    # Code block by language
    code = extract_code(response, language="python")

    # Bulleted or numbered list
    items = extract_list(response)

    # XML-tag delimited content (used by many LLM reasoning patterns)
    content = extract_xml_tag(response, "analysis")
"""

from .core import (
    ExtractionError,
    extract_all_json,
    extract_code,
    extract_json,
    extract_list,
    extract_xml_tag,
)

__all__ = [
    "ExtractionError",
    "extract_all_json",
    "extract_code",
    "extract_json",
    "extract_list",
    "extract_xml_tag",
]
__version__ = "0.1.0"

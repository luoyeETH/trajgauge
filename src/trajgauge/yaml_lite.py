"""Structured YAML/JSON loader with a pure-stdlib YAML subset fallback.

Uses `PyYAML` (`yaml.safe_load`) automatically when installed, and transparently
falls back to a deterministic zero-dependency YAML parser covering the full
declarative contract syntax (mappings, sequences, nested list items, flow
collections, quoted/unquoted scalars, block strings, and comments).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_SCI_RE = re.compile(r"^[+-]?[0-9]+[eE][+-]?[0-9]+$")


class YamlParseError(ValueError):
    """Raised when a YAML/JSON contract cannot be parsed."""


def load_yaml_or_json(text: str, *, force_fallback: bool = False) -> Any:
    """Parse JSON or YAML text into native Python objects."""
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped[0] in ("{", "["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    if not force_fallback:
        try:
            import yaml  # type: ignore[import-untyped]

            parsed = yaml.safe_load(text)
            return {} if parsed is None else parsed
        except ImportError:
            pass
        except Exception as exc:  # pragma: no cover - PyYAML syntax error
            raise YamlParseError(f"YAML parse error: {exc}") from exc

    return parse_yaml_lite(text)


def load_structured_file(path: str | Path, *, force_fallback: bool = False) -> Any:
    """Read and parse a YAML or JSON file from disk."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        return json.loads(text)
    return load_yaml_or_json(text, force_fallback=force_fallback)


def _strip_comment(line: str) -> str:
    """Remove trailing `#` comment outside single or double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_key_value(content: str) -> tuple[str, str] | None:
    """Split `key: value` outside quotes and flow brackets."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(depth - 1, 0)
            elif ch == ":" and depth == 0:
                if idx + 1 == len(content) or content[idx + 1].isspace():
                    key = content[:idx].strip()
                    val = content[idx + 1 :].strip()
                    return key, val
    return None


def _split_flow_items(inner: str) -> list[str]:
    """Split comma-separated items in a flow list or dict."""
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth = max(depth - 1, 0)
                buf.append(ch)
            elif ch == "," and depth == 0:
                token = "".join(buf).strip()
                if token:
                    items.append(token)
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar or inline flow collection."""
    s = raw.strip()
    if not s:
        return None

    # Double-quoted string
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]

    # Single-quoted string
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")

    # Flow sequence
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_flow_items(inner)]

    # Flow mapping
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        result: dict[str, Any] = {}
        for part in _split_flow_items(inner):
            kv = _split_key_value(part)
            if kv is None:
                raise YamlParseError(f"Invalid flow mapping entry: {part!r}")
            k_raw, v_raw = kv
            key = str(_parse_scalar(k_raw))
            result[key] = _parse_scalar(v_raw)
        return result

    lower = s.lower()
    if lower in ("null", "~"):
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s) or _SCI_RE.match(s):
        return float(s)
    return s


def _unquote_key(raw_key: str) -> str:
    val = _parse_scalar(raw_key)
    return "" if val is None else str(val)


def parse_yaml_lite(text: str) -> Any:
    """Pure-stdlib YAML subset parser supporting contract & config documents."""
    raw_lines = text.splitlines()
    # Store tuples of (line_no, indent, stripped_content, raw_line)
    tokens: list[tuple[int, int, str, str]] = []
    for line_no, raw in enumerate(raw_lines, start=1):
        if raw.strip() in ("---", "..."):
            continue
        cleaned = _strip_comment(raw)
        if not cleaned.strip():
            continue
        leading_ws = len(cleaned) - len(cleaned.lstrip(" \t"))
        if "\t" in cleaned[:leading_ws]:
            raise YamlParseError(f"Line {line_no}: tabs are not allowed for indentation")
        indent = leading_ws
        tokens.append((line_no, indent, cleaned[indent:], raw))

    if not tokens:
        return {}

    def parse_block_scalar(start_idx: int, parent_indent: int, style: str) -> tuple[str, int]:
        """Collect indented block string for `|` or `>`."""
        first_line_no = tokens[start_idx - 1][0]
        # Walk raw_lines directly so blank lines inside block scalars are preserved
        collected: list[str] = []
        block_indent: int | None = None
        last_raw_line = first_line_no
        for raw_idx in range(first_line_no, len(raw_lines)):
            raw_line = raw_lines[raw_idx]
            if not raw_line.strip():
                collected.append("")
                last_raw_line = raw_idx + 1
                continue
            cur_indent = len(raw_line) - len(raw_line.lstrip(" "))
            if cur_indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = cur_indent
            collected.append(raw_line[block_indent:] if len(raw_line) >= block_indent else "")
            last_raw_line = raw_idx + 1

        # Advance token index past lines consumed by block scalar
        next_idx = start_idx
        while next_idx < len(tokens) and tokens[next_idx][0] <= last_raw_line:
            next_idx += 1

        while collected and collected[-1] == "":
            collected.pop()
        if style.startswith(">"):
            return " ".join(part.strip() for part in collected), next_idx
        return "\n".join(collected), next_idx

    def parse_node(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return None, idx
        _, indent, content, _ = tokens[idx]
        if indent < min_indent:
            return None, idx
        if content == "-" or content.startswith("- "):
            return parse_sequence(idx, indent)
        if _split_key_value(content) is not None:
            return parse_mapping(idx, indent)
        return _parse_scalar(content), idx + 1

    def parse_sequence(idx: int, seq_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        while idx < len(tokens):
            line_no, indent, content, _ = tokens[idx]
            if indent < seq_indent:
                break
            if indent > seq_indent:
                raise YamlParseError(f"Line {line_no}: unexpected indentation in sequence")
            if not (content == "-" or content.startswith("- ")):
                break

            rest = content[2:].strip() if content.startswith("- ") else ""
            idx += 1

            if not rest:
                if idx < len(tokens) and tokens[idx][1] > seq_indent:
                    val, idx = parse_node(idx, seq_indent + 1)
                    items.append(val)
                else:
                    items.append(None)
                continue

            if rest in ("|", "|-", ">", ">-"):
                val, idx = parse_block_scalar(idx, seq_indent, rest)
                items.append(val)
                continue

            # Inline mapping inside sequence item: `- tool: read_file`
            kv = _split_key_value(rest)
            if kv is not None:
                item_indent = seq_indent + 2
                item_map: dict[str, Any] = {}
                k_raw, v_raw = kv
                key = _unquote_key(k_raw)
                if v_raw in ("|", "|-", ">", ">-"):
                    item_map[key], idx = parse_block_scalar(idx, item_indent, v_raw)
                elif v_raw == "":
                    if idx < len(tokens) and tokens[idx][1] > item_indent:
                        item_map[key], idx = parse_node(idx, item_indent + 1)
                    elif idx < len(tokens) and tokens[idx][1] == item_indent and (
                        tokens[idx][2] == "-" or tokens[idx][2].startswith("- ")
                    ):
                        item_map[key], idx = parse_sequence(idx, item_indent)
                    else:
                        item_map[key] = None
                else:
                    item_map[key] = _parse_scalar(v_raw)

                # Consume sibling keys belonging to this same list-item mapping
                if idx < len(tokens) and tokens[idx][1] >= item_indent:
                    extra_indent = tokens[idx][1]
                    if _split_key_value(tokens[idx][2]) is not None:
                        extra_map, idx = parse_mapping(idx, extra_indent)
                        item_map.update(extra_map)
                items.append(item_map)
            else:
                items.append(_parse_scalar(rest))
        return items, idx

    def parse_mapping(idx: int, map_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            line_no, indent, content, _ = tokens[idx]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise YamlParseError(f"Line {line_no}: unexpected indentation in mapping")
            if content == "-" or content.startswith("- "):
                break

            kv = _split_key_value(content)
            if kv is None:
                raise YamlParseError(f"Line {line_no}: expected 'key: value', got {content!r}")
            k_raw, v_raw = kv
            key = _unquote_key(k_raw)
            idx += 1

            if v_raw in ("|", "|-", ">", ">-"):
                mapping[key], idx = parse_block_scalar(idx, map_indent, v_raw)
            elif v_raw == "":
                if idx < len(tokens) and tokens[idx][1] > map_indent:
                    mapping[key], idx = parse_node(idx, map_indent + 1)
                elif idx < len(tokens) and tokens[idx][1] == map_indent and (
                    tokens[idx][2] == "-" or tokens[idx][2].startswith("- ")
                ):
                    mapping[key], idx = parse_sequence(idx, map_indent)
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar(v_raw)
        return mapping, idx

    result, _ = parse_node(0, tokens[0][1])
    return result

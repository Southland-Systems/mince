from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit, urlunsplit

import json_repair
from openai import APIConnectionError

APP_DIR = Path.home() / ".local/state/mince"
STATE_DIR = APP_DIR / "state"
TIKTOKEN_CACHE_DIR = APP_DIR / "tiktoken"
os.environ["TIKTOKEN_CACHE_DIR"] = str(TIKTOKEN_CACHE_DIR)

import tiktoken

DEFAULT_RETRY_COUNT = 3
API_RETRY_MAX_DELAY_SECONDS = 8
FILE_CONTEXT_TOKEN_LIMIT_ERROR = (
    "TOKEN LIMIT EXCEEDED: file could not be loaded"
)
STATE_SESSION_ARTIFACT = "request_files"
STATE_RESUME_SESSION_ARTIFACT = "resume_session"
STATE_RESUME_SESSION_TURN_ARTIFACT = "resume_session_turn"

AUDIO_MIME_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
}
AUDIO_INLINE_DATA_URL_LIMIT = 50 * 1024 * 1024


def validate_storage_name(name: str, label: str = "name") -> str:
    name = name.strip()
    if (
        not name
        or name in (".", "..")
        or any(character in name for character in ("/", "\\"))
        or any(ord(character) < 32 for character in name)
    ):
        raise ValueError(f"invalid {label}")
    return name


def read_json_document(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"cannot read {label} {path} ({exc})") from exc


def write_json_document(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def read_text_preserving_line_endings(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as file:
        return file.read()


def read_file(path: Path, *, raise_errors: bool = False) -> str:
    try:
        return read_text_preserving_line_endings(path)
    except UnicodeDecodeError:
        return path.read_bytes().decode("utf-8", errors="replace")
    except Exception as exc:
        if raise_errors:
            raise
        return f"ERROR: cannot read file {path} ({exc})"


def load_file_data_url(
    path: Path,
    mime_type: str,
    label: str,
    *,
    max_url_size: int | None = None,
) -> str:
    prefix = f"data:{mime_type};base64,"
    try:
        if max_url_size is None:
            content = path.read_bytes()
        else:
            max_bytes = (max_url_size - len(prefix)) // 4 * 3
            with path.open("rb") as file:
                content = file.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise ValueError(
                    f"inline data URL exceeds {max_url_size // (1024 * 1024)} MiB"
                )
        base64_data = base64.b64encode(content).decode("ascii")
    except Exception as exc:
        raise ValueError(f"cannot read {label} {path} ({exc})") from exc
    return f"{prefix}{base64_data}"


def load_image_urls(file_paths: list[Path]) -> tuple[str, ...]:
    return tuple(
        load_file_data_url(
            path, mimetypes.guess_type(path.name)[0] or "image/webp", "image"
        )
        for path in file_paths
    )


def load_audio_urls(file_paths: list[Path]) -> tuple[str, ...]:
    audio_urls: list[str] = []
    for path in file_paths:
        mime_type = AUDIO_MIME_TYPES.get(path.suffix.lower())
        if mime_type is None:
            raise ValueError(
                f"unsupported audio format: {path}; "
                "use WAV, MP3, M4A, WebM, or Ogg "
                "(raw PCM requires sample-rate metadata)"
            )
        audio_urls.append(load_file_data_url(
            path, mime_type, "audio",
            max_url_size=AUDIO_INLINE_DATA_URL_LIMIT,
        ))
    return tuple(audio_urls)


def append_suffix_to_path(original_path: Path, suffix: str) -> Path:
    return original_path.with_name(original_path.name + suffix)


def read_files_list(
    paths: Path | list[Path],
) -> list[str]:
    list_paths = paths if isinstance(paths, list) else [paths]
    files: list[str] = []
    for list_path in list_paths:
        try:
            lines = list_path.read_text(encoding="utf-8").splitlines()
        except Exception as exc:
            raise ValueError(
                f"cannot read files list {list_path} ({exc})"
            ) from exc

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            files.append(line)
    return files


def coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def is_integer(value: Any, minimum: int = 0) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
    )


def number_lines(text: str) -> str:
    return "".join(
        f"{i} {line}"
        for i, line in enumerate(text.splitlines(keepends=True), start=1)
    )


def token_encoding_for_model(model: str) -> Any:
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        return tiktoken.get_encoding("o200k_base")


def quote_tag_attribute(value: Any) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def file_context_relative_path_attribute(path: str) -> str:
    if not path or path == "/proc/self/stdin":
        return ""
    try:
        relative_path = Path(os.path.abspath(path)).relative_to(Path.cwd())
    except (OSError, ValueError):
        return ""
    return f" relative_path={quote_tag_attribute(relative_path.as_posix())}"


def file_context_id(path: str, file_context_ids: dict[str, int]) -> int:
    if path not in file_context_ids:
        file_context_ids[path] = max(file_context_ids.values(), default=-1) + 1
    return file_context_ids[path]


def file_context_attributes(section: str) -> dict[str, str] | None:
    header, separator, _ = section.partition("\n")
    if (
        not separator
        or not header.startswith("<file ")
        or not header.endswith(">")
    ):
        return None
    attribute_text = header[len("<file "):-1].strip()
    pattern = re.compile(
        r"""([A-Za-z_][A-Za-z0-9_]*)=("(?:[^"\\]|\\.)*"|'[^']*'|[^\s'"]+)(?:\s+|$)"""
    )
    attributes: dict[str, str] = {}
    position = 0
    while position < len(attribute_text):
        match = pattern.match(attribute_text, position)
        if match is None:
            return None
        name, attribute_value = match.groups()
        if name in attributes:
            return None
        try:
            if attribute_value.startswith('"'):
                attribute_value = json.loads(attribute_value)
            elif attribute_value.startswith("'"):
                attribute_value = attribute_value[1:-1]
        except ValueError:
            return None
        attributes[name] = attribute_value
        position = match.end()
    return attributes


def file_context_path(section: str) -> str | None:
    attributes = file_context_attributes(section)
    if attributes is None:
        return None
    path = attributes.get("path")
    total_lines = attributes.get("total_lines")
    if (
        not path
        or attributes.get("encoding") != "utf-8"
        or not attributes.get("line_ending")
        or total_lines is None
        or not total_lines.isascii()
        or not total_lines.isdigit()
    ):
        return None
    return path


def parse_file_contexts(output: str) -> tuple[tuple[str, str], ...] | None:
    contexts: list[tuple[str, str]] = []
    position = 0
    while position < len(output):
        closing_position = output.find("\n</file>", position)
        while closing_position != -1:
            after_closing = closing_position + len("\n</file>")
            if (
                after_closing == len(output)
                or output.startswith("\n<file ", after_closing)
            ):
                section = output[position:after_closing]
                path = file_context_path(section)
                if path is None:
                    return None
                contexts.append((path, section))
                if after_closing == len(output):
                    return tuple(contexts)
                position = after_closing + 1
                break
            closing_position = output.find(
                "\n</file>", closing_position + 1
            )
        else:
            return None
    return tuple(contexts) or None


def resolve_context_file_paths(file_names: list[str]) -> list[Path]:
    return [
        Path(file_name) if file_name == "-" else Path(file_name).expanduser().resolve()
        for file_name in file_names
    ]


def format_context_entry(
    name: str,
    content: str,
    model: str = "",
    attributes: str = "",
    include_token_count: bool = True,
) -> str:
    token_count_attribute = (
        f" token_count='{len(token_encoding_for_model(model).encode(content))}'"
        if include_token_count
        else ""
    )
    return (
        f"<{name}{attributes}{token_count_attribute}>\n"
        f"{content}</{name}>"
    )


def truncate_text_to_tokens(
    text: str,
    model: str,
    max_tokens: int,
    *,
    fits_context: Callable[[str], bool] | None = None,
    marker: str = "\n[... shell output truncated ...]\n",
) -> str:
    if max_tokens <= 0 or not text:
        return ""
    encoding = token_encoding_for_model(model)
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens and (
        fits_context is None or fits_context(text)
    ):
        return text
    lower = 0
    upper = min(len(tokens) - 1, max_tokens)
    best = ""
    while lower <= upper:
        midpoint = (lower + upper) // 2
        prefix_tokens = (midpoint + 1) // 2
        suffix_tokens = midpoint // 2
        candidate = (
            encoding.decode(tokens[:prefix_tokens], errors="ignore")
            + marker
            + (
                encoding.decode(tokens[-suffix_tokens:], errors="ignore")
                if suffix_tokens
                else ""
            )
        )
        if len(encoding.encode(candidate)) <= max_tokens and (
            fits_context is None or fits_context(candidate)
        ):
            best = candidate
            lower = midpoint + 1
        else:
            upper = midpoint - 1
    return best


def clean_json_response(raw: str) -> str:
    return re.sub(r'^(?:<\|[^|]+\|>).+(?:<\|message\|>)', '', raw).strip()


def parse_json_response(
    raw: str,
    response_json_repair: bool = False,
) -> Any:
    cleaned = clean_json_response(raw)
    if response_json_repair:
        return json_repair.loads(cleaned)
    return json.loads(cleaned)


def pretty_json(raw: str, response_json_repair: bool = False) -> str:
    return json.dumps(
        parse_json_response(raw, response_json_repair),
        indent=2,
        ensure_ascii=False,
    )


def format_loaded_content_files(context: str) -> str:
    paths = dict.fromkeys(
        os.path.abspath(path)
        for path, section in parse_file_contexts(context) or ()
        if not (file_context_attributes(section) or {}).get("error")
    )
    return format_context_entry(
        "loaded_content_files",
        "".join(f"{path} | {os.path.relpath(path)}\n" for path in paths),
        attributes=' line_format="full_file_path | relative_file_path"',
        include_token_count=False,
    )


def edit_text(text: str, suffix: str = ".txt") -> str:
    editor = os.environ.get("EDITOR", "").strip() or "vi"
    editor_command = shlex.split(editor)
    if not editor_command:
        editor_command = ["vi"]
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(text)
        subprocess.run([*editor_command, str(temporary_path)], check=True)
        return temporary_path.read_text(encoding="utf-8")
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


@dataclass(frozen=True)
class ModelSettings:
    model: str
    api_key: str
    openai_base_url: str
    openai_proxy: str
    openai_organization: str
    openai_project: str
    response_verbosity: str
    temperature: float | None
    top_p: float | None
    max_output_tokens: int
    openai_service_tier: str
    openai_reasoning: str | None
    reasoning_mode: str
    extra_body: dict[str, Any]
    llm_timeout: int
    safety_identifier: Any
    api_log: bool
    retry: int = DEFAULT_RETRY_COUNT
    explicit_prompt_cache: bool = False
    response_json_repair: bool = False
    background: bool = False
    background_window: str = "soonest"


@dataclass(frozen=True)
class ModelRequestSettings:
    model_settings: ModelSettings
    token_limit: int
    token_cost: tuple[float, float] | None


class ModelResponseError(ValueError):
    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def response_field(value: Any, name: str, default: Any = None) -> Any:
    return (
        value.get(name, default)
        if isinstance(value, dict)
        else getattr(value, name, default)
    )


def model_response_error(error: Any, fallback: str) -> ModelResponseError:
    code = response_field(error, "code")
    message = response_field(error, "message") or fallback
    return ModelResponseError(
        f"{code}: {message}" if code else str(message),
        retryable=not code or code in (
            "server_error", "rate_limit_exceeded", "vector_store_timeout",
        ),
    )


def validate_model_response(
    response_obj: Any,
    *,
    require_completed: bool = False,
) -> None:
    if response_obj is None:
        raise ModelResponseError("Model returned no response")
    error = response_field(response_obj, "error")
    if error is not None:
        raise model_response_error(error, "Model response failed")
    status = response_field(response_obj, "status")
    incomplete_details = response_field(response_obj, "incomplete_details")
    if status == "incomplete" or incomplete_details is not None:
        reason = response_field(incomplete_details, "reason") or "unknown"
        message = f"Model response is incomplete: {reason}"
        if reason == "max_output_tokens":
            message = (
                "Model response is incomplete because the output token limit "
                "(max_output_tokens, including reasoning tokens) was reached. "
                "Increase --max-output-tokens, reduce reasoning effort, or "
                "request a shorter response."
            )
        raise ModelResponseError(message)
    if status != "completed" and (require_completed or status is not None):
        raise ModelResponseError(
            f"Model response did not complete (status={status})",
            retryable=status != "cancelled",
        )
    output_items = response_field(response_obj, "output", [])
    if not isinstance(output_items, (list, tuple)):
        raise ModelResponseError("Model response output must be an array")
    for item in output_items:
        if response_field(item, "type") != "message":
            continue
        if response_field(item, "status") not in (None, "completed"):
            raise ModelResponseError("Model response contains an unfinished message")
        content_items = response_field(item, "content", []) or ()
        if not isinstance(content_items, (list, tuple)):
            raise ModelResponseError(
                "Model response message content must be an array"
            )
        for content in content_items:
            if response_field(content, "type") == "refusal":
                refusal = response_field(content, "refusal", "")
                raise ModelResponseError(
                    f"Model refused the request: {refusal}"
                    if refusal
                    else "Model refused the request",
                    retryable=False,
                )


def response_text_parts(content: Any, content_type: str) -> list[str]:
    if not isinstance(content, (list, tuple)):
        return []
    texts: list[str] = []
    for part in content:
        if response_field(part, "type") != content_type:
            continue
        text = response_field(part, "text")
        if isinstance(text, str) and text:
            texts.append(text)
    return texts


def response_output_text(response_obj: Any) -> str:
    output_text = response_field(response_obj, "output_text")
    if isinstance(output_text, str) and output_text:
        return output_text
    output_items = response_field(response_obj, "output", [])
    if not isinstance(output_items, (list, tuple)):
        return ""
    return "".join(
        text
        for item in output_items
        if response_field(item, "type") == "message"
        for text in response_text_parts(
            response_field(item, "content", []), "output_text"
        )
    )


def format_response_output(
    response_text: str,
    reasoning: str,
    print_reasoning: bool,
) -> str:
    if print_reasoning:
        return f"<think>\n{reasoning}\n</think>\n\n{response_text}"
    return response_text


def format_model_response_log(
    response_text: str,
    reasoning: str,
    response_tag: str = "response",
) -> str:
    reasoning_tag = (
        "reasoning"
        if response_tag == "response"
        else f"{response_tag}_reasoning"
    )
    reasoning_block = (
        f"<{reasoning_tag}>\n{reasoning}\n</{reasoning_tag}>\n"
        if reasoning
        else ""
    )
    return (
        f"{reasoning_block}"
        f"<{response_tag}>\n{response_text}\n</{response_tag}>\n"
    )


def response_log_text(response_obj: Any) -> str:
    output_items = response_field(response_obj, "output", [])
    if not isinstance(output_items, (list, tuple)):
        return response_output_text(response_obj)
    blocks: list[str] = []
    text_parts: list[str] = []
    has_structured_output = False
    for item in output_items:
        item_type = response_field(item, "type")
        if item_type == "message":
            content_items = response_field(item, "content", [])
            if not isinstance(content_items, (list, tuple)):
                continue
            for content in content_items:
                content_type = response_field(content, "type")
                if content_type == "output_text":
                    text = response_field(content, "text")
                    if isinstance(text, str):
                        text_parts.append(text)
                elif content_type == "refusal":
                    has_structured_output = True
                    if text_parts:
                        blocks.append("".join(text_parts))
                        text_parts.clear()
                    refusal = response_field(content, "refusal", "")
                    blocks.append(f"<refusal>\n{refusal}\n</refusal>")
        elif item_type == "function_call":
            has_structured_output = True
            if text_parts:
                blocks.append("".join(text_parts))
                text_parts.clear()
            arguments = response_field(item, "arguments", "")
            if not isinstance(arguments, str):
                arguments = json.dumps(
                    arguments, ensure_ascii=False, default=str
                )
            blocks.append(
                f"<function_call name={quote_tag_attribute(response_field(item, 'name', ''))} "
                f"call_id={quote_tag_attribute(response_field(item, 'call_id', ''))}>\n"
                f"{arguments}\n"
                "</function_call>"
            )
    if text_parts:
        blocks.append("".join(text_parts))
    if not has_structured_output:
        return response_output_text(response_obj)
    return "\n\n".join(blocks)


RESPONSE_TOKEN_KEYS = ("input_tokens", "output_tokens", "total_tokens")


def response_token_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    counts = {
        key: max(0, coerce_int(usage[key], 0))
        for key in RESPONSE_TOKEN_KEYS
        if key in usage
    }
    if "total_tokens" not in counts and all(
        key in counts for key in RESPONSE_TOKEN_KEYS[:2]
    ):
        counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    return counts


def response_cost_amounts(
    token_cost: tuple[float, float] | None,
    usage: dict[str, Any] | None,
) -> tuple[float, float, float] | None:
    counts = response_token_usage(usage)
    if token_cost is None or not all(
        key in counts for key in RESPONSE_TOKEN_KEYS[:2]
    ):
        return None
    input_cost = counts["input_tokens"] * token_cost[0] / 1_000_000
    output_cost = counts["output_tokens"] * token_cost[1] / 1_000_000
    return input_cost, output_cost, input_cost + output_cost


def format_response_cost_line(
    costs: tuple[float, float, float] | None,
) -> str | None:
    if costs is None:
        return None
    input_cost, output_cost, total_cost = costs
    return f"response_cost={input_cost:.4f}:{output_cost:.4f}:{total_cost:.4f}"


def usage_to_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if hasattr(usage, "dict"):
        return usage.dict()
    return {"raw": str(usage)}


def append_session_log(
    log_path: Path | None,
    text: str,
    enabled: bool = True,
) -> None:
    if not enabled or log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(text)


def log_api_request_event(error_logger: Any, message: str) -> None:
    if error_logger is None:
        return
    try:
        error_logger(
            "<api_retry>\n"
            f"{message}\n"
            "</api_retry>\n"
        )
    except Exception as exc:
        print(
            f"ERROR: Failed to log API request event: {exc}",
            file=sys.stderr,
        )


def emit_stats(
    statsline: str,
    logger: Callable[[str], None],
    tag: str = "response_stats",
    *,
    verbose: bool = True,
) -> None:
    logger(f"<{tag}>\n{statsline}\n</{tag}>\n")
    if verbose:
        print(statsline, file=sys.stderr)


@dataclass
class CumulativeStats:
    processing_time: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    enabled: bool = False
    token_cost: tuple[float, float] | None = None
    log_path: Path | None = None
    log_enabled: bool = False
    costs: tuple[float, float, float] | None = (0.0, 0.0, 0.0)
    _pending_stats: list[CumulativeStats] = field(default_factory=list, repr=False)
    _lock: Any = field(default_factory=threading.RLock, repr=False)

    def as_dict(self, *, include_pending: bool = False) -> dict[str, Any]:
        with self._lock:
            snapshot = {
                "processing_time": self.processing_time,
                "usage": self.usage.copy(),
                "costs": self.costs,
            }
            if not include_pending or not self._pending_stats:
                return snapshot
            totals = CumulativeStats(**snapshot)
            for stats in self._pending_stats:
                totals.merge(stats)
            return totals.as_dict()

    def restore(self, value: Any) -> None:
        if not isinstance(value, dict) or set(value) != {
            "processing_time", "usage", "costs",
        }:
            raise ValueError("invalid saved cumulative statistics")
        from mceconfig import parse_optional_float

        processing_time = parse_optional_float(value["processing_time"])
        if processing_time is None or processing_time < 0:
            raise ValueError("invalid saved cumulative processing time")
        usage = value["usage"]
        if (
            not isinstance(usage, dict)
            or not set(usage).issubset(RESPONSE_TOKEN_KEYS)
            or any(not is_integer(count) for count in usage.values())
        ):
            raise ValueError("invalid saved cumulative token usage")
        costs = value["costs"]
        if costs is not None:
            if not isinstance(costs, (list, tuple)) or len(costs) != 3:
                raise ValueError("invalid saved cumulative costs")
            costs = tuple(parse_optional_float(cost) for cost in costs)
            if any(cost is None or cost < 0 for cost in costs):
                raise ValueError("invalid saved cumulative costs")
        with self._lock:
            self.processing_time = processing_time
            self.usage = response_token_usage(usage)
            self.costs = costs

    def _add(
        self,
        processing_time: float,
        usage: dict[str, Any] | None,
        costs: tuple[float, float, float] | None,
    ) -> None:
        with self._lock:
            self.processing_time += processing_time
            usage = response_token_usage(usage)
            for key, count in usage.items():
                self.usage[key] = self.usage.get(key, 0) + count
            if self.costs is not None:
                if costs is not None:
                    self.costs = (
                        self.costs[0] + costs[0],
                        self.costs[1] + costs[1],
                        self.costs[2] + costs[2],
                    )
                elif usage:
                    self.costs = None

    def add(
        self,
        processing_time: float,
        usage: dict[str, Any] | None,
        token_cost: tuple[float, float] | None,
    ) -> None:
        self._add(
            processing_time, usage, response_cost_amounts(token_cost, usage)
        )

    def merge(self, stats: CumulativeStats) -> None:
        snapshot = stats.as_dict(include_pending=True)
        self._add(
            snapshot["processing_time"], snapshot["usage"], snapshot["costs"]
        )

    def track_pending(self, stats: CumulativeStats) -> None:
        if stats is self:
            raise ValueError("cumulative statistics cannot track themselves")
        with self._lock:
            if not any(entry is stats for entry in self._pending_stats):
                self._pending_stats.append(stats)

    def merge_pending(self, stats: CumulativeStats) -> None:
        with self._lock:
            if not any(entry is stats for entry in self._pending_stats):
                return
            self.merge(stats)
            self._pending_stats[:] = [
                entry for entry in self._pending_stats if entry is not stats
            ]

    def total_cost_line(self, name: str) -> str | None:
        if self.token_cost is None:
            return None
        costs = self.as_dict(include_pending=True)["costs"]
        return f"{name}={costs[2]:.4f}" if costs is not None else None

    def emit(self, *, verbose: bool = True) -> None:
        if not self.enabled:
            return
        snapshot = self.as_dict(include_pending=True)
        stats = [f"total_processing_time={int(snapshot['processing_time'])}s"]
        stats.extend(
            f"total_response_{key}={snapshot['usage'].get(key, 0)}"
            for key in RESPONSE_TOKEN_KEYS
        )
        response_cost = (
            format_response_cost_line(snapshot["costs"])
            if self.token_cost is not None
            else None
        )
        if response_cost is not None:
            stats.append(f"total_{response_cost}")
        emit_stats(
            " ".join(stats),
            partial(append_session_log, self.log_path, enabled=self.log_enabled),
            "cumulative_stats",
            verbose=verbose,
        )


def format_exception_message(
    exc: BaseException | str,
    *,
    include_type: bool = False,
) -> str:
    text = str(exc).strip()
    if isinstance(exc, APIConnectionError):
        details: list[str] = []
        request = getattr(exc, "request", None)
        if request is not None:
            url = urlsplit(str(request.url))
            endpoint = urlunsplit(
                (url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", "")
            )
            details.append(f"{request.method} {endpoint}")
        cause = exc.__cause__ or (
            exc.__context__ if not exc.__suppress_context__ else None
        )
        seen = {id(exc)}
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            cause_text = " ".join(str(cause).split())
            cause_detail = (
                f"{type(cause).__name__}: {cause_text}"
                if cause_text
                else type(cause).__name__
            )
            if cause_detail not in details:
                details.append(cause_detail)
            cause = cause.__cause__ or (
                cause.__context__ if not cause.__suppress_context__ else None
            )
        if len(seen) == 1:
            details.append("underlying connection cause unavailable")
        text = " ".join(text.split()) or type(exc).__name__
        text += f" ({'; '.join(details)})"
    if text:
        return f"{type(exc).__name__}: {text}" if include_type else text
    return type(exc).__name__ if isinstance(exc, BaseException) else ""


def validate_session_name(name: str) -> str:
    return validate_storage_name(name, "session name")


def parse_session_turn(value: str, option_name: str) -> int:
    try:
        turn = int(value)
    except ValueError as exc:
        raise ValueError(f"{option_name} TURN must be an integer") from exc
    if turn < 0:
        raise ValueError(f"{option_name} TURN must be non-negative")
    return turn


def state_turn_directories(state_session_dir: Path) -> list[tuple[int, Path]]:
    if not state_session_dir.is_dir():
        return []
    turn_dirs: list[tuple[int, Path]] = []
    for entry in state_session_dir.iterdir():
        if not entry.is_dir() or entry.is_symlink():
            continue
        try:
            turn = int(entry.name)
        except ValueError:
            continue
        if turn >= 0:
            turn_dirs.append((turn, entry))
    return turn_dirs


def state_turn_artifact_paths(
    turn_dir: Path,
    artifact_type: str,
    *,
    indexed_patterns: dict[str, str] | None = None,
) -> list[Path]:
    pattern = (indexed_patterns or {}).get(artifact_type)
    if pattern is not None:
        paths = sorted(
            (
                path for path in turn_dir.iterdir()
                if path.name == artifact_type
                or re.fullmatch(pattern, path.name) is not None
            ),
            key=lambda path: tuple(
                int(index) for index in re.findall(r"[0-9]+", path.name)
            ),
        )
        if paths:
            return paths
    return [turn_dir / artifact_type]


def state_artifact_last_modified_time(path: Path) -> int:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"state artifact does not exist: {path}")
    try:
        return int(path.stat().st_mtime)
    except Exception as exc:
        raise ValueError(
            f"cannot read state artifact last modified time {path} ({exc})"
        ) from exc


def read_state_artifact(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"state artifact does not exist: {path}")
    try:
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        raise ValueError(f"cannot read state artifact {path} ({exc})") from exc


def read_optional_state_artifact(path: Path) -> str | None:
    if not path.exists() and not path.is_symlink():
        return None
    return read_state_artifact(path)


def read_first_present_state_artifact(
    paths: tuple[Path, ...],
) -> tuple[Path, str] | None:
    for path in paths:
        text = read_optional_state_artifact(path)
        if text is not None:
            return path, text
    return None


def read_first_present_state_json_artifact(
    paths: tuple[Path, ...],
    invalid_message: str,
) -> tuple[Path, Any] | None:
    artifact = read_first_present_state_artifact(paths)
    if artifact is None:
        return None
    path, text = artifact
    try:
        return path, json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{invalid_message}: {path}") from exc


def state_session_chain(
    state_session_dir: Path,
) -> list[tuple[Path, int | None]]:
    sessions: list[tuple[Path, int | None]] = []
    seen_paths: set[Path] = set()
    maximum_turn: int | None = None
    while True:
        if state_session_dir.is_symlink() or not state_session_dir.is_dir():
            raise ValueError(f"state session does not exist: {state_session_dir}")
        resolved_path = state_session_dir.resolve()
        if resolved_path in seen_paths:
            raise ValueError(
                f"state session resume cycle detected at {state_session_dir}"
            )
        seen_paths.add(resolved_path)
        sessions.append((state_session_dir, maximum_turn))
        resume_session = read_optional_state_artifact(
            state_session_dir / STATE_RESUME_SESSION_ARTIFACT
        )
        if resume_session is None:
            return sessions
        resume_session_name = validate_session_name(resume_session)
        resume_turn_text = read_optional_state_artifact(
            state_session_dir / STATE_RESUME_SESSION_TURN_ARTIFACT
        )
        if resume_turn_text is not None:
            resume_turn = parse_session_turn(
                resume_turn_text, STATE_RESUME_SESSION_TURN_ARTIFACT
            )
            maximum_turn = (
                resume_turn
                if maximum_turn is None
                else min(maximum_turn, resume_turn)
            )
        state_session_dir = STATE_DIR / resume_session_name


def resumed_state_turn_directories(
    state_session_dir: Path,
) -> list[tuple[int, Path]]:
    if not state_session_dir.is_dir():
        return []
    turn_dirs: dict[int, Path] = {}
    for source_dir, maximum_turn in state_session_chain(state_session_dir):
        for turn, turn_dir in state_turn_directories(source_dir):
            if maximum_turn is None or turn <= maximum_turn:
                turn_dirs.setdefault(turn, turn_dir)
    return list(turn_dirs.items())


def iter_completed_state_turn_directories(
    state_session_dir: Path,
    maximum_turn: int | None = None,
    *,
    minimum_turn: int | None = None,
    required_file: str | tuple[str, ...] = "response",
    reverse: bool = False,
    indexed_patterns: dict[str, str] | None = None,
) -> Iterator[tuple[int, Path]]:
    required_files = (
        (required_file,) if isinstance(required_file, str) else required_file
    )
    for turn, entry in sorted(
        resumed_state_turn_directories(state_session_dir), reverse=reverse
    ):
        if (
            (minimum_turn is None or turn >= minimum_turn)
            and (maximum_turn is None or turn <= maximum_turn)
            and any(
                path.is_file() and not path.is_symlink()
                for artifact_type in required_files
                for path in state_turn_artifact_paths(
                    entry, artifact_type, indexed_patterns=indexed_patterns
                )
            )
        ):
            yield turn, entry


def next_state_turn_index(state_session_dir: Path) -> int:
    return max(
        (turn for turn, _ in resumed_state_turn_directories(state_session_dir)),
        default=-1,
    ) + 1


def last_completed_state_turn(
    state_session_dir: Path,
    turn: int | None = None,
    required_file: str | tuple[str, ...] = "response",
    *,
    indexed_patterns: dict[str, str] | None = None,
) -> Path:
    if state_session_dir.is_symlink() or not state_session_dir.is_dir():
        raise ValueError(f"state session does not exist: {state_session_dir}")
    if turn is not None and turn < 0:
        raise ValueError("session turn must be non-negative")
    completed_turn = next(
        iter_completed_state_turn_directories(
            state_session_dir,
            maximum_turn=turn,
            minimum_turn=turn,
            required_file=required_file,
            reverse=True,
            indexed_patterns=indexed_patterns,
        ),
        None,
    )
    if completed_turn is not None:
        return completed_turn[1]
    if turn is not None:
        raise ValueError(
            f"state session has no completed turn {turn}: {state_session_dir}"
        )
    raise ValueError(f"state session has no completed turns: {state_session_dir}")


def state_turn_directory(state_session_dir: Path, turn: int | None) -> Path:
    if turn is None:
        return last_completed_state_turn(state_session_dir)
    turn_dir = dict(resumed_state_turn_directories(state_session_dir)).get(turn)
    if turn_dir is None:
        raise ValueError(
            f"state session has no turn {turn}: {state_session_dir}"
        )
    return turn_dir


def is_completed_encrypted_reasoning_item(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and value.get("type") == "reasoning"
        and value.get("status") in (None, "completed")
        and isinstance(value.get("encrypted_content"), str)
        and bool(value["encrypted_content"])
    )


def load_state_reasoning_items(turn_dir: Path) -> tuple[dict[str, Any], ...]:
    artifact = read_first_present_state_json_artifact(
        (turn_dir / "response_reasoning_encrypted_content",),
        "encrypted reasoning must contain JSON",
    )
    if artifact is None:
        return ()
    artifact_path, items = artifact
    if not isinstance(items, list) or any(
        not is_completed_encrypted_reasoning_item(item) for item in items
    ):
        raise ValueError(f"invalid encrypted reasoning items: {artifact_path}")
    return tuple(items)


def file_checksum(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reused_session_files(state_session_dir: Path) -> list[tuple[str, str]]:
    request_files_path = state_session_dir / STATE_SESSION_ARTIFACT
    for source_dir, _ in state_session_chain(state_session_dir):
        artifact_path = source_dir / STATE_SESSION_ARTIFACT
        if artifact_path.exists() or artifact_path.is_symlink():
            request_files_path = artifact_path
            break
    if not request_files_path.is_file():
        raise ValueError(f"state session has no request_files: {state_session_dir}")
    try:
        lines = read_state_artifact(request_files_path).splitlines()
    except Exception as exc:
        raise ValueError(
            f"cannot read reused session files {request_files_path} ({exc})"
        ) from exc
    files: list[tuple[str, str]] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        path_text, separator, checksum = line.rpartition(" ")
        if (
            not separator
            or not path_text
            or re.fullmatch(r"[0-9a-fA-F]{64}", checksum) is None
        ):
            raise ValueError(
                "reused session request_files entry must contain an "
                f"absolute path followed by a SHA-256 checksum: {line}"
            )
        path = Path(path_text)
        if not path.is_absolute():
            raise ValueError(
                f"reused session request_files contains non-absolute path: {path_text}"
            )
        files.append((str(path), checksum.lower()))
    return files


def verify_reused_session_files(file_records: list[tuple[str, str]]) -> None:
    mismatches: list[str] = []
    for path_text, expected_checksum in file_records:
        try:
            current_checksum = file_checksum(Path(path_text))
        except Exception as exc:
            mismatches.append(
                f"{path_text} (cannot read current file for checksum: {exc})"
            )
            continue
        if current_checksum != expected_checksum:
            mismatches.append(
                f"{path_text} (expected {expected_checksum}, "
                f"current {current_checksum})"
            )
    if mismatches:
        raise ValueError(
            "session context checksums do not match current files: "
            + "; ".join(mismatches)
        )


def _load_reused_session_turn_artifacts(
    state_session_dir: Path,
    turn: int | None,
    artifact_names: tuple[str, ...],
    missing_message: str,
) -> tuple[Path, dict[str, str]]:
    turn_dir = last_completed_state_turn(state_session_dir, turn)
    artifact_paths = {
        artifact_name: turn_dir / artifact_name
        for artifact_name in artifact_names
    }
    if any(
        path.is_symlink() or not path.is_file()
        for path in artifact_paths.values()
    ):
        raise ValueError(f"{missing_message}: {turn_dir}")
    artifacts = {
        artifact_name: read_state_artifact(path)
        for artifact_name, path in artifact_paths.items()
    }
    return turn_dir, artifacts


def load_reused_session_task(
    state_session_dir: Path,
    turn: int | None = None,
) -> str:
    _, artifacts = _load_reused_session_turn_artifacts(
        state_session_dir,
        turn,
        ("request_task",),
        "completed turn has no request_task",
    )
    return artifacts["request_task"]


def write_state_artifact(
    state_directory: Path,
    artifact_name: str,
    content: str,
) -> None:
    temporary_path = state_directory / f".{artifact_name}"
    try:
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(state_directory / artifact_name)
    finally:
        temporary_path.unlink(missing_ok=True)


def start_state_turn(
    state_session_dir: Path,
    turn: int,
    system_prompt: str,
    task: str,
    file_paths: list[Path],
    skip_missing_files: bool = False,
    request_text: str | None = None,
) -> Path:
    turn_dir = state_session_dir / str(turn)
    turn_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in (
        ("request_system_prompt", system_prompt),
        ("request_task", task),
    ):
        write_state_artifact(turn_dir, filename, content)
    if request_text is not None:
        write_state_artifact(turn_dir, "request", request_text)
    request_files_path = state_session_dir / STATE_SESSION_ARTIFACT
    if not request_files_path.exists():
        request_file_lines: list[str] = []
        for path in file_paths:
            if path == Path("-") or skip_missing_files and not path.exists():
                continue
            resolved_path = Path(path).resolve()
            request_file_lines.append(
                f"{resolved_path} {file_checksum(resolved_path)}"
            )
        try:
            with request_files_path.open("x", encoding="utf-8") as request_files:
                request_files.write("\n".join(request_file_lines))
        except FileExistsError:
            pass
    return turn_dir


def append_state_response_error(
    state_directory: Path,
    error: BaseException | str,
) -> None:
    detail = format_exception_message(error)
    append_session_log(
        state_directory / "response_error",
        f"ERROR: {detail or type(error).__name__}\n",
    )


def write_state_reasoning_items(
    turn_dir: Path,
    reasoning_items: tuple[dict[str, Any], ...],
) -> None:
    artifact_name = "response_reasoning_encrypted_content"
    if not reasoning_items:
        (turn_dir / artifact_name).unlink(missing_ok=True)
        return
    write_state_artifact(
        turn_dir, artifact_name, json.dumps(reasoning_items, ensure_ascii=False)
    )


def complete_state_turn(
    turn_dir: Path,
    reasoning: str,
    response: str,
    reasoning_items: tuple[dict[str, Any], ...] = (),
) -> None:
    write_state_artifact(turn_dir, "response_reasoning", reasoning)
    write_state_reasoning_items(turn_dir, reasoning_items)
    write_state_artifact(turn_dir, "response", response)


def __getattr__(name: str) -> Any:
    if name in (
        "ConfigAssignment",
        "ConfigStore",
        "ConfigValues",
        "PROMPT_EXPANSION_PATTERN",
        "ProfilePrompts",
        "PromptStore",
        "TaskFilePrompt",
        "_warn",
        "build_request_prompts",
        "coerce_bool",
        "estimate_request_tokens",
        "format_config_value",
        "format_instruction_section",
        "format_profile_interval",
        "format_request_text",
        "format_tools_context",
        "join_prompt_sections",
        "parse_backup_paths",
        "parse_bool",
        "parse_bool_or_string",
        "parse_config_files",
        "parse_config_integer",
        "parse_context_expires",
        "parse_filename_suffix",
        "parse_key_value_object",
        "parse_nonnegative_float",
        "parse_object_setting",
        "parse_optional_float",
        "parse_optional_float_range",
        "parse_profile_interval",
        "parse_prompt_file_definitions",
        "parse_retry_count",
        "parse_string",
        "parse_token_cost",
        "parse_turn_interval",
        "read_prompt_argument",
        "read_prompt_files",
        "resolve_optional_string_setting",
        "split_config_values",
        "split_schema_instructions",
        "validate_profile_name",
        "validate_prompt_name",
    ):
        import mceconfig

        return getattr(
            mceconfig, "parse_boolean" if name == "parse_bool" else name
        )
    if name in (
        "SHELL_COMMAND_ITEM_SCHEMAS",
        "SHELL_COMMAND_SCHEMA",
        "SHELL_FOLLOWUP_SCHEMA",
        "SHELL_OUTPUT_TOKEN_FRACTION",
        "SHELL_PAGER_ENVIRONMENT",
        "ShellStep",
        "_shell_step_from_value",
        "format_shell_commands",
        "limit_shell_output_for_context",
        "normalize_shell_commands",
        "parse_shell_response",
        "shell_heredoc_delimiter",
    ):
        import mceshell

        return getattr(mceshell, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

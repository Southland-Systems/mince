from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator

from mceagent_spec import (
    AGENT_AGENT_TOOL,
    AGENT_ASSIST_TOOL_SCHEMAS,
    AGENT_BASE_SYSTEM_PROMPT_NAMES,
    AGENT_CONTEXT_ASSIST_MAX_TOKENS,
    AGENT_CONTEXT_COMPACTION_TOKEN_FRACTION,
    AGENT_CONTEXT_REMOVAL_TOOLS,
    AGENT_CONTEXT_SUMMARY_MAX_TOKENS,
    AGENT_CONTEXT_SUMMARY_TOKEN_RESERVE,
    AGENT_CONTEXT_SUMMARY_TOOL_SCHEMA,
    AGENT_CONTROLLER_NO_EXECUTABLE_TOOL_CALL_ERROR,
    AGENT_EXPIRES_IN_TURNS_DEFAULT,
    AGENT_EXPIRES_IN_TURNS_SCHEMA,
    AGENT_FILE_CONTEXT_TOKEN_RESERVE,
    AGENT_LOAD_AUDIO_FROM_STORAGE_TOOL,
    AGENT_LOAD_FILE_FROM_STORAGE_TOOL,
    AGENT_LOAD_IMAGE_FROM_STORAGE_TOOL,
    AGENT_META_CONTEXT_CONTROL_TOOL,
    AGENT_META_TASK_LIST_TOOL,
    AGENT_PATCH_TOOL,
    AGENT_PRIOR_TOKEN_ESTIMATES_MAX_TURNS,
    AGENT_REMOVE_FILE_FROM_CONTEXT_TOOL,
    AGENT_REMOVE_TURN_FROM_CONTEXT_TOOL,
    AGENT_SESSION_TOOL,
    AGENT_SHELL_TOOL,
    AGENT_SUMMARY_INSTRUCTIONS,
    AGENT_TASK_PRIORITY_SYSTEM_PROMPT,
    AGENT_TOOL_CALL_SYSTEM_PROMPT,
    AGENT_TOOL_NOT_EXECUTED_OUTPUT,
    AGENT_TOOL_SCHEMAS,
    BUILTIN_AGENT_CONFIG_PROFILE as BUILTIN_AGENT_CONFIG_PROFILE,
    DEFAULT_AGENT_BACKUP_INTERVAL as DEFAULT_AGENT_BACKUP_INTERVAL,
    DEFAULT_AGENT_COMPACT_TURNS,
    DEFAULT_AGENT_CONFIG as DEFAULT_AGENT_CONFIG,
    DEFAULT_AGENT_CONTEXT_ASSIST_INTERVAL as DEFAULT_AGENT_CONTEXT_ASSIST_INTERVAL,
    DEFAULT_AGENT_CONTEXT_EXPIRES as DEFAULT_AGENT_CONTEXT_EXPIRES,
    DEFAULT_AGENT_PROMPT_ASSIST_INTERVAL as DEFAULT_AGENT_PROMPT_ASSIST_INTERVAL,
    DEFAULT_AGENT_SYSTEM_PROMPT as DEFAULT_AGENT_SYSTEM_PROMPT,
    META_TASK_LIST_MAX_TASKS,
    META_TASK_STATUS_SCHEMA,
    STATE_META_TASK_LIST_ARTIFACT,
    STATE_RESUMABLE_AGENT_TURN_ARTIFACTS,
    AgentBackup as AgentBackup,
    AgentContextCompaction,
    AgentContextSummary,
    AgentControllerRequest,
    AgentControllerResponseError,
    AgentModelResult,
    AgentResultState,
    AgentRunSettings,
    AgentToolCall,
    AgentToolExecution,
    AgentTurn,
    ReusedAgentHistory,
    agent_config_assignment_parsers as agent_config_assignment_parsers,
    agent_config_parsers as agent_config_parsers,
    agent_controller_tool_call_instructions,
    agent_expires_in_turns_schema,
    agent_profile_response_schema,
    agent_system_prompts,
    agent_tool_schemas,
    format_agent_system_prompt_inventory,
    normalize_agent_assist as normalize_agent_assist,
    normalize_agent_context_assist_ids,
    normalize_agent_context_ids,
    normalize_agent_context_expires as normalize_agent_context_expires,
    normalize_agent_context_summary,
    normalize_agent_json_response,
    normalize_agent_meta_task_list,
    normalize_agent_meta_task_operations,
    normalize_agent_profile_type,
    normalize_agent_prompt_assist_updates,
    normalize_agent_tool_calls,
    parse_agent_assist as parse_agent_assist,
    parse_agent_assist_response,
    parse_agent_context_expires as parse_agent_context_expires,
    parse_agent_response_json,
    parse_agent_tool_arguments,
    parse_state_agent_profile,
    response_agent_tool_calls,
    validate_agent_profile_name,
)
from mcecore import (
    FILE_CONTEXT_TOKEN_LIMIT_ERROR,
    SHELL_PAGER_ENVIRONMENT,
    STATE_DIR,
    CumulativeStats,
    ModelRequestSettings,
    ShellStep,
    append_session_log,
    build_request_prompts,
    coerce_int,
    emit_stats,
    estimate_request_tokens,
    file_context_attributes,
    file_context_id,
    file_context_path,
    file_context_relative_path_attribute,
    format_context_entry,
    format_exception_message,
    format_instruction_section,
    format_loaded_content_files,
    format_request_text,
    format_shell_commands,
    is_integer,
    iter_completed_state_turn_directories,
    join_prompt_sections,
    last_completed_state_turn,
    limit_shell_output_for_context,
    load_audio_urls,
    load_image_urls,
    load_state_reasoning_items,
    parse_file_contexts,
    parse_json_response,
    parse_shell_response,
    quote_tag_attribute,
    read_first_present_state_artifact,
    read_first_present_state_json_artifact,
    read_optional_state_artifact,
    read_state_artifact,
    resolve_context_file_paths,
    split_schema_instructions,
    start_state_turn,
    state_artifact_last_modified_time,
    token_encoding_for_model,
    truncate_text_to_tokens,
    validate_session_name,
    write_state_artifact,
    write_state_reasoning_items,
)
from mcepatch import (
    build_patch_changes,
    format_patch_manifest,
    normalize_patch_manifest,
)


def write_state_agent_context_assist(
    state_directory: Path,
    settings: AgentRunSettings,
    artifact_prefix: str = "response",
) -> None:
    write_state_artifact(
        state_directory,
        f"{artifact_prefix}_agent_context_assist_summary",
        settings.context_assist_summary,
    )
    for name, value in (
        ("require_compaction", settings.context_assist_require_compaction),
        ("skip_next_interval", settings.context_assist_skip_next_interval),
    ):
        write_state_artifact(
            state_directory,
            f"{artifact_prefix}_agent_context_assist_{name}",
            json.dumps(value),
        )


def write_state_agent_file_contexts(
    turn_dir: Path,
    contexts: tuple[tuple[str, str], ...],
) -> None:
    write_state_artifact(
        turn_dir,
        "response_agent_file_contexts",
        json.dumps(
            [{"path": path, "section": section} for path, section in contexts],
            ensure_ascii=False,
        ),
    )


def write_state_meta_task_list(
    state_directory: Path,
    task_list: list[dict[str, Any]],
    artifact_name: str = STATE_META_TASK_LIST_ARTIFACT,
) -> None:
    write_state_artifact(
        state_directory, artifact_name,
        json.dumps(task_list, indent=2, ensure_ascii=False),
    )


def write_state_agent_runtime_state(
    turn_dir: Path,
    settings: AgentRunSettings,
    artifact_prefix: str = "response",
    turn_metadata: dict[str, Any] | None = None,
) -> None:
    context_summary = (
        settings.context_summary.as_dict()
        if settings.context_summary is not None
        else None
    )
    state = {
        "version": 1,
        "turn_metadata": turn_metadata,
        "prior_token_estimates": settings.prior_token_estimates,
        "file_context_ids": settings.file_context_ids,
        "pending_revision_instruction": settings.pending_revision_instruction,
        "advance_expirations": settings.advance_expirations,
        "base_system_prompts": {
            name: getattr(settings, name) for name in AGENT_BASE_SYSTEM_PROMPT_NAMES
        },
        "system_prompt_overrides": settings.system_prompt_overrides,
        "previous_system_prompts": settings.previous_system_prompts,
        "original_system_prompts": settings.original_system_prompts,
        "cumulative_stats": settings.cumulative_stats.as_dict(),
        "agent_profiles": [vars(profile) for profile in settings.agent_profiles],
        "agent_profile_default": (
            vars(settings.agent_profile_default)
            if settings.agent_profile_default is not None
            else None
        ),
        "agent_hook_context_scripts": settings.agent_hook_context_scripts,
        "assist_last_turns": settings.assist_last_turns,
        "assist_retry_turns": settings.assist_retry_turns,
        "pending_assists": settings.pending_assists,
        "context_summary": context_summary,
        "context_assist_summary": settings.context_assist_summary,
        "context_assist_require_compaction": settings.context_assist_require_compaction,
        "context_assist_skip_next_interval": settings.context_assist_skip_next_interval,
        "last_compaction_turn": settings.last_compaction_turn,
        "compaction_retry_turn": settings.compaction_retry_turn,
    }
    if turn_metadata is not None:
        write_state_artifact(
            turn_dir, f"{artifact_prefix}_agent_turn_metadata",
            json.dumps(turn_metadata, ensure_ascii=False),
        )
    if context_summary is not None:
        write_state_artifact(
            turn_dir, f"{artifact_prefix}_agent_context_summary",
            json.dumps(context_summary, ensure_ascii=False),
        )
    write_state_agent_context_assist(turn_dir, settings, artifact_prefix)
    write_state_artifact(
        turn_dir, f"{artifact_prefix}_agent_runtime_state",
        json.dumps(state, ensure_ascii=False, allow_nan=False),
    )


def load_state_agent_runtime_state(
    turn_dir: Path,
    *,
    artifact_prefixes: tuple[str, ...] = ("response", "request"),
) -> dict[str, Any] | None:
    artifact = read_first_present_state_artifact(tuple(
        turn_dir / f"{prefix}_agent_runtime_state" for prefix in artifact_prefixes
    ))
    if artifact is None:
        return None
    artifact_path, artifact_text = artifact
    try:
        state = json.loads(artifact_text)
        if isinstance(state, dict):
            state.pop("context_assist_write_context_summary", None)
            state.setdefault("file_context_ids", {})
            state.setdefault("assist_retry_turns", {})
            history = state.pop("system_prompt_history", [])
            if not isinstance(history, list) or any(
                not isinstance(entry, dict)
                or set(entry) != {"name", "content"}
                or not isinstance(entry["name"], str) or not entry["name"]
                or not isinstance(entry["content"], str)
                for entry in history
            ):
                raise ValueError("invalid system prompt history")
            state.setdefault("previous_system_prompts", {
                entry["name"]: entry["content"] for entry in history
            })
            state.setdefault("original_system_prompts", {})
            state.setdefault("last_compaction_turn", None)
            state.setdefault("compaction_retry_turn", None)
        expected_fields = {
            "version", "turn_metadata", "prior_token_estimates",
            "file_context_ids",
            "pending_revision_instruction", "advance_expirations",
            "base_system_prompts", "system_prompt_overrides",
            "previous_system_prompts", "original_system_prompts",
            "cumulative_stats",
            "agent_profiles", "agent_profile_default",
            "agent_hook_context_scripts", "assist_last_turns",
            "assist_retry_turns", "pending_assists", "context_summary",
            "context_assist_summary",
            "context_assist_require_compaction",
            "context_assist_skip_next_interval", "last_compaction_turn",
            "compaction_retry_turn",
        }
        if (
            not isinstance(state, dict)
            or set(state) != expected_fields
            or not is_integer(state["version"])
            or state["version"] != 1
        ):
            raise ValueError("invalid fields or version")
        file_context_ids = state["file_context_ids"]
        if (
            not isinstance(file_context_ids, dict)
            or any(
                not isinstance(path, str) or not path
                or not is_integer(identifier)
                for path, identifier in file_context_ids.items()
            )
            or len(set(file_context_ids.values())) != len(file_context_ids)
        ):
            raise ValueError("invalid file context IDs")
        if state["turn_metadata"] is not None and not isinstance(state["turn_metadata"], dict):
            raise ValueError("turn metadata must be an object")
        for name in ("last_compaction_turn", "compaction_retry_turn"):
            if state[name] is not None and not is_integer(state[name]):
                raise ValueError(f"invalid {name.replace('_', ' ')}")
        for name in ("pending_revision_instruction", "context_assist_summary"):
            if not isinstance(state[name], str):
                raise ValueError(f"{name} must be a string")
        for name in (
            "advance_expirations", "context_assist_require_compaction",
            "context_assist_skip_next_interval",
        ):
            if not isinstance(state[name], bool):
                raise ValueError(f"{name} must be a boolean")
        estimates = state["prior_token_estimates"]
        if (
            not isinstance(estimates, list)
            or len(estimates) > AGENT_PRIOR_TOKEN_ESTIMATES_MAX_TURNS
            or any(
                not isinstance(entry, list)
                or len(entry) != 2
                or any(not is_integer(value) for value in entry)
                for entry in estimates
            )
        ):
            raise ValueError("invalid token estimate history")
        estimate_turns = [entry[0] for entry in estimates]
        if estimate_turns != sorted(set(estimate_turns)):
            raise ValueError("token estimate turns must be unique and ordered")
        for name in (
            "base_system_prompts", "system_prompt_overrides",
            "previous_system_prompts", "original_system_prompts",
        ):
            prompts = state[name]
            if not isinstance(prompts, dict) or any(
                not isinstance(key, str) or not key
                or not isinstance(content, str)
                for key, content in prompts.items()
            ):
                raise ValueError(f"invalid {name}")
        if set(state["base_system_prompts"]) != set(AGENT_BASE_SYSTEM_PROMPT_NAMES):
            raise ValueError("invalid base system prompt inventory")
        profiles = state["agent_profiles"]
        if not isinstance(profiles, list):
            raise ValueError("agent profiles must be an array")
        profile_names = [parse_state_agent_profile(profile).name for profile in profiles]
        if len(set(profile_names)) != len(profile_names):
            raise ValueError("saved agent profile names must be unique")
        if state["agent_profile_default"] is not None:
            parse_state_agent_profile(state["agent_profile_default"])
        scripts = state["agent_hook_context_scripts"]
        if not isinstance(scripts, list) or any(
            not isinstance(script, str) or not script or "\x00" in script
            for script in scripts
        ):
            raise ValueError("invalid agent hook context scripts")
        for name in ("assist_last_turns", "assist_retry_turns"):
            assist_turns = state[name]
            if (
                not isinstance(assist_turns, dict)
                or not set(assist_turns).issubset(("context", "prompt"))
                or any(not is_integer(turn) for turn in assist_turns.values())
            ):
                raise ValueError("invalid assist scheduling state")
        pending = state["pending_assists"]
        if not isinstance(pending, dict) or not set(pending).issubset(("context", "prompt")):
            raise ValueError("invalid pending assists")
        for entry in pending.values():
            if (
                not isinstance(entry, dict)
                or set(entry) != {"session_name", "turn"}
                or not isinstance(entry["session_name"], str)
                or not is_integer(entry["turn"])
            ):
                raise ValueError("invalid pending assist request")
            if validate_session_name(entry["session_name"]) != entry["session_name"]:
                raise ValueError("invalid pending assist session name")
        if state["context_summary"] is not None:
            parse_state_agent_context_summary(state["context_summary"], artifact_path)
        CumulativeStats().restore(state["cumulative_stats"])
        json.dumps(state, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError(
            f"invalid saved agent runtime state: {artifact_path} ({exc})"
        ) from exc
    return state


def limit_agent_meta_task_list(task_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    excess = len(task_list) - META_TASK_LIST_MAX_TASKS
    if excess <= 0:
        return task_list
    removable_indexes = [
        index for index, task in enumerate(task_list)
        if task["status"] in ("done", "skip")
    ][:excess]
    if len(removable_indexes) < excess:
        raise ValueError(
            f"meta_task_list supports at most {META_TASK_LIST_MAX_TASKS} tasks; "
            "remove tasks or mark them done or skip to make room"
        )
    removed_indexes = set(removable_indexes)
    return [task for index, task in enumerate(task_list) if index not in removed_indexes]


def apply_agent_meta_task_operations(
    task_list: list[dict[str, Any]],
    operations: list[dict[str, Any]],
    *,
    current_turn: int | None = None,
    limit_tasks: bool = True,
) -> list[dict[str, Any]]:
    updated_tasks = normalize_agent_meta_task_list(task_list)
    operations = normalize_agent_meta_task_operations(operations)

    def set_status(task: dict[str, Any], status: str) -> None:
        if status == "done" and current_turn is not None:
            turn_suffix = f" [turn={current_turn}]"
            if not task["task"].endswith(turn_suffix):
                task["task"] += turn_suffix
        task["status"] = status

    for operation in operations:
        action = operation["action"]
        if action == "add":
            for task in operation["tasks"]:
                set_status(task, task["status"])
                updated_tasks.append(task)
        elif action == "change":
            for change in operation["tasks"]:
                task_index = change["number"] - 1
                if task_index >= len(updated_tasks):
                    raise ValueError(f"meta_task_list task does not exist: {change['number']}")
                set_status(updated_tasks[task_index], change["status"])
        else:
            numbers = set(operation["numbers"])
            for number in numbers:
                if number > len(updated_tasks):
                    raise ValueError(f"meta_task_list task does not exist: {number}")
            for number in sorted(numbers, reverse=True):
                del updated_tasks[number - 1]
    return limit_agent_meta_task_list(updated_tasks) if limit_tasks else updated_tasks


def is_agent_patch_readfile_companion(
    patch_tool_call: AgentToolCall | None,
    readfile_tool_call: AgentToolCall,
) -> bool:
    if (
        patch_tool_call is None
        or patch_tool_call.tool != AGENT_PATCH_TOOL
        or readfile_tool_call.tool != AGENT_LOAD_FILE_FROM_STORAGE_TOOL
    ):
        return False
    try:
        manifest = normalize_patch_manifest(patch_tool_call.arguments, strict=True)
        return readfile_tool_call.arguments == {
            "paths": [entry["document"]["path"].strip() for entry in manifest["files"]],
        }
    except ValueError:
        return False


def format_agent_meta_task_list(
    task_list: list[dict[str, Any]] | None,
    task_number_start: int = 1,
) -> str:
    if not task_list:
        return "No tasks."
    return "\n".join(
        f"{task_index}. [{task['status']}] {task['task']}"
        for task_index, task in enumerate(task_list, start=task_number_start)
    )


def format_agent_meta_task_operations(
    operations: list[dict[str, Any]],
    task_list: list[dict[str, Any]] | None = None,
) -> str:
    try:
        original_task_list = normalize_agent_meta_task_list(task_list if task_list is not None else [])
    except ValueError:
        original_task_list = None

    def format_task_reference(number: int, status: str | None = None) -> str:
        if original_task_list is not None and 1 <= number <= len(original_task_list):
            task = original_task_list[number - 1]
            if status is not None:
                task = {**task, "status": status}
            return format_agent_meta_task_list([task], number)
        if status is not None:
            return f"- {number}: [{status}]"
        return f"- {number}"

    blocks: list[str] = []
    for operation in operations:
        action = operation["action"]
        if action == "add":
            heading = "Add tasks:"
            task_lines = [f"  - [{task['status']}] {task['task']}" for task in operation["tasks"]]
        elif action == "change":
            heading = "Change task statuses:"
            task_lines = [
                f"  {line}" for change in operation["tasks"]
                for line in format_task_reference(change["number"], change["status"]).splitlines()
            ]
        else:
            heading = "Remove tasks:"
            task_lines = [
                f"  {line}" for number in operation["numbers"]
                for line in format_task_reference(number).splitlines()
            ]
        blocks.append(heading + "\n" + "\n".join(task_lines))
        if original_task_list is not None:
            try:
                original_task_list = apply_agent_meta_task_operations(
                    original_task_list, [operation], limit_tasks=False
                )
            except ValueError:
                original_task_list = None
    return "\n\n".join(blocks)


def format_agent_tool_call_for_output(
    tool_call: AgentToolCall,
    meta_task_list: list[dict[str, Any]] | None = None,
) -> str:
    call = tool_call.as_dict()
    tool_name = str(call.pop("tool"))
    if tool_call.tool == AGENT_PATCH_TOOL and tool_call.arguments is not None:
        return f"Tool: {tool_name}\n{format_patch_manifest(tool_call.arguments)}"
    if tool_call.tool == AGENT_SHELL_TOOL and tool_call.arguments is not None:
        commands, _ = parse_shell_response(tool_call.arguments)
        return f"Tool: {tool_name}\nCommands ({len(commands)}):\n{format_shell_commands(commands)}"
    if tool_call.tool == AGENT_META_TASK_LIST_TOOL and tool_call.arguments is not None:
        operations = tool_call.arguments.get("operations")
        if isinstance(operations, list):
            return (
                f"Tool: {tool_name}\nTask list updates:\n"
                f"{format_agent_meta_task_operations(operations, meta_task_list)}"
            )
    if tool_call.tool in (
        AGENT_LOAD_FILE_FROM_STORAGE_TOOL, AGENT_LOAD_IMAGE_FROM_STORAGE_TOOL,
        AGENT_LOAD_AUDIO_FROM_STORAGE_TOOL,
    ):
        paths = call["paths"]
        path_text = "\n".join(f"[{index}] {path}" for index, path in enumerate(paths, start=1))
        return f"Tool: {tool_name}\nPaths ({len(paths)}):\n{path_text}"
    if tool_call.tool in AGENT_CONTEXT_REMOVAL_TOOLS:
        identifiers = call["ids"]
        kind = "Turn" if tool_call.tool == AGENT_REMOVE_TURN_FROM_CONTEXT_TOOL else "File"
        return (
            f"Tool: {tool_name}\n{kind} IDs ({len(identifiers)}): "
            + ", ".join(str(identifier) for identifier in identifiers)
        )
    if tool_call.tool == AGENT_META_CONTEXT_CONTROL_TOOL:
        action = "Pin" if call["action"] == "pin" else "Set expiry"
        sections = [f"Tool: {tool_name}", f"Action: {action}", f"Context: {call['context_id']}"]
        if call["action"] == "set_expires_in_turns":
            sections.append(f"Expires in: {call['expires_in_turns']} turns")
        if call["reason"]:
            sections.append(f"Reason:\n{call['reason']}")
        return "\n".join(sections)
    if tool_call.tool == AGENT_SESSION_TOOL:
        return f"Tool: {tool_name}\nAction: {call['action']}\nReason:\n{call['reason']}"
    if tool_call.tool == AGENT_AGENT_TOOL:
        sections = [f"Tool: {tool_name}", f"Task:\n{call['task']}"]
        if call["context"]:
            sections.append(f"Context:\n{call['context']}")
        if call["reason"]:
            sections.append(f"Reason:\n{call['reason']}")
        return "\n".join(sections)
    return f"Tool: {tool_name}\nArguments:\n{json.dumps(call, indent=2, ensure_ascii=False)}"


def format_agent_turn_report(report: str, current_turn: int) -> str:
    return f"-- [{current_turn}] {'-' * 72}\n{report}"


def format_agent_context_assist_report(
    summary: str,
    require_compaction: bool,
    current_turn: int,
    clear_stale_summary: bool = False,
    skip_next_context_assist_interval: bool = False,
    removed_turn_ids: list[int] | None = None,
    removed_file_ids: list[int] | None = None,
) -> str:
    removed_turns = ", ".join(str(identifier) for identifier in removed_turn_ids or ()) or "none"
    removed_files = ", ".join(str(identifier) for identifier in removed_file_ids or ()) or "none"
    return format_agent_turn_report(
        "Context assist:\n"
        f"Compaction required: {'yes' if require_compaction else 'no'}\n"
        f"Stale summary cleared: {'yes' if clear_stale_summary else 'no'}\n"
        f"Removed turn IDs: {removed_turns}\n"
        f"Removed file IDs: {removed_files}\n"
        "Skip next context assist interval: "
        f"{'yes' if skip_next_context_assist_interval else 'no'}\n"
        f"Summary:\n{summary}",
        current_turn,
    )


def format_agent_tool_call_report(
    tool_calls: list[AgentToolCall],
    current_turn: int | None = None,
    meta_task_list: list[dict[str, Any]] | None = None,
    *,
    tool_call_number_start: int = 1,
    tool_call_count: int | None = None,
) -> str:
    normalized_tool_calls = normalize_agent_tool_calls(tool_calls)
    if tool_call_count is None:
        tool_call_count = tool_call_number_start + len(normalized_tool_calls) - 1
    tool_blocks: list[str] = []
    for index, tool_call in enumerate(normalized_tool_calls, start=tool_call_number_start):
        tool_text = format_agent_tool_call_for_output(tool_call, meta_task_list)
        if tool_call_count > 1:
            tool_text = f"[{index}/{tool_call_count}] {tool_text}"
        tool_blocks.append(tool_text)
        if tool_call.tool == AGENT_META_TASK_LIST_TOOL and isinstance(tool_call.arguments, dict):
            try:
                meta_task_list = apply_agent_meta_task_operations(
                    meta_task_list if meta_task_list is not None else [],
                    tool_call.arguments.get("operations"),
                )
            except ValueError:
                pass
    tool_text = "\n\n".join(tool_blocks)
    if current_turn is not None:
        return format_agent_turn_report(tool_text, current_turn)
    return "Agent tool calls:\n" + tool_text


def format_agent_tool_calls(tool_calls: list[AgentToolCall]) -> str:
    values = [tool_call.as_dict() for tool_call in normalize_agent_tool_calls(tool_calls)]
    return json.dumps(
        values[0] if len(values) == 1 else {"tool_calls": values},
        indent=2, ensure_ascii=False,
    )


def format_agent_tool_outputs(tool_calls: list[AgentToolCall], tool_outputs: list[str]) -> str:
    if len(normalize_agent_tool_calls(tool_calls)) != len(tool_outputs):
        raise ValueError("agent tool calls and outputs must have equal lengths")
    if len(tool_outputs) == 1:
        return tool_outputs[0]
    return json.dumps({"tool_outputs": tool_outputs}, indent=2, ensure_ascii=False)


def agent_readfile_error_output(
    output: str,
    contexts: tuple[tuple[str, str], ...] | None = None,
) -> str:
    if output.startswith("ERROR:"):
        return output
    contexts = parse_file_contexts(output) or contexts
    if not contexts:
        return output
    errors: list[str] = []
    for path, section in contexts:
        attributes = file_context_attributes(section)
        if attributes is None:
            errors.append(section)
        elif attributes.get("error"):
            errors.append(f"{path}: {attributes['error']}")
    return "\n".join(errors)


def record_agent_tool_history(
    turns: list[AgentTurn],
    task: str,
    context: str,
    tool_call: AgentToolCall,
    output: str,
    turn_unix_time: int | None = None,
    readfile_contexts: tuple[tuple[str, str], ...] | None = None,
    *,
    preceding_patch_tool_call: AgentToolCall | None = None,
    state_turn: int | None = None,
    tool_call_index: int = 0,
    image_urls: tuple[str, ...] = (),
    audio_urls: tuple[str, ...] = (),
) -> None:
    if readfile_contexts is not None:
        remove_agent_history_file_contexts(turns, {path for path, _ in readfile_contexts})
    if preceding_patch_tool_call is not None:
        if not turns or turns[-1].tool_call != preceding_patch_tool_call:
            raise ValueError(
                f"agent patch {AGENT_LOAD_FILE_FROM_STORAGE_TOOL} call has no preceding patch turn"
            )
        turns[-1] = replace(
            turns[-1],
            output=join_prompt_sections(
                turns[-1].output, agent_readfile_error_output(output, readfile_contexts)
            ),
            readfile_contexts=readfile_contexts,
        )
        return
    turns.append(AgentTurn(
        task=task, context=context, tool_call=tool_call, output=output,
        turn_unix_time=turn_unix_time, readfile_contexts=readfile_contexts,
        expires_in_turns=tool_call.expires_in_turns,
        state_turn=state_turn, tool_call_index=tool_call_index,
        image_urls=image_urls,
        audio_urls=audio_urls,
    ))


def limit_agent_shell_turn_for_context(turn: AgentTurn, model: str, token_limit: int) -> AgentTurn:
    if turn.tool_call.tool != AGENT_SHELL_TOOL or turn.purge_in_turns is not None:
        return turn
    return replace(turn, output=limit_shell_output_for_context(turn.output, model, token_limit))


def agent_history_tool_content(turn: AgentTurn) -> str:
    if turn.tool_call.tool == AGENT_META_TASK_LIST_TOOL:
        if turn.output.startswith("ERROR:"):
            return turn.output
        if not turn.output:
            return "Task list update was not executed."
        return ""
    if turn.tool_call.tool.startswith("meta_"):
        return ""
    if turn.tool_call.tool == AGENT_LOAD_FILE_FROM_STORAGE_TOOL and turn.readfile_contexts is not None:
        return agent_readfile_error_output(turn.output, turn.readfile_contexts) or ""
    return turn.output


def agent_history_media_urls(
    turns: list[AgentTurn],
    media_type: str,
) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        media_url
        for turn in turns
        if turn.purge_in_turns is None
        for media_url in getattr(turn, f"{media_type}_urls")
    ))


def agent_history_image_urls(turns: list[AgentTurn]) -> tuple[str, ...]:
    return agent_history_media_urls(turns, "image")


def agent_history_audio_urls(turns: list[AgentTurn]) -> tuple[str, ...]:
    return agent_history_media_urls(turns, "audio")


def agent_file_context_section(
    section: str,
    expires_in_turns: int,
    model: str = "",
    file_id: int | None = None,
) -> str:
    attributes = file_context_attributes(section)
    if attributes is None:
        return section
    if file_id is None:
        identifier = attributes.get("ID", "")
        if identifier.isascii() and identifier.isdigit():
            file_id = int(identifier)
    file_id_attribute = f" ID='{file_id}'" if file_id is not None else ""
    attribute_text = " ".join(
        f"{name}={quote_tag_attribute(value)}"
        for name, value in attributes.items()
        if name not in (
            "ID", "turn", "last_refreshed_time", "last_modified_time",
            "expires_in_turns", "token_count", "relative_path",
        )
    )
    return format_context_entry(
        "file", section.split("\n", 1)[1].removesuffix("</file>"), model=model,
        attributes=(
            f"{file_id_attribute} expires_in_turns='{expires_in_turns}' {attribute_text}"
            f"{file_context_relative_path_attribute(attributes.get('path', ''))}"
        ),
    )


def agent_controller_turn_number(turn: AgentTurn, history_index: int) -> int:
    return turn.state_turn if turn.state_turn is not None else history_index


def build_agent_files_context(
    file_contexts: list[tuple[str, str]],
    file_expires_in_turns: dict[str, int],
    visible_file_indexes: set[int],
    turns: list[AgentTurn],
    turn_numbers: list[int],
    visible_turn_numbers: set[int],
    model: str = "",
    file_context_ids: dict[str, int] | None = None,
) -> str:
    if file_context_ids is None:
        file_context_ids = {}
    for path, _ in file_contexts:
        file_context_id(path, file_context_ids)
    for turn in turns:
        if turn.purge_in_turns is None:
            for path, _ in turn.readfile_contexts or ():
                file_context_id(path, file_context_ids)
    visible_turns = [
        turn for turn_number, turn in zip(turn_numbers, turns)
        if turn_number in visible_turn_numbers
    ]
    refreshed_paths = {path for turn in visible_turns for path, _ in turn.readfile_contexts or ()}
    initial_sections = [
        agent_file_context_section(
            file_contexts[index][1],
            file_expires_in_turns[file_contexts[index][0]],
            model=model, file_id=file_context_ids[file_contexts[index][0]],
        )
        for index in sorted(visible_file_indexes)
        if file_contexts[index][0] not in refreshed_paths
    ]
    readfile_sections: list[str] = []
    for turn in visible_turns:
        contexts = list(turn.readfile_contexts or ())
        expirations = agent_file_context_expirations(contexts, turn.expires_in_turns)
        readfile_sections.extend(
            agent_file_context_section(
                section, expirations[path], model=model,
                file_id=file_context_id(path, file_context_ids),
            )
            for path, section in contexts
        )
    return "\n".join(value for value in (*initial_sections, "\n".join(readfile_sections)) if value)


def remove_agent_history_file_contexts(turns: list[AgentTurn], paths: set[str]) -> None:
    if not paths:
        return
    for index, turn in enumerate(turns):
        if turn.readfile_contexts is None:
            continue
        contexts = tuple(context for context in turn.readfile_contexts if context[0] not in paths)
        if contexts != turn.readfile_contexts:
            turns[index] = replace(turn, readfile_contexts=contexts)


def remove_agent_initial_file_contexts(
    file_contexts: list[tuple[str, str]],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
    paths: set[str],
) -> None:
    file_contexts[:] = [context for context in file_contexts if context[0] not in paths]
    for path in paths:
        file_expires_in_turns.pop(path, None)
    pinned_paths.difference_update(paths)


AGENT_HISTORY_PURGE_IN_TURNS = 1
AGENT_HISTORY_EXPIRATION_REMOVAL_REASON = (
    "This agent turn was removed from the controller context because its "
    "expires_in_turns limit was reached."
)


def remove_agent_history_turn(turns: list[AgentTurn], turn_index: int, reason: str) -> None:
    turn = turns[turn_index]
    if turn.purge_in_turns is None:
        turns[turn_index] = replace(
            turn, purge_in_turns=AGENT_HISTORY_PURGE_IN_TURNS, removal_reason=reason,
            image_urls=(), audio_urls=(),
        )


def advance_agent_readfile_context_expirations(turn: AgentTurn, pinned: bool) -> AgentTurn:
    contexts = list(turn.readfile_contexts or ())
    expiring_contexts = [
        context for context in contexts
        if "expires_in_turns" in (file_context_attributes(context[1]) or {})
    ]
    if not expiring_contexts:
        return turn
    expirations = agent_file_context_expirations(expiring_contexts, turn.expires_in_turns)
    advance_agent_file_context_expirations(
        contexts, expirations, set(expirations) if pinned else set()
    )
    return replace(turn, readfile_contexts=tuple(
        (path, agent_file_context_section(section, expirations[path]))
        if path in expirations else (path, section)
        for path, section in contexts
    ))


def advance_agent_history_purges(
    turns: list[AgentTurn],
    pinned_turn_numbers: set[int] | None = None,
) -> None:
    pinned_turn_numbers = pinned_turn_numbers or set()
    for index, turn in enumerate(turns):
        if turn.purge_in_turns is not None:
            if turn.purge_in_turns > 0:
                turns[index] = replace(turn, purge_in_turns=turn.purge_in_turns - 1)
            continue
        turn = advance_agent_readfile_context_expirations(turn, index in pinned_turn_numbers)
        turns[index] = turn
        if turn.expires_in_turns > 0:
            turns[index] = replace(turn, expires_in_turns=turn.expires_in_turns - 1)
            continue
        if index not in pinned_turn_numbers:
            remove_agent_history_turn(turns, index, AGENT_HISTORY_EXPIRATION_REMOVAL_REASON)


def agent_history_turn_numbers(
    turns: list[AgentTurn],
    turn_numbers: list[int] | None = None,
) -> list[int]:
    if turn_numbers is None:
        turn_numbers = list(range(len(turns)))
    if len(turn_numbers) != len(turns):
        raise ValueError("agent turn numbers must match agent turns")
    return [
        number for number, turn in zip(turn_numbers, turns) if turn.purge_in_turns is None
    ]


def format_agent_history(
    turns: list[AgentTurn],
    turn_numbers: list[int] | None = None,
    pinned_turn_numbers: set[int] | None = None,
    visible_turn_numbers: set[int] | None = None,
    model: str = "",
) -> str:
    if turn_numbers is None:
        turn_numbers = list(range(len(turns)))
    if pinned_turn_numbers is None:
        pinned_turn_numbers = set()
    if len(turn_numbers) != len(turns):
        raise ValueError("agent turn numbers must match agent turns")
    if visible_turn_numbers is None:
        visible_turn_numbers = set(agent_history_turn_numbers(turns, turn_numbers))
    blocks: list[str] = []
    for turn_number, turn in reversed(list(zip(turn_numbers, turns))):
        purge_in_turns = turn.purge_in_turns
        if purge_in_turns is not None:
            if purge_in_turns <= 0:
                continue
            tool_content = turn.removal_reason
            purge_attribute = f" purge_in_turns='{purge_in_turns}'"
        else:
            if turn_number not in visible_turn_numbers:
                continue
            tool_content = agent_history_tool_content(turn)
            purge_attribute = ""
        time_attribute = f" turn_unix_time='{turn.turn_unix_time}'" if turn.turn_unix_time is not None else ""
        pinned_attribute = " pinned='true'" if turn_number in pinned_turn_numbers else ""
        if purge_in_turns is not None or turn.tool_call.tool.startswith("meta_"):
            tool_call_content = turn.tool_call.tool
        elif turn.tool_call.tool == AGENT_PATCH_TOOL:
            tool_call_content = format_agent_tool_call_for_output(turn.tool_call)
        else:
            tool_call_content = format_agent_tool_calls([turn.tool_call])
        blocks.append(format_context_entry(
            "agent_turn",
            f"<tool_call>\n{tool_call_content}\n</tool_call>\n"
            f"<tool_output>\n{tool_content}\n</tool_output>\n",
            model=model,
            attributes=(
                f"{time_attribute}{pinned_attribute} "
                f"ID='{agent_controller_turn_number(turn, turn_number)}' "
                f"tool_call_index='{turn.tool_call_index}' "
                f"expires_in_turns='{turn.expires_in_turns}'{purge_attribute}"
            ),
        ))
    return "\n\n".join(blocks)


def agent_context_file_sections(settings: AgentRunSettings) -> list[tuple[str, str]]:
    if settings.context_sections is not None:
        return settings.context_sections
    if not settings.context:
        return []
    contexts = parse_file_contexts(settings.context)
    return list(contexts) if contexts is not None else [("<files>", settings.context)]


def agent_file_context_expirations(
    file_contexts: list[tuple[str, str]],
    default: int = AGENT_EXPIRES_IN_TURNS_DEFAULT,
) -> dict[str, int]:
    return {
        path: coerce_int((file_context_attributes(section) or {}).get("expires_in_turns"), default)
        for path, section in file_contexts
    }


def active_agent_file_contexts(
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
) -> dict[str, str]:
    contexts = dict(file_contexts)
    for turn in turns:
        if turn.purge_in_turns is None:
            contexts.update(turn.readfile_contexts or ())
    return contexts


def agent_pinned_file_paths(
    turns: list[AgentTurn],
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
) -> set[str]:
    return pinned_paths.union(
        path
        for index, turn in enumerate(turns)
        if turn.purge_in_turns is None and index in pinned_turn_numbers
        for path, _ in turn.readfile_contexts or ()
    )


def refresh_agent_file_contexts(
    settings: AgentRunSettings,
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int],
) -> None:
    contexts = active_agent_file_contexts(file_contexts, turns)
    refreshed_sections = dict(settings.services.build_context_sections(
        file_paths=[
            Path(path) for path, section in contexts.items()
            if path != "/proc/self/stdin"
            and file_context_path(section) is not None
            and (file_context_attributes(section) or {}).get("error") != FILE_CONTEXT_TOKEN_LIMIT_ERROR
        ],
        max_file_size_kb=settings.max_file_size_kb,
        add_line_numbers=True,
        missing_file_expires_in_turns=settings.agent_context_expires[1],
        model=settings.model_settings.model,
        token_limit=settings.token_limit,
        existing_context_sections=tuple(contexts.items()),
        file_context_ids=settings.file_context_ids,
    ))
    if not refreshed_sections:
        return
    for index, (path, section) in enumerate(file_contexts):
        if path not in refreshed_sections:
            continue
        refreshed_section = refreshed_sections[path]
        attributes = file_context_attributes(section) or {}
        refreshed_attributes = file_context_attributes(refreshed_section) or {}
        if refreshed_attributes.get("error"):
            file_expires_in_turns[path] = min(file_expires_in_turns[path], settings.agent_context_expires[1])
        elif attributes.get("error"):
            file_expires_in_turns[path] = settings.agent_context_expires[0]
        file_contexts[index] = (path, refreshed_section)
    for turn_index, turn in enumerate(turns):
        if turn.purge_in_turns is not None or not turn.readfile_contexts:
            continue
        refreshed_contexts: list[tuple[str, str]] = []
        for path, section in turn.readfile_contexts:
            refreshed_section = refreshed_sections.get(path, section)
            if path in refreshed_sections:
                attributes = file_context_attributes(section) or {}
                refreshed_attributes = file_context_attributes(refreshed_section) or {}
                if refreshed_attributes.get("error") or (
                    "expires_in_turns" in attributes and not attributes.get("error")
                ):
                    expires_in_turns = coerce_int(attributes.get("expires_in_turns"), turn.expires_in_turns)
                    if refreshed_attributes.get("error"):
                        expires_in_turns = min(expires_in_turns, settings.agent_context_expires[1])
                    refreshed_section = agent_file_context_section(
                        refreshed_section, expires_in_turns, model=settings.model_settings.model
                    )
            refreshed_contexts.append((path, refreshed_section))
        turns[turn_index] = replace(turn, readfile_contexts=tuple(refreshed_contexts))


def advance_agent_file_context_expirations(
    file_contexts: list[tuple[str, str]],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
) -> None:
    expired_paths: set[str] = set()
    for path, expires_in_turns in list(file_expires_in_turns.items()):
        if expires_in_turns > 0:
            file_expires_in_turns[path] = expires_in_turns - 1
        elif path not in pinned_paths:
            expired_paths.add(path)
    if expired_paths:
        remove_agent_initial_file_contexts(file_contexts, file_expires_in_turns, pinned_paths, expired_paths)


def agent_context_path_matches(context_id: str, path: str) -> bool:
    if context_id == path:
        return True
    if path == "/proc/self/stdin":
        return False
    try:
        candidate = Path(context_id).expanduser()
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        return candidate.resolve() == Path(path).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return False


def resolve_agent_context_pin(
    context_id: str,
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    available_turn_numbers: set[int] | None = None,
    turn_number_base: int = 0,
    turn_numbers: list[int] | None = None,
) -> tuple[str, str | int]:
    if available_turn_numbers is None:
        available_turn_numbers = set(agent_history_turn_numbers(turns))
    for turn_index in reversed(range(len(turns))):
        if turn_index not in available_turn_numbers:
            continue
        for path, section in turns[turn_index].readfile_contexts or ():
            if agent_context_path_matches(context_id, file_context_path(section) or path):
                return "turn", turn_index
    for path, section in file_contexts:
        if agent_context_path_matches(context_id, file_context_path(section) or path):
            return "file", path
    turn_match = re.fullmatch(r"(?:turn(?:\s*:\s*|\s+))?(\d+)", context_id, flags=re.IGNORECASE)
    if turn_match is not None:
        turn_number = int(turn_match.group(1)) - turn_number_base
        if turn_numbers is None:
            turn_numbers = [agent_controller_turn_number(turn, index) for index, turn in enumerate(turns)]
        if len(turn_numbers) != len(turns):
            raise ValueError("agent turn numbers must match agent turns")
        turn_indexes = [index for index, number in enumerate(turn_numbers) if number == turn_number]
        for turn_index in turn_indexes:
            if turn_index in available_turn_numbers:
                return "turn", turn_index
        if turn_indexes:
            raise ValueError(f"agent turn has expired: turn:{turn_number}")
        raise ValueError(f"agent turn does not exist: turn:{turn_number}")
    raise ValueError("context_id must name an available context file or prior agent turn")


def apply_agent_context_control(
    tool_call: AgentToolCall,
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
    turn_number_base: int = 0,
    turn_numbers: list[int] | None = None,
) -> None:
    if turn_numbers is None:
        turn_numbers = [agent_controller_turn_number(turn, index) for index, turn in enumerate(turns)]
    available_turn_indexes = set(agent_history_turn_numbers(turns))
    target_type, target = resolve_agent_context_pin(
        tool_call.context_id, file_contexts, turns, available_turn_indexes,
        turn_number_base=turn_number_base, turn_numbers=turn_numbers,
    )
    if target_type == "file":
        if tool_call.action == "pin":
            pinned_paths.add(str(target))
        elif tool_call.action == "set_expires_in_turns":
            file_expires_in_turns[str(target)] = tool_call.expires_in_turns
        return
    target_turn_number = turn_numbers[int(target)]
    target_turn_indexes = [
        index for index, number in enumerate(turn_numbers)
        if index in available_turn_indexes and number == target_turn_number
    ]
    if tool_call.action == "pin":
        pinned_turn_numbers.update(target_turn_indexes)
    elif tool_call.action == "set_expires_in_turns":
        for index in target_turn_indexes:
            turns[index] = replace(turns[index], expires_in_turns=tool_call.expires_in_turns)


def apply_agent_context_removal(
    tool_call: AgentToolCall,
    state: AgentResultState,
    file_context_ids: dict[str, int] | None = None,
) -> str:
    identifiers = normalize_agent_context_ids(
        (tool_call.arguments or {}).get("ids"), f"agent {tool_call.tool} ids"
    )
    if not identifiers:
        raise ValueError(f"agent {tool_call.tool} ids must be a non-empty array")
    file_contexts = state.file_contexts
    if file_contexts is None:
        raise ValueError("file context state is unavailable")
    paths_by_id: dict[int, str] = {}
    if tool_call.tool == AGENT_REMOVE_TURN_FROM_CONTEXT_TOOL:
        kind = "turn"
        available_ids = {
            agent_controller_turn_number(state.turns[index], index)
            for index in agent_history_turn_numbers(state.turns)
        }
    elif tool_call.tool == AGENT_REMOVE_FILE_FROM_CONTEXT_TOOL:
        kind = "file"
        for path, section in active_agent_file_contexts(file_contexts, state.turns).items():
            identifier = (file_context_ids or {}).get(path)
            if identifier is None:
                identifier_text = (file_context_attributes(section) or {}).get("ID", "")
                if not identifier_text.isascii() or not identifier_text.isdigit():
                    continue
                identifier = int(identifier_text)
            paths_by_id[identifier] = path
        available_ids = set(paths_by_id)
    else:
        raise ValueError("unknown context removal tool")
    missing_ids = sorted(set(identifiers) - available_ids)
    if missing_ids:
        raise ValueError(
            f"unavailable {kind} IDs: "
            + ", ".join(str(identifier) for identifier in missing_ids)
        )
    if tool_call.tool == AGENT_REMOVE_TURN_FROM_CONTEXT_TOOL:
        removed_ids = remove_agent_context_turns(
            identifiers, file_contexts=file_contexts, turns=state.turns,
            file_expires_in_turns=state.file_expires_in_turns,
            pinned_paths=state.pinned_paths, pinned_turn_numbers=state.pinned_turn_numbers,
            reason="This agent turn was removed by a context removal tool.",
        )
    else:
        paths = {paths_by_id[identifier] for identifier in identifiers}
        remove_agent_initial_file_contexts(
            file_contexts, state.file_expires_in_turns, state.pinned_paths, paths
        )
        remove_agent_history_file_contexts(state.turns, paths)
        removed_ids = identifiers
    return (
        f"Removed {kind} IDs from context: "
        + ", ".join(str(identifier) for identifier in removed_ids)
        + "."
    )


def reused_agent_runtime_history(
    history: ReusedAgentHistory,
    runtime_state: dict[str, Any] | None,
    *,
    turn_dir: Path | None = None,
    default_expires_in_turns: int = AGENT_EXPIRES_IN_TURNS_DEFAULT,
    artifact_prefixes: tuple[str, ...] = ("response", "request"),
) -> ReusedAgentHistory:
    if runtime_state is None:
        if turn_dir is None:
            return history
        summary, require_compaction, skip_next_interval = load_state_agent_context_assist(
            turn_dir, artifact_prefixes=artifact_prefixes
        )
        return replace(
            history,
            context_summary=(
                history.context_summary if history.context_summary is not None
                else load_state_agent_context_summary(
                    turn_dir, default_expires_in_turns, artifact_prefixes=artifact_prefixes
                )
            ),
            context_assist_summary=summary,
            context_assist_require_compaction=require_compaction,
            context_assist_skip_next_interval=skip_next_interval,
        )
    summary = runtime_state["context_summary"]
    return replace(
        history,
        context_summary=(
            parse_state_agent_context_summary(summary, Path("agent_runtime_state"))
            if summary is not None else None
        ),
        context_assist_summary=runtime_state["context_assist_summary"],
        context_assist_require_compaction=runtime_state["context_assist_require_compaction"],
        context_assist_skip_next_interval=runtime_state["context_assist_skip_next_interval"],
        runtime_state=runtime_state,
    )


def saved_agent_turn_number_base(snapshot: dict[str, Any]) -> int:
    value = snapshot.get("turn_number_base", 1)
    if not is_integer(value) or value not in (0, 1):
        raise ValueError("saved agent turn number base must be 0 or 1")
    return value


def load_state_agent_context_summary(
    turn_dir: Path,
    default_expires_in_turns: int = AGENT_EXPIRES_IN_TURNS_DEFAULT,
    *,
    artifact_prefixes: tuple[str, ...] = ("response", "request"),
) -> AgentContextSummary | None:
    artifact = read_first_present_state_json_artifact(
        tuple(turn_dir / f"{prefix}_agent_context_summary" for prefix in artifact_prefixes),
        "agent context summary must contain JSON",
    )
    if artifact is None:
        return None
    return parse_state_agent_context_summary(artifact[1], artifact[0], default_expires_in_turns)


def parse_state_agent_context_summary(
    value: Any,
    artifact_path: Path,
    default_expires_in_turns: int = AGENT_EXPIRES_IN_TURNS_DEFAULT,
) -> AgentContextSummary:
    expected_fields = {"content", "removed_file_paths", "removed_turn_numbers", "active_context_checksum"}
    if not isinstance(value, dict) or not (
        expected_fields <= set(value)
        <= expected_fields | {"expires_in_turns", "turn_number_base", "generated_turn"}
    ):
        raise ValueError(f"invalid agent context summary snapshot: {artifact_path}")
    turn_number_base = saved_agent_turn_number_base(value)
    content = value["content"]
    if not isinstance(content, str):
        raise ValueError("saved agent context summary content must be a string")
    content = normalize_agent_context_summary(content, allow_legacy_json=True) if content.strip() else ""
    file_paths = value["removed_file_paths"]
    if not isinstance(file_paths, list) or any(not isinstance(path, str) or not path for path in file_paths):
        raise ValueError("saved agent context summary file paths must be strings")
    turn_numbers = value["removed_turn_numbers"]
    if not isinstance(turn_numbers, list) or any(not is_integer(number, turn_number_base) for number in turn_numbers):
        raise ValueError("saved agent context summary turn numbers must be non-negative integers")
    checksum = value["active_context_checksum"]
    if not isinstance(checksum, str) or checksum and re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
        raise ValueError("saved agent context summary has an invalid context checksum")
    expires_in_turns = value.get("expires_in_turns", default_expires_in_turns)
    if not is_integer(expires_in_turns):
        raise ValueError("saved agent context summary expiry must be a non-negative integer")
    generated_turn = value.get("generated_turn")
    if generated_turn is not None and not is_integer(generated_turn):
        raise ValueError("saved agent context summary generation turn must be a non-negative integer")
    return AgentContextSummary(
        content=content, removed_file_paths=tuple(file_paths),
        removed_turn_numbers=tuple(number - turn_number_base for number in turn_numbers),
        active_context_checksum=checksum, expires_in_turns=expires_in_turns,
        generated_turn=generated_turn,
    )


def load_state_agent_context_assist(
    turn_dir: Path,
    *,
    artifact_prefixes: tuple[str, ...] = ("response", "request"),
) -> tuple[str, bool, bool]:
    artifact = read_first_present_state_artifact(tuple(
        turn_dir / f"{prefix}_agent_context_assist_summary" for prefix in artifact_prefixes
    ))
    if artifact is None:
        return "", False, False
    summary_path, summary = artifact
    artifact_prefix = summary_path.name.split("_", 1)[0]
    flags: dict[str, bool] = {}
    for name, label in (("require_compaction", "compaction"), ("skip_next_interval", "skip interval")):
        flag_path = turn_dir / f"{artifact_prefix}_agent_context_assist_{name}"
        invalid_flag = f"invalid saved agent context assist {label} flag"
        flag_artifact = read_first_present_state_json_artifact((flag_path,), invalid_flag)
        value = flag_artifact[1] if flag_artifact is not None else False
        if not isinstance(value, bool):
            raise ValueError(f"{invalid_flag}: {flag_path}")
        flags[name] = value
    return summary.strip(), flags["require_compaction"], flags["skip_next_interval"]


def load_state_agent_file_contexts(turn_dir: Path) -> tuple[tuple[str, str], ...] | None:
    artifact = read_first_present_state_json_artifact(
        (turn_dir / "response_agent_file_contexts",), "agent file contexts must contain JSON"
    )
    return normalize_state_agent_file_contexts(artifact[1]) if artifact is not None else None


def normalize_state_agent_file_contexts(entries: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(entries, list):
        raise ValueError("agent file contexts must contain an array")
    contexts: list[tuple[str, str]] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or set(entry) != {"path", "section"}:
            raise ValueError(f"agent file context entry {index} must contain path and section fields")
        path = entry["path"]
        section = entry["section"]
        if not isinstance(path, str) or not path:
            raise ValueError(f"agent file context entry {index} path must be a non-empty string")
        if not isinstance(section, str):
            raise ValueError(f"agent file context entry {index} section must be a string")
        contexts.append((path, section))
    return tuple(contexts)


def load_reused_agent_readfile_contexts(
    turn_dir: Path, output: str,
) -> tuple[tuple[str, str], ...] | None:
    contexts = parse_file_contexts(output)
    return contexts if contexts is not None else load_state_agent_file_contexts(turn_dir)


def load_reused_agent_media_urls(
    turn_dir: Path,
    tool_call: AgentToolCall,
    output: str,
    tool_call_index: int,
    media_type: str,
) -> tuple[str, ...]:
    if (
        tool_call.tool != f"load_{media_type}_from_storage"
        or not output or output == AGENT_TOOL_NOT_EXECUTED_OUTPUT
        or output.startswith("ERROR:")
    ):
        return ()
    artifact_path = turn_dir / f"response_agent_{media_type}_urls_{tool_call_index}"
    artifact = read_first_present_state_json_artifact(
        (artifact_path,), f"agent {media_type} URLs must contain JSON"
    )
    if artifact is None:
        raise ValueError(f"saved agent {media_type} URLs are missing: {artifact_path}")
    media_urls = artifact[1]
    if (
        not isinstance(media_urls, list) or not media_urls
        or any(
            not isinstance(media_url, str)
            or not media_url.startswith("data:")
            or ";base64," not in media_url
            for media_url in media_urls
        )
    ):
        raise ValueError(f"invalid saved agent {media_type} URLs: {artifact_path}")
    return tuple(media_urls)


def load_reused_agent_image_urls(
    turn_dir: Path,
    tool_call: AgentToolCall,
    output: str,
    tool_call_index: int,
) -> tuple[str, ...]:
    return load_reused_agent_media_urls(
        turn_dir, tool_call, output, tool_call_index, "image"
    )


def load_reused_agent_audio_urls(
    turn_dir: Path,
    tool_call: AgentToolCall,
    output: str,
    tool_call_index: int,
) -> tuple[str, ...]:
    return load_reused_agent_media_urls(
        turn_dir, tool_call, output, tool_call_index, "audio"
    )


def parse_reused_agent_tool_call_value(
    value: Any,
    expires_schema: dict[str, Any] = AGENT_EXPIRES_IN_TURNS_SCHEMA,
) -> AgentToolCall | None:
    if not isinstance(value, dict):
        raise ValueError("reused agent response must contain a JSON object")
    tool_name = value.get("tool")
    if not isinstance(tool_name, str) or not tool_name:
        raise ValueError("reused agent response must contain a tool name")
    arguments = {key: argument for key, argument in value.items() if key != "tool"}
    if tool_name == AGENT_META_CONTEXT_CONTROL_TOOL and arguments.get("action") == "summary":
        return None
    if tool_name == "readfile":
        tool_name = AGENT_LOAD_FILE_FROM_STORAGE_TOOL
    if tool_name == AGENT_LOAD_FILE_FROM_STORAGE_TOOL and set(arguments) == {"path"}:
        arguments = {"paths": [arguments["path"]]}
    profile_name = ""
    if tool_name.startswith("agent_"):
        try:
            profile_name = validate_agent_profile_name(tool_name[len("agent_"):])
        except ValueError as exc:
            raise ValueError(f"reused agent profile tool has an invalid name: {tool_name}") from exc
        tool_name = AGENT_AGENT_TOOL
    tool_call = parse_agent_tool_arguments(tool_name, arguments, expires_schema=expires_schema)
    return replace(tool_call, profile_name=profile_name) if tool_call is not None and profile_name else tool_call


def parse_reused_agent_tool_calls(
    response: str,
    expires_schema: dict[str, Any] = AGENT_EXPIRES_IN_TURNS_SCHEMA,
    response_json_repair: bool = False,
) -> list[AgentToolCall | None]:
    try:
        value = parse_json_response(response, response_json_repair)
    except (ValueError, TypeError) as exc:
        raise ValueError("reused agent response must contain a JSON tool call") from exc
    if isinstance(value, dict) and "tool_calls" in value:
        if set(value) != {"tool_calls"}:
            raise ValueError("reused agent response tool_calls must be the only field")
        values = value["tool_calls"]
        if not isinstance(values, list) or not values:
            raise ValueError("reused agent response tool_calls must be a non-empty array")
    else:
        values = [value]
    return [parse_reused_agent_tool_call_value(entry, expires_schema) for entry in values]


def parse_reused_agent_tool_outputs(output: str, tool_call_count: int) -> list[str]:
    if tool_call_count < 1:
        raise ValueError("reused agent tool call count must be positive")
    if tool_call_count == 1:
        return [output]
    if not output:
        return [""] * tool_call_count
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        raise ValueError("reused agent tool outputs must contain a JSON object") from exc
    if not isinstance(value, dict) or set(value) != {"tool_outputs"}:
        raise ValueError("reused agent tool outputs must contain only tool_outputs")
    outputs = value["tool_outputs"]
    if (
        not isinstance(outputs, list) or len(outputs) != tool_call_count
        or any(not isinstance(entry, str) for entry in outputs)
    ):
        raise ValueError("reused agent tool outputs must match the tool call count")
    return outputs


def parse_reused_agent_meta_task_list(
    output: str,
    task_list: list[dict[str, Any]] | None = None,
    operations: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    try:
        value = json.loads(output)
    except json.JSONDecodeError:
        if task_list is not None and operations is not None:
            try:
                updated_tasks = apply_agent_meta_task_operations(task_list, operations)
            except ValueError:
                pass
            else:
                if format_agent_meta_task_list(updated_tasks) == output:
                    return updated_tasks
        if output == "No tasks.":
            return []
        tasks: list[dict[str, Any]] = []
        for line in output.split("\n"):
            match = re.fullmatch(
                r"([1-9][0-9]*)\. \[(" + "|".join(META_TASK_STATUS_SCHEMA["enum"]) + r")\] (.*)", line
            )
            if match is not None and int(match.group(1)) == len(tasks) + 1:
                tasks.append({"task": match.group(3), "status": match.group(2)})
            elif tasks:
                tasks[-1]["task"] += "\n" + line
            else:
                raise ValueError("saved meta_task_list output must contain a task list")
        task_list = normalize_agent_meta_task_list(tasks)
        if format_agent_meta_task_list(task_list) != output:
            raise ValueError("saved meta_task_list output has an invalid task list")
        return limit_agent_meta_task_list(task_list)
    return limit_agent_meta_task_list(normalize_agent_meta_task_list(value))


def reused_agent_tool_execution(
    turn_dir: Path,
    tool_call: AgentToolCall,
    output: str,
    task_list: list[dict[str, Any]],
    meta_task_list_snapshot: tuple[dict[str, Any], ...] | None = None,
    tool_call_index: int = 0,
) -> AgentToolExecution:
    contexts = None
    snapshot = None
    if output and output != AGENT_TOOL_NOT_EXECUTED_OUTPUT:
        if tool_call.tool == AGENT_LOAD_FILE_FROM_STORAGE_TOOL:
            if not output.startswith("ERROR:"):
                contexts = load_reused_agent_readfile_contexts(turn_dir, output)
        elif tool_call.tool == AGENT_PATCH_TOOL:
            contexts = load_state_agent_file_contexts(turn_dir)
        elif (
            tool_call.tool == AGENT_META_TASK_LIST_TOOL
            and not output.startswith("ERROR:") and isinstance(tool_call.arguments, dict)
        ):
            if meta_task_list_snapshot is not None:
                snapshot = meta_task_list_snapshot
            else:
                try:
                    snapshot = tuple(parse_reused_agent_meta_task_list(
                        output, task_list, tool_call.arguments.get("operations")
                    ))
                except ValueError as exc:
                    raise ValueError(f"invalid saved meta_task_list output: {turn_dir} ({exc})") from exc
    return AgentToolExecution(
        output, readfile_contexts=contexts, meta_task_list=snapshot,
        image_urls=load_reused_agent_image_urls(turn_dir, tool_call, output, tool_call_index),
        audio_urls=load_reused_agent_audio_urls(turn_dir, tool_call, output, tool_call_index),
    )


def apply_agent_tool_result(
    state: AgentResultState,
    tool_call: AgentToolCall,
    execution: AgentToolExecution,
    *,
    state_turn: int,
    tool_call_index: int,
    turn_unix_time: int | None = None,
    preceding_patch_tool_call: AgentToolCall | None = None,
    file_context_ids: dict[str, int] | None = None,
) -> AgentToolExecution:
    successful = execution.output != AGENT_TOOL_NOT_EXECUTED_OUTPUT and not execution.output.startswith("ERROR:")
    if successful and tool_call.tool == AGENT_META_CONTEXT_CONTROL_TOOL and state.file_contexts is not None:
        try:
            apply_agent_context_control(
                tool_call, state.file_contexts, state.turns, state.file_expires_in_turns,
                state.pinned_paths, state.pinned_turn_numbers,
            )
        except ValueError as exc:
            execution = replace(execution, output=f"ERROR: Failed to pin context: {exc}")
            successful = False
    if successful and tool_call.tool in AGENT_CONTEXT_REMOVAL_TOOLS and state.file_contexts is not None:
        try:
            execution = replace(
                execution, output=apply_agent_context_removal(tool_call, state, file_context_ids)
            )
        except ValueError as exc:
            execution = replace(execution, output=f"ERROR: Failed to remove context: {exc}")
            successful = False
    readfile_contexts = execution.readfile_contexts
    if readfile_contexts is not None and state.file_contexts is not None:
        paths = {path for path, _ in readfile_contexts}
        pinned_refreshed_paths = agent_pinned_file_paths(
            state.turns, state.pinned_paths, state.pinned_turn_numbers
        ).intersection(paths)
        pinned_contexts = [
            context for context in readfile_contexts if context[0] in pinned_refreshed_paths
        ]
        remove_agent_initial_file_contexts(
            state.file_contexts, state.file_expires_in_turns, state.pinned_paths, paths
        )
        state.file_contexts.extend(pinned_contexts)
        state.file_expires_in_turns.update(
            agent_file_context_expirations(pinned_contexts, tool_call.expires_in_turns)
        )
        state.pinned_paths.update(pinned_refreshed_paths)
        remove_agent_history_file_contexts(state.turns, pinned_refreshed_paths)
        readfile_contexts = tuple(
            context for context in readfile_contexts if context[0] not in pinned_refreshed_paths
        )
    record_agent_tool_history(
        state.turns, state.active_task,
        "\n\n".join(value for value in (state.active_context, tool_call.context) if value),
        tool_call, execution.output, turn_unix_time=turn_unix_time,
        readfile_contexts=readfile_contexts,
        preceding_patch_tool_call=preceding_patch_tool_call,
        state_turn=state_turn, tool_call_index=tool_call_index,
        image_urls=execution.image_urls,
        audio_urls=execution.audio_urls,
    )
    if preceding_patch_tool_call is not None:
        return execution
    if successful and tool_call.tool == AGENT_META_TASK_LIST_TOOL and execution.meta_task_list is not None:
        state.meta_task_list = limit_agent_meta_task_list(normalize_agent_meta_task_list(list(execution.meta_task_list)))
    if successful and execution.output and tool_call.tool == AGENT_AGENT_TOOL and not tool_call.profile_name:
        state.active_task = tool_call.task
        state.active_context = tool_call.context
        if state.context_summary is not None:
            state.context_summary.active_context_checksum = ""
    return execution


def build_agent_turn_metadata(
    state: AgentResultState,
    *,
    include_file_contexts: bool = True,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for number, turn in enumerate(state.turns):
        if turn.purge_in_turns is not None and turn.purge_in_turns <= 0:
            continue
        readfile_contexts: dict[str, int | None] | None = None
        if turn.readfile_contexts is not None:
            readfile_contexts = {}
            for path, section in turn.readfile_contexts:
                expiry = (file_context_attributes(section) or {}).get("expires_in_turns")
                readfile_contexts[path] = coerce_int(expiry, turn.expires_in_turns) if expiry is not None else None
        entries.append({
            "number": number, "state_turn": turn.state_turn, "tool_call_index": turn.tool_call_index,
            "context": turn.context, "turn_unix_time": turn.turn_unix_time,
            "expires_in_turns": turn.expires_in_turns, "purge_in_turns": turn.purge_in_turns,
            "removal_reason": turn.removal_reason, "readfile_contexts": readfile_contexts,
        })
    return {
        "turn_number_base": 0,
        "turn_range": [entries[0]["number"], entries[-1]["number"]] if entries else [],
        "turn_count": len(state.turns), "turns": entries,
        "file_expires_in_turns": state.file_expires_in_turns.copy(),
        "pinned_file_paths": sorted(state.pinned_paths),
        "pinned_turn_numbers": sorted(state.pinned_turn_numbers),
        "active_task": state.active_task, "active_context": state.active_context,
        "meta_task_list": [task.copy() for task in state.meta_task_list],
        "file_contexts": (
            [{"path": path, "section": section} for path, section in state.file_contexts]
            if include_file_contexts and state.file_contexts is not None else None
        ),
    }


def load_reused_agent_turn_metadata(
    state_session_dir: Path,
    selected_turn_dir: Path,
    expires_schema: dict[str, Any],
    response_json_repair: bool,
    runtime_state: dict[str, Any] | None = None,
    *,
    artifact_prefixes: tuple[str, ...] = ("response", "request"),
) -> ReusedAgentHistory | None:
    artifact_path = selected_turn_dir / f"{artifact_prefixes[0]}_agent_runtime_state"
    metadata = runtime_state["turn_metadata"] if runtime_state is not None else None
    if metadata is None:
        artifact = read_first_present_state_json_artifact(
            tuple(selected_turn_dir / f"{prefix}_agent_turn_metadata" for prefix in artifact_prefixes),
            "invalid saved agent turn metadata",
        )
        if artifact is None:
            return None
        artifact_path, metadata = artifact
    invalid_metadata = f"invalid saved agent turn metadata: {artifact_path}"
    if isinstance(metadata, dict):
        metadata.pop("meta_notepad", None)
    expected_fields = {
        "turn_range", "turn_count", "turns", "file_expires_in_turns",
        "pinned_file_paths", "pinned_turn_numbers", "active_task", "active_context", "meta_task_list",
    }
    if not isinstance(metadata, dict) or not (
        expected_fields <= set(metadata) <= expected_fields | {"turn_number_base", "file_contexts"}
    ):
        raise ValueError(invalid_metadata)
    turn_number_base = saved_agent_turn_number_base(metadata)
    if (
        not is_integer(metadata["turn_count"]) or not isinstance(metadata["turns"], list)
        or not isinstance(metadata["active_task"], str) or not isinstance(metadata["active_context"], str)
    ):
        raise ValueError(invalid_metadata)
    file_expirations = metadata["file_expires_in_turns"]
    if not isinstance(file_expirations, dict) or any(
        not isinstance(path, str) or not path or not is_integer(expiry)
        for path, expiry in file_expirations.items()
    ):
        raise ValueError(invalid_metadata)
    if metadata.get("file_contexts") is not None:
        saved_contexts = normalize_state_agent_file_contexts(metadata["file_contexts"])
        saved_paths = [path for path, _ in saved_contexts]
        if len(set(saved_paths)) != len(saved_paths) or set(saved_paths) != set(file_expirations):
            raise ValueError(invalid_metadata)
    pinned_paths = metadata["pinned_file_paths"]
    if not isinstance(pinned_paths, list) or any(not isinstance(path, str) or not path for path in pinned_paths):
        raise ValueError(invalid_metadata)
    selected_turn = int(selected_turn_dir.name)
    entry_fields = {
        "number", "state_turn", "tool_call_index", "context", "turn_unix_time",
        "expires_in_turns", "purge_in_turns", "removal_reason", "readfile_contexts",
    }
    numbers: list[int] = []
    for entry in metadata["turns"]:
        if not isinstance(entry, dict) or set(entry) != entry_fields:
            raise ValueError(invalid_metadata)
        if (
            not is_integer(entry["number"], turn_number_base)
            or entry["number"] >= metadata["turn_count"] + turn_number_base
            or not is_integer(entry["state_turn"]) or entry["state_turn"] > selected_turn
            or not is_integer(entry["tool_call_index"]) or not is_integer(entry["expires_in_turns"])
            or entry["purge_in_turns"] is not None and not is_integer(entry["purge_in_turns"], 1)
            or entry["turn_unix_time"] is not None and not is_integer(entry["turn_unix_time"])
            or not isinstance(entry["context"], str) or not isinstance(entry["removal_reason"], str)
        ):
            raise ValueError(invalid_metadata)
        contexts = entry["readfile_contexts"]
        if contexts is not None and (
            not isinstance(contexts, dict) or any(
                not isinstance(path, str) or not path or expiry is not None and not is_integer(expiry)
                for path, expiry in contexts.items()
            )
        ):
            raise ValueError(invalid_metadata)
        numbers.append(entry["number"])
    if numbers != sorted(set(numbers)):
        raise ValueError(invalid_metadata)
    turn_range = metadata["turn_range"]
    if (
        not isinstance(turn_range, list)
        or any(not is_integer(number, turn_number_base) for number in turn_range)
        or turn_range != ([numbers[0], numbers[-1]] if numbers else [])
    ):
        raise ValueError(invalid_metadata)
    pinned_numbers = metadata["pinned_turn_numbers"]
    if not isinstance(pinned_numbers, list) or any(
        not is_integer(number, turn_number_base) or number not in numbers for number in pinned_numbers
    ):
        raise ValueError(invalid_metadata)
    for entry in metadata["turns"]:
        entry["number"] -= turn_number_base
    metadata["turn_range"] = [number - turn_number_base for number in metadata["turn_range"]]
    metadata["pinned_turn_numbers"] = [number - turn_number_base for number in metadata["pinned_turn_numbers"]]
    metadata["turn_number_base"] = 0
    task_list = limit_agent_meta_task_list(normalize_agent_meta_task_list(metadata["meta_task_list"]))
    removed_turn = AgentTurn(task="", context="", tool_call=AgentToolCall(tool=AGENT_AGENT_TOOL), output="", purge_in_turns=0)
    turns = [removed_turn] * metadata["turn_count"]
    sources: dict[int, tuple[str, list[AgentToolCall | None], list[str]]] = {}
    for entry in metadata["turns"]:
        source_turn = entry["state_turn"]
        source_dir = last_completed_state_turn(state_session_dir, source_turn)
        if source_turn not in sources:
            tool_calls = parse_reused_agent_tool_calls(
                read_state_artifact(source_dir / "response"), expires_schema, response_json_repair
            )
            tool_outputs = parse_reused_agent_tool_outputs(
                read_optional_state_artifact(source_dir / "response_agent_tool_output") or "", len(tool_calls)
            )
            sources[source_turn] = (read_state_artifact(source_dir / "request_task"), tool_calls, tool_outputs)
        task, tool_calls, tool_outputs = sources[source_turn]
        call_index = entry["tool_call_index"]
        if call_index >= len(tool_calls):
            raise ValueError(invalid_metadata)
        tool_call = tool_calls[call_index]
        if tool_call is None:
            metadata["pinned_turn_numbers"] = [number for number in metadata["pinned_turn_numbers"] if number != entry["number"]]
            continue
        output = tool_outputs[call_index]
        context_index = call_index
        if (
            call_index + 1 < len(tool_calls) and tool_calls[call_index + 1] is not None
            and is_agent_patch_readfile_companion(tool_call, tool_calls[call_index + 1])
        ):
            context_index += 1
            output = join_prompt_sections(output, agent_readfile_error_output(tool_outputs[context_index]))
        contexts = entry["readfile_contexts"]
        readfile_contexts: tuple[tuple[str, str], ...] | None = None
        if contexts is not None:
            restored_contexts: list[tuple[str, str]] = []
            if contexts:
                source_contexts = dict(load_reused_agent_readfile_contexts(source_dir, tool_outputs[context_index]) or ())
                if any(path not in source_contexts for path in contexts):
                    source_contexts.update(load_state_agent_file_contexts(source_dir) or ())
                for path, expiry in contexts.items():
                    if path not in source_contexts:
                        raise ValueError(invalid_metadata)
                    section = source_contexts[path]
                    if expiry is not None:
                        section = agent_file_context_section(section, expiry)
                    restored_contexts.append((path, section))
            readfile_contexts = tuple(restored_contexts)
        turns[entry["number"]] = AgentTurn(
            task=task, context=entry["context"], tool_call=tool_call, output=output,
            turn_unix_time=entry["turn_unix_time"], expires_in_turns=entry["expires_in_turns"],
            purge_in_turns=entry["purge_in_turns"], removal_reason=entry["removal_reason"],
            readfile_contexts=readfile_contexts, state_turn=source_turn, tool_call_index=call_index,
            image_urls=(
                load_reused_agent_image_urls(source_dir, tool_call, output, call_index)
                if entry["purge_in_turns"] is None else ()
            ),
            audio_urls=(
                load_reused_agent_audio_urls(source_dir, tool_call, output, call_index)
                if entry["purge_in_turns"] is None else ()
            ),
        )
    return reused_agent_runtime_history(
        ReusedAgentHistory(
            turns=tuple(turns), active_task=metadata["active_task"], active_context=metadata["active_context"],
            meta_task_list=tuple(task_list), turn_metadata=metadata,
        ),
        runtime_state, turn_dir=selected_turn_dir, default_expires_in_turns=expires_schema["default"],
        artifact_prefixes=artifact_prefixes,
    )


def load_completed_agent_tool_outputs(turn_dir: Path, tool_call_count: int) -> list[str]:
    output = read_optional_state_artifact(turn_dir / "response_agent_tool_output")
    if output is None:
        return []
    outputs = parse_reused_agent_tool_outputs(output, tool_call_count)
    for index, value in enumerate(outputs):
        if value == AGENT_TOOL_NOT_EXECUTED_OUTPUT:
            return outputs[:index]
    return outputs


def resume_reused_agent_turn(
    history: ReusedAgentHistory,
    turn_dir: Path,
    expires_schema: dict[str, Any],
    response_json_repair: bool,
) -> ReusedAgentHistory:
    selected_turn = int(turn_dir.name)
    response = read_optional_state_artifact(turn_dir / "response")
    if response is None:
        return replace(history, next_state_turn=selected_turn)
    try:
        calls = parse_reused_agent_tool_calls(response, expires_schema, response_json_repair)
    except ValueError:
        summary = history.context_summary
        summary_saved = summary is not None and summary.generated_turn == selected_turn and summary.content == response.strip()
        return replace(history, next_state_turn=selected_turn + 1 if summary_saved else selected_turn)
    if any(call is None for call in calls):
        return replace(history, next_state_turn=selected_turn + 1)
    tool_calls = [call for call in calls if call is not None]
    saved_outputs = load_completed_agent_tool_outputs(turn_dir, len(tool_calls))
    recorded_turns = {turn.tool_call_index: turn for turn in history.turns if turn.state_turn == selected_turn}
    processed_count = max(recorded_turns, default=-1) + 1
    if processed_count > len(tool_calls):
        raise ValueError(f"saved agent tool progress exceeds the response: {turn_dir}")
    completed_count = max(processed_count, len(saved_outputs))
    completed_outputs = saved_outputs + [
        recorded_turns[index].output if index in recorded_turns else ""
        for index in range(len(saved_outputs), completed_count)
    ]
    if completed_count > processed_count:
        metadata = history.turn_metadata or {}
        saved_contexts = metadata.get("file_contexts")
        state = AgentResultState(
            turns=list(history.turns), active_task=history.active_task, active_context=history.active_context,
            meta_task_list=list(history.meta_task_list), context_summary=history.context_summary,
            file_contexts=(
                list(normalize_state_agent_file_contexts(saved_contexts))
                if saved_contexts is not None else None
            ),
            file_expires_in_turns=metadata.get("file_expires_in_turns", {}).copy(),
            pinned_paths=set(metadata.get("pinned_file_paths", ())),
            pinned_turn_numbers=set(metadata.get("pinned_turn_numbers", ())),
        )
        turn_unix_time = state_artifact_last_modified_time(turn_dir / "response")
        for index in range(processed_count, completed_count):
            tool_call = tool_calls[index]
            execution = reused_agent_tool_execution(
                turn_dir, tool_call, completed_outputs[index], state.meta_task_list, tool_call_index=index,
            )
            preceding_patch_tool_call = (
                tool_calls[index - 1] if index > 0 and is_agent_patch_readfile_companion(tool_calls[index - 1], tool_call)
                else None
            )
            apply_agent_tool_result(
                state, tool_call, execution, state_turn=selected_turn, tool_call_index=index,
                turn_unix_time=turn_unix_time, preceding_patch_tool_call=preceding_patch_tool_call,
                file_context_ids=(
                    history.runtime_state["file_context_ids"]
                    if history.runtime_state is not None else None
                ),
            )
        history = replace(
            history, turns=tuple(state.turns), active_task=state.active_task, active_context=state.active_context,
            meta_task_list=tuple(state.meta_task_list),
            turn_metadata=(
                build_agent_turn_metadata(state, include_file_contexts=saved_contexts is not None)
                if history.turn_metadata is not None else None
            ),
        )
    pending_result = None
    if completed_count < len(tool_calls):
        pending_result = AgentModelResult(
            response=format_agent_tool_calls(tool_calls),
            reasoning=read_optional_state_artifact(turn_dir / "response_reasoning") or "",
            turn_dir=turn_dir, turn_unix_time=state_artifact_last_modified_time(turn_dir / "response"),
            tool_calls=tuple(tool_calls), reasoning_items=load_state_reasoning_items(turn_dir),
        )
    return replace(
        history, next_state_turn=selected_turn + 1, pending_model_result=pending_result,
        completed_tool_outputs=tuple(completed_outputs) if pending_result is not None else (),
    )


def load_reused_session_agent_history(
    state_session_dir: Path,
    turn: int | None = None,
    expires_schema: dict[str, Any] = AGENT_EXPIRES_IN_TURNS_SCHEMA,
    response_json_repair: bool = False,
    *,
    resume_from_request: bool = False,
) -> ReusedAgentHistory:
    selected_turn_dir = last_completed_state_turn(state_session_dir, turn, required_file=STATE_RESUMABLE_AGENT_TURN_ARTIFACTS)
    selected_turn = int(selected_turn_dir.name)
    artifact_prefixes = ("request",) if resume_from_request else ("response", "request")
    runtime_state = load_state_agent_runtime_state(selected_turn_dir, artifact_prefixes=artifact_prefixes)
    reused_history = load_reused_agent_turn_metadata(
        state_session_dir, selected_turn_dir, expires_schema, response_json_repair,
        runtime_state=runtime_state, artifact_prefixes=artifact_prefixes,
    )
    if reused_history is not None:
        if resume_from_request:
            return replace(reused_history, next_state_turn=selected_turn)
        return resume_reused_agent_turn(reused_history, selected_turn_dir, expires_schema, response_json_repair)
    turn_directories = iter_completed_state_turn_directories(
        state_session_dir, selected_turn - 1 if resume_from_request else selected_turn
    )
    turns: list[AgentTurn] = []
    active_task = ""
    active_context = ""
    task_list: list[dict[str, Any]] = []
    context_summary: AgentContextSummary | None = None
    has_summary_turn = False
    selected_controller_turn = False
    runtime_history = reused_agent_runtime_history(ReusedAgentHistory((), "", ""), runtime_state)
    for turn_number, turn_dir in turn_directories:
        saved_task_list_text = read_optional_state_artifact(turn_dir / "response_agent_meta_task_list")
        if saved_task_list_text is not None:
            try:
                task_list = parse_reused_agent_meta_task_list(saved_task_list_text)
            except ValueError as exc:
                raise ValueError(f"invalid saved meta_task_list snapshot: {turn_dir} ({exc})") from exc
        response_path = turn_dir / "response"
        response = read_state_artifact(response_path)
        turn_unix_time = state_artifact_last_modified_time(response_path)
        saved_summary = (
            runtime_history.context_summary if turn_number == selected_turn and runtime_state is not None
            else load_state_agent_context_summary(turn_dir, expires_schema["default"])
        )
        try:
            tool_calls = parse_reused_agent_tool_calls(response, expires_schema, response_json_repair)
        except ValueError as exc:
            if (
                saved_summary is not None and saved_summary.content and response.strip() == saved_summary.content
                and (saved_summary.generated_turn == turn_number or (turn_dir / "response_agent_context_summary").is_file())
            ):
                tool_calls = []
            elif turn_number == selected_turn:
                raise ValueError(f"selected session turn is not an agent controller turn: {turn_dir} ({exc})") from exc
            else:
                continue
        tool_outputs: list[str] = []
        if any(call is not None for call in tool_calls):
            output = read_optional_state_artifact(turn_dir / "response_agent_tool_output") or ""
            try:
                tool_outputs = parse_reused_agent_tool_outputs(output, len(tool_calls))
                if turn_number == selected_turn:
                    selected_controller_turn = True
                    tool_outputs = load_completed_agent_tool_outputs(turn_dir, len(tool_calls))
            except ValueError as exc:
                if turn_number == selected_turn:
                    raise ValueError(f"selected session turn has invalid agent tool output: {turn_dir} ({exc})") from exc
                continue
        elif saved_summary is not None and saved_summary.content:
            has_summary_turn = True
        else:
            continue
        if saved_summary is not None:
            context_summary = saved_summary
            if agent_context_checksum(active_context) == saved_summary.active_context_checksum:
                active_context = ""
        state = AgentResultState(
            turns=turns, active_task=read_state_artifact(turn_dir / "request_task"),
            active_context=active_context, meta_task_list=task_list, context_summary=context_summary,
        )
        snapshot = tuple(task_list) if saved_task_list_text is not None else None
        for index, (tool_call, tool_output) in enumerate(zip(tool_calls, tool_outputs)):
            if tool_call is None:
                continue
            execution = reused_agent_tool_execution(
                turn_dir, tool_call, tool_output, state.meta_task_list, snapshot,
                tool_call_index=index,
            )
            preceding_patch_tool_call = (
                tool_calls[index - 1] if index > 0 and is_agent_patch_readfile_companion(tool_calls[index - 1], tool_call)
                else None
            )
            apply_agent_tool_result(
                state, tool_call, execution, state_turn=turn_number, tool_call_index=index,
                turn_unix_time=turn_unix_time, preceding_patch_tool_call=preceding_patch_tool_call,
            )
        active_task = state.active_task
        active_context = state.active_context
        task_list = state.meta_task_list
    if not resume_from_request and not (turns or has_summary_turn or selected_controller_turn):
        raise ValueError(f"selected session turn is not an agent controller turn: {selected_turn_dir}")
    history = replace(
        runtime_history, turns=tuple(turns),
        active_task=read_state_artifact(selected_turn_dir / "request_task") if resume_from_request else active_task,
        active_context=active_context, meta_task_list=tuple(task_list),
        context_summary=runtime_history.context_summary if runtime_state is not None else context_summary,
    )
    if runtime_state is None:
        history = reused_agent_runtime_history(
            history, None, turn_dir=selected_turn_dir, default_expires_in_turns=expires_schema["default"],
            artifact_prefixes=artifact_prefixes,
        )
    if resume_from_request:
        return replace(history, next_state_turn=selected_turn)
    return resume_reused_agent_turn(history, selected_turn_dir, expires_schema, response_json_repair)


def reused_agent_context_pins(
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int] | None = None,
    initial_pinned_paths: set[str] | None = None,
    turn_number_base: int = 0,
    file_context_ids: dict[str, int] | None = None,
) -> tuple[set[str], set[int]]:
    if file_expires_in_turns is None:
        file_expires_in_turns = agent_file_context_expirations(file_contexts)
    pinned_paths = set(initial_pinned_paths or ())
    pinned_turn_numbers: set[int] = set()
    replayed_turns: list[AgentTurn] = []
    previous_state_turn: int | None = None
    for turn in turns:
        if turn.state_turn is None or turn.state_turn != previous_state_turn:
            advance_agent_history_purges(replayed_turns, pinned_turn_numbers)
            advance_agent_file_context_expirations(file_contexts, file_expires_in_turns, pinned_paths)
        if turn.output != AGENT_TOOL_NOT_EXECUTED_OUTPUT and not turn.output.startswith("ERROR:"):
            try:
                if turn.tool_call.tool == AGENT_META_CONTEXT_CONTROL_TOOL:
                    apply_agent_context_control(
                        turn.tool_call, file_contexts, replayed_turns, file_expires_in_turns,
                        pinned_paths, pinned_turn_numbers, turn_number_base=turn_number_base,
                        turn_numbers=list(range(len(replayed_turns))) if turn_number_base else None,
                    )
                elif turn.tool_call.tool in AGENT_CONTEXT_REMOVAL_TOOLS:
                    apply_agent_context_removal(
                        turn.tool_call,
                        AgentResultState(
                            turns=replayed_turns, active_task="", active_context="", meta_task_list=[],
                            file_contexts=file_contexts, file_expires_in_turns=file_expires_in_turns,
                            pinned_paths=pinned_paths, pinned_turn_numbers=pinned_turn_numbers,
                        ),
                        file_context_ids,
                    )
            except ValueError:
                pass
        replayed_turns.append(turn)
        previous_state_turn = turn.state_turn
    turns[:] = replayed_turns
    return pinned_paths, pinned_turn_numbers


def agent_context_checksum(context: str) -> str:
    return hashlib.sha256(context.encode("utf-8")).hexdigest() if context else ""


def format_agent_context_summary(summary: AgentContextSummary | None, model: str = "") -> str:
    if summary is None or not summary.content:
        return ""
    return format_context_entry(
        "agent_context_summary", f"{summary.content}\n", model=model,
        attributes=f" expires_in_turns='{summary.expires_in_turns}'",
    )


def apply_agent_context_summary(
    summary: AgentContextSummary,
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
) -> None:
    remove_agent_initial_file_contexts(file_contexts, file_expires_in_turns, pinned_paths, set(summary.removed_file_paths))
    for number in summary.removed_turn_numbers:
        if not 0 <= number < len(turns):
            raise ValueError(f"summarized agent turn does not exist: turn:{number}")
        turns[number] = replace(
            turns[number], task="", context="", output="", readfile_contexts=(), purge_in_turns=0,
            image_urls=(), audio_urls=(),
            removal_reason="This agent turn was removed by context management.",
        )
    pinned_turn_numbers.difference_update(summary.removed_turn_numbers)


def agent_context_assist_reviewed_file_context(request_text: str, context: str) -> str:
    return "\n".join(section for _, section in parse_file_contexts(context) or () if section in request_text)


def agent_context_assist_reviewed_turn_ids(
    request_text: str, turns: list[AgentTurn], pinned_turn_numbers: set[int], model: str,
) -> tuple[int, ...]:
    reviewed_turns: dict[int, bool] = {}
    for index in agent_history_turn_numbers(turns):
        turn = turns[index]
        identifier = agent_controller_turn_number(turn, index)
        section = format_agent_history([turn], turn_numbers=[index], pinned_turn_numbers=pinned_turn_numbers, model=model)
        reviewed_turns[identifier] = reviewed_turns.get(identifier, True) and section in request_text
    return tuple(identifier for identifier, visible in reviewed_turns.items() if visible)


def remove_agent_context_turns(
    identifiers: list[int],
    *,
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
    reason: str,
) -> list[int]:
    available_turn_indexes = agent_history_turn_numbers(turns)
    retained_files = dict(file_contexts)
    removed_ids: list[int] = []
    for identifier in dict.fromkeys(identifiers):
        indexes = [
            index for index in available_turn_indexes
            if agent_controller_turn_number(turns[index], index) == identifier
        ]
        if not indexes:
            continue
        for index in indexes:
            turn = turns[index]
            contexts = list(turn.readfile_contexts or ())
            expirations = agent_file_context_expirations(contexts, turn.expires_in_turns)
            for path, section in contexts:
                retained_files[path] = section
                file_expires_in_turns[path] = expirations[path]
                if index in pinned_turn_numbers:
                    pinned_paths.add(path)
            remove_agent_history_turn(turns, index, reason)
            turns[index] = replace(turns[index], readfile_contexts=())
            pinned_turn_numbers.discard(index)
        removed_ids.append(identifier)
    file_contexts[:] = list(retained_files.items())
    return removed_ids


def apply_agent_context_assist_removals(
    remove_turn_ids: list[int],
    remove_file_ids: list[int],
    reviewed_context: str,
    reviewed_turn: int,
    *,
    file_context_ids: dict[str, int],
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
    reviewed_turn_ids: tuple[int, ...] = (),
) -> tuple[list[int], list[int]]:
    reviewed_files: dict[int, tuple[str, str]] = {}
    for path, section in parse_file_contexts(reviewed_context) or ():
        identifier = (file_context_attributes(section) or {}).get("ID", "")
        if identifier.isascii() and identifier.isdigit():
            reviewed_files[int(identifier)] = (path, section)
    current_files = dict(file_contexts)
    newer_paths: set[str] = set()
    for index, turn in enumerate(turns):
        if turn.purge_in_turns is not None:
            continue
        current_files.update(turn.readfile_contexts or ())
        if agent_controller_turn_number(turn, index) >= reviewed_turn:
            newer_paths.update(path for path, _ in turn.readfile_contexts or ())

    def file_content(section: str) -> tuple[str, ...]:
        attributes = file_context_attributes(section) or {}
        return (
            attributes.get("error", ""), attributes.get("encoding", ""),
            attributes.get("line_ending", ""), attributes.get("total_lines", ""),
            section.partition("\n")[2],
        )

    removed_paths: set[str] = set()
    removed_file_ids: list[int] = []
    for identifier in dict.fromkeys(remove_file_ids):
        reviewed_file = reviewed_files.get(identifier)
        if reviewed_file is None:
            continue
        path, section = reviewed_file
        if (
            file_context_ids.get(path) != identifier or path not in current_files
            or path in newer_paths or file_content(current_files[path]) != file_content(section)
        ):
            continue
        removed_paths.add(path)
        removed_file_ids.append(identifier)
    if removed_paths:
        remove_agent_initial_file_contexts(file_contexts, file_expires_in_turns, pinned_paths, removed_paths)
        remove_agent_history_file_contexts(turns, removed_paths)
    removed_turn_ids = remove_agent_context_turns(
        [
            identifier for identifier in remove_turn_ids
            if identifier < reviewed_turn and identifier in reviewed_turn_ids
        ],
        file_contexts=file_contexts, turns=turns, file_expires_in_turns=file_expires_in_turns,
        pinned_paths=pinned_paths, pinned_turn_numbers=pinned_turn_numbers,
        reason="This agent turn was removed by context assist.",
    )
    return removed_turn_ids, removed_file_ids


def agent_context_removal_candidates(
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
    active_context: str,
) -> Iterator[tuple[str, int]]:
    candidates = [
        (number in pinned_turn_numbers, 0, turns[number].expires_in_turns, number, "turn", number)
        for number in agent_history_turn_numbers(turns)
    ] + [
        (path in pinned_paths, 1, file_expires_in_turns[path], index, "file", index)
        for index, (path, _) in enumerate(file_contexts)
    ]
    if active_context:
        candidates.append((True, 2, 0, 0, "active", 0))
    for _, _, _, _, kind, index in sorted(candidates):
        yield kind, index


def update_agent_context_summary(
    summary: AgentContextSummary,
    content: str,
    active_context: str,
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    file_expires_in_turns: dict[str, int],
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
    *,
    current_turn: int,
    expires_in_turns: int = AGENT_EXPIRES_IN_TURNS_DEFAULT,
    compaction: AgentContextCompaction | None = None,
) -> str:
    summary.content = normalize_agent_context_summary(content)
    summary.expires_in_turns = expires_in_turns
    summary.generated_turn = current_turn
    if compaction is None:
        return active_context
    summary.removed_file_paths = tuple(sorted(set(summary.removed_file_paths).union(compaction.removed_file_paths)))
    summary.removed_turn_numbers = tuple(sorted(set(summary.removed_turn_numbers).union(compaction.removed_turn_numbers)))
    if compaction.active_context_checksum:
        summary.active_context_checksum = compaction.active_context_checksum
    apply_agent_context_summary(summary, file_contexts, turns, file_expires_in_turns, pinned_paths, pinned_turn_numbers)
    return "" if agent_context_checksum(active_context) == summary.active_context_checksum else active_context


def format_agent_token_estimate_context(
    current_token_estimate: int,
    token_limit: int,
    prior_token_estimates: list[tuple[int, int]] | None = None,
    current_turn: int | None = None,
    response_token_estimate: int = 0,
) -> str:
    estimates = (prior_token_estimates or [])[-AGENT_PRIOR_TOKEN_ESTIMATES_MAX_TURNS:]
    prior_lines = "\n".join(f"{turn} {estimate}" for turn, estimate in sorted(estimates, reverse=True))
    if current_turn is None:
        current_turn = estimates[-1][0] + 1 if estimates else 0
    return (
        f"<current_token_estimate token_estimate='{current_token_estimate}' "
        f"response_token_estimate='{response_token_estimate}' "
        f"usable_input_token_limit='{max(0, token_limit - response_token_estimate)}' "
        f"token_limit='{token_limit}' turn='{current_turn}'/>\n"
        f"<prior_token_estimates>\n{prior_lines}\n</prior_token_estimates>"
    )


def build_agent_request_prompts(
    system_prompt: str,
    task: str,
    context: str | None,
    response_format: str = "text",
    json_schema: dict[str, Any] | None = None,
    additional_prompt: str = "",
    current_unix_time: int | None = None,
    additional_instructions: str = "",
    instruction_prefix: str = "",
    instruction_suffix: str = "",
    context_prefix: str = "",
    shell_networking: bool = False,
    pinned_file_paths: set[str] | None = None,
) -> tuple[str, str]:
    if current_unix_time is None:
        current_unix_time = int(time.time())
    current_datetime = time.strftime(
        "%Y-%m-%dT%H:%M:%S%z", time.localtime(current_unix_time)
    )
    loaded_content_files = format_loaded_content_files(context) if context is not None else ""
    pinned_context = ""
    if context is not None and pinned_file_paths:
        contexts = parse_file_contexts(context)
        if contexts is not None:
            pinned_context = "\n".join(
                section for path, section in contexts if path in pinned_file_paths
            )
            context = "\n".join(
                section for path, section in contexts if path not in pinned_file_paths
            )
    instruction_text, data_prompt = build_request_prompts(
        system_prompt="", task="", context=context, response_format=response_format,
        json_schema=json_schema, additional_prompt=additional_prompt,
        current_unix_time=current_unix_time, additional_instructions=additional_instructions,
        context_prefix=join_prompt_sections(
            f"<current_datetime>{current_datetime}</current_datetime>",
            format_context_entry(
                "network_availability",
                "Shell networking: "
                f"{'enabled' if shell_networking else 'disabled'}.\n",
                include_token_count=False,
            ),
            context_prefix, loaded_content_files,
            (
                format_context_entry(
                    "pinned_files", f"{pinned_context}\n",
                    attributes=f" current_working_directory={quote_tag_attribute(os.getcwd())}",
                    include_token_count=False,
                )
                if pinned_context else ""
            ),
        ),
    )
    return join_prompt_sections(
        "The provided tags contain instructions, not data.",
        format_instruction_section("core_system_instructions", system_prompt),
        format_instruction_section("user_supplied_instructions", task),
        format_instruction_section("tool_call_instructions", instruction_text),
        instruction_prefix, instruction_suffix,
    ), data_prompt


def estimate_agent_response_tokens(model: str, turns: list[AgentTurn], token_limit: int) -> int:
    encoding = token_encoding_for_model(model)
    estimates: dict[int, int] = {}
    for index in reversed(agent_history_turn_numbers(turns)):
        turn = turns[index]
        number = agent_controller_turn_number(turn, index)
        if number not in estimates and len(estimates) >= 3:
            break
        turn = limit_agent_shell_turn_for_context(turn, model, token_limit)
        content = format_agent_history([turn], turn_numbers=[index], model=model)
        estimates[number] = estimates.get(number, 0) + len(encoding.encode(content))
    return min(
        max(0, token_limit // 4),
        max(AGENT_FILE_CONTEXT_TOKEN_RESERVE, max(estimates.values(), default=0)),
    )


def build_agent_context_window_prompts(
    *,
    model: str,
    token_limit: int,
    system_prompt: str,
    task: str,
    file_contexts: list[tuple[str, str]],
    turns: list[AgentTurn],
    active_context: str,
    pinned_paths: set[str],
    pinned_turn_numbers: set[int],
    file_expires_in_turns: dict[str, int] | None = None,
    file_context_ids: dict[str, int] | None = None,
    revision_instruction: str = "",
    controller_tools: list[dict[str, Any]] | None = None,
    hook_contents: tuple[str, ...] = (),
    meta_task_list: list[dict[str, Any]] | None = None,
    prior_token_estimates: list[tuple[int, int]] | None = None,
    context_summary: AgentContextSummary | None = None,
    context_assist_summary: str = "",
    require_compaction: bool = False,
    advance_expirations: bool = True,
    refresh_summary: bool = False,
    limit_context: bool = True,
    current_turn: int | None = None,
    compact_turns: tuple[int, int] = DEFAULT_AGENT_COMPACT_TURNS,
    last_compaction_turn: int | None = None,
    compaction_retry_turn: int | None = None,
    shell_networking: bool = False,
    tool_call_instructions: str = AGENT_TOOL_CALL_SYSTEM_PROMPT,
    task_priority_system_prompt: str = AGENT_TASK_PRIORITY_SYSTEM_PROMPT,
    summary_system_prompt: str = AGENT_SUMMARY_INSTRUCTIONS,
    prune_context: Callable[
        [AgentContextCompaction, list[AgentTurn], bool], None
    ] | None = None,
) -> tuple[str, str, int | None, AgentContextCompaction | None]:
    if controller_tools is None:
        controller_tools = AGENT_TOOL_SCHEMAS
    if file_expires_in_turns is None:
        file_expires_in_turns = agent_file_context_expirations(file_contexts)
    if file_context_ids is None:
        file_context_ids = {}
    if context_summary is None:
        context_summary = AgentContextSummary()
    if advance_expirations:
        advance_agent_history_purges(turns, pinned_turn_numbers)
        advance_agent_file_context_expirations(file_contexts, file_expires_in_turns, pinned_paths)
    context_turns = [limit_agent_shell_turn_for_context(turn, model, token_limit) if limit_context else turn for turn in turns]
    controller_context_turns = context_turns.copy()
    response_token_estimate = estimate_agent_response_tokens(model, context_turns, token_limit)
    context_token_limit = max(0, token_limit - response_token_estimate)
    visible_turn_numbers = set(agent_history_turn_numbers(turns))
    turn_numbers = list(range(len(turns)))
    visible_file_indexes = set(range(len(file_contexts)))
    active_context_checksum = agent_context_checksum(active_context)
    visible_active_context = "" if active_context_checksum == context_summary.active_context_checksum else active_context
    visible_summary = context_summary
    current_unix_time = int(time.time())
    summary_request = False

    def build_visible_prompts(current_token_estimate: int) -> tuple[str, str, int]:
        visible_context = build_agent_files_context(
            file_contexts, file_expires_in_turns, visible_file_indexes, context_turns, turn_numbers,
            visible_turn_numbers, model=model, file_context_ids=file_context_ids,
        )
        full_system_prompt, user_prompt = build_agent_followup_prompts(
            system_prompt=system_prompt, task=task, context=visible_context, turns=context_turns,
            turn_numbers=turn_numbers, visible_turn_numbers=visible_turn_numbers,
            pinned_turn_numbers=pinned_turn_numbers, active_context=visible_active_context,
            pinned_file_paths=agent_pinned_file_paths(context_turns, pinned_paths, pinned_turn_numbers),
            context_summary=visible_summary, context_assist_summary=context_assist_summary,
            revision_instruction=revision_instruction, hook_contents=hook_contents, meta_task_list=meta_task_list,
            current_token_estimate=current_token_estimate, token_limit=token_limit,
            response_token_estimate=response_token_estimate,
            prior_token_estimates=prior_token_estimates, current_unix_time=current_unix_time,
            current_turn=current_turn, summary_request=summary_request, model=model,
            shell_networking=shell_networking,
            tool_call_instructions=tool_call_instructions, task_priority_system_prompt=task_priority_system_prompt,
            summary_system_prompt=summary_system_prompt,
        )
        return full_system_prompt, user_prompt, estimate_request_tokens(
            model=model, system_prompt=full_system_prompt, user_prompt=user_prompt,
            tools=[AGENT_CONTEXT_SUMMARY_TOOL_SCHEMA] if summary_request else controller_tools,
        )

    def build_visible_prompts_with_token_estimate() -> tuple[str, str, int]:
        current_token_estimate = 0
        for _ in range(8):
            full_system_prompt, user_prompt, request_tokens = build_visible_prompts(current_token_estimate)
            if request_tokens == current_token_estimate:
                return full_system_prompt, user_prompt, request_tokens
            current_token_estimate = request_tokens
        return full_system_prompt, user_prompt, request_tokens

    def trim_visible_context(
        candidates_to_hide: Iterator[tuple[str, int]],
        token_budget: int,
    ) -> tuple[str, str, int]:
        nonlocal visible_active_context, visible_summary
        while True:
            prompts = build_visible_prompts_with_token_estimate()
            if prompts[2] <= token_budget:
                return prompts
            try:
                kind, index = next(candidates_to_hide)
            except StopIteration:
                return prompts
            if kind == "turn":
                turn = context_turns[index]
                if turn.tool_call.tool == AGENT_SHELL_TOOL and turn.output:
                    def estimate_shell_context_tokens(output: str) -> int:
                        context_turns[index] = replace(turn, output=output)
                        return build_visible_prompts_with_token_estimate()[2]

                    if estimate_shell_context_tokens("") <= token_budget:
                        limited_output = limit_shell_output_for_context(
                            turn.output, model, token_budget, estimate_context_tokens=estimate_shell_context_tokens
                        )
                        context_turns[index] = replace(turn, output=limited_output)
                        continue
                    context_turns[index] = turn
                visible_turn_numbers.remove(index)
            elif kind == "file":
                visible_file_indexes.remove(index)
            elif kind == "summary":
                visible_summary = None
            else:
                visible_active_context = ""

    request_system_prompt, user_prompt, request_tokens = build_visible_prompts_with_token_estimate()
    if not limit_context:
        return request_system_prompt, user_prompt, None, None
    candidates = list(agent_context_removal_candidates(
        file_contexts, turns, file_expires_in_turns, pinned_paths, pinned_turn_numbers, visible_active_context
    ))

    def build_pruned_controller_prompts() -> tuple[
        str, str, int | None, AgentContextCompaction | None,
    ]:
        nonlocal context_turns, visible_turn_numbers, visible_file_indexes
        nonlocal visible_active_context, visible_summary, summary_request
        context_turns = controller_context_turns.copy()
        visible_turn_numbers = set(agent_history_turn_numbers(turns))
        visible_file_indexes = set(range(len(file_contexts)))
        visible_active_context = "" if active_context_checksum == context_summary.active_context_checksum else active_context
        visible_summary = context_summary
        summary_request = False
        request_system_prompt, user_prompt, request_tokens = trim_visible_context(
            iter([*candidates, ("summary", 0)]), context_token_limit
        )
        if request_tokens > token_limit:
            raise ValueError(
                f"Estimated agent input token count ({request_tokens}) cannot "
                f"be reduced below token limit ({token_limit}); reduce the task, "
                "system prompts, or persistent context, or increase the token limit"
            )
        if prune_context is not None:
            prune_context(
                AgentContextCompaction(
                    removed_file_paths=tuple(
                        path for index, (path, _) in enumerate(file_contexts)
                        if index not in visible_file_indexes
                    ),
                    removed_turn_numbers=tuple(
                        index for index in agent_history_turn_numbers(turns)
                        if index not in visible_turn_numbers
                    ),
                    active_context_checksum=(
                        active_context_checksum if active_context and not visible_active_context else ""
                    ),
                ),
                context_turns, visible_summary is None,
            )
        return request_system_prompt, user_prompt, None, None

    minimum_turns, maximum_turns = compact_turns
    turns_since_compaction = (current_turn or 0) - (last_compaction_turn or 0)
    compaction_deferred = (
        compaction_retry_turn is not None and (current_turn or 0) < compaction_retry_turn
    )
    summary_allowed = minimum_turns > 0 and not compaction_deferred
    compaction_allowed = summary_allowed and (
        last_compaction_turn is None or turns_since_compaction >= minimum_turns
    )
    compact_context = bool(candidates) and compaction_allowed and (
        require_compaction
        or maximum_turns > 0 and turns_since_compaction >= maximum_turns
        or request_tokens >= context_token_limit
    )
    refresh_summary = summary_allowed and (
        refresh_summary
        or request_tokens > context_token_limit and bool(context_summary.content)
        and context_summary.generated_turn != (current_turn or 0) - 1
    )
    if not compact_context and not refresh_summary:
        return build_pruned_controller_prompts()
    all_visible_turn_numbers = visible_turn_numbers.copy()
    all_visible_file_indexes = visible_file_indexes.copy()
    all_visible_active_context = visible_active_context
    visible_summary = None
    _, _, retained_request_tokens = build_visible_prompts_with_token_estimate()
    if compact_context:
        visible_turn_numbers = set()
        visible_file_indexes = set()
        visible_active_context = ""
        _, _, minimum_request_tokens = build_visible_prompts_with_token_estimate()
    else:
        minimum_request_tokens = retained_request_tokens
    visible_turn_numbers = all_visible_turn_numbers.copy()
    visible_file_indexes = all_visible_file_indexes.copy()
    visible_active_context = all_visible_active_context
    visible_summary = context_summary
    summary_token_budget = min(
        AGENT_CONTEXT_SUMMARY_MAX_TOKENS, context_token_limit - minimum_request_tokens
    )
    if summary_token_budget < 1024:
        return build_pruned_controller_prompts()
    summary_request = True
    request_system_prompt, user_prompt, request_tokens = trim_visible_context(
        reversed(candidates), token_limit
    )
    if request_tokens > token_limit:
        return build_pruned_controller_prompts()
    compaction = None
    if compact_context:
        summarized_candidates = [
            (kind, index) for kind, index in candidates
            if kind == "turn" and index in visible_turn_numbers
            or kind == "file" and index in visible_file_indexes
            or kind == "active" and bool(visible_active_context)
        ]
        if not summarized_candidates:
            return build_pruned_controller_prompts()
        context_turns = controller_context_turns
        visible_turn_numbers = all_visible_turn_numbers.copy()
        visible_file_indexes = all_visible_file_indexes.copy()
        visible_active_context = all_visible_active_context
        visible_summary = None
        summary_request = False
        summary_token_reserve = summary_token_budget + len(token_encoding_for_model(model).encode(
            format_agent_context_summary(
                AgentContextSummary(content="summary", expires_in_turns=context_summary.expires_in_turns), model=model
            )
        ))
        target_tokens = max(
            minimum_request_tokens,
            min(
                retained_request_tokens - int(token_limit * AGENT_CONTEXT_COMPACTION_TOKEN_FRACTION),
                context_token_limit - summary_token_reserve - AGENT_CONTEXT_SUMMARY_TOKEN_RESERVE,
            ),
        )
        removed_file_paths: list[str] = []
        removed_turn_numbers: list[int] = []
        removed_active_context_checksum = ""
        for kind, index in summarized_candidates:
            if retained_request_tokens <= target_tokens and (removed_file_paths or removed_turn_numbers or removed_active_context_checksum):
                break
            if kind == "turn":
                visible_turn_numbers.remove(index)
                removed_turn_numbers.append(index)
            elif kind == "file":
                visible_file_indexes.remove(index)
                removed_file_paths.append(file_contexts[index][0])
            else:
                visible_active_context = ""
                removed_active_context_checksum = active_context_checksum
            _, _, retained_request_tokens = build_visible_prompts_with_token_estimate()
        compaction = AgentContextCompaction(
            removed_file_paths=tuple(sorted(removed_file_paths)), removed_turn_numbers=tuple(sorted(removed_turn_numbers)),
            active_context_checksum=removed_active_context_checksum,
        )
    return request_system_prompt, user_prompt, summary_token_budget, compaction


def build_agent_followup_prompts(
    system_prompt: str,
    task: str,
    context: str,
    turns: list[AgentTurn],
    active_context: str,
    revision_instruction: str = "",
    turn_numbers: list[int] | None = None,
    visible_turn_numbers: set[int] | None = None,
    pinned_turn_numbers: set[int] | None = None,
    hook_contents: tuple[str, ...] = (),
    meta_task_list: list[dict[str, Any]] | None = None,
    current_token_estimate: int | None = None,
    token_limit: int | None = None,
    prior_token_estimates: list[tuple[int, int]] | None = None,
    current_unix_time: int | None = None,
    context_summary: AgentContextSummary | None = None,
    context_assist_summary: str = "",
    current_turn: int | None = None,
    summary_request: bool = False,
    model: str = "",
    tool_call_instructions: str = AGENT_TOOL_CALL_SYSTEM_PROMPT,
    task_priority_system_prompt: str = AGENT_TASK_PRIORITY_SYSTEM_PROMPT,
    summary_system_prompt: str = AGENT_SUMMARY_INSTRUCTIONS,
    shell_networking: bool = False,
    pinned_file_paths: set[str] | None = None,
    response_token_estimate: int = 0,
) -> tuple[str, str]:
    instruction_parts = [
        tool_call_instructions,
        "The `<meta_task_list>` uses `TASK_NUMBER. [TASK_STATUS] TASK` for each task, or `No tasks.` when empty.",
    ]
    additional_parts: list[str] = []
    if current_token_estimate is not None and token_limit is not None:
        instruction_parts.append(
            "Each line in `<prior_token_estimates>` has the format `TURN TOKENS`; entries are ordered newest to oldest. "
            "`response_token_estimate` reserves input space for the next turn's calls and results; "
            "`usable_input_token_limit` is the input budget after that reserve. "
            "Context may be pruned to this budget even when summary compaction is disabled."
        )
        additional_parts.append(format_agent_token_estimate_context(
            current_token_estimate, token_limit, prior_token_estimates, current_turn=current_turn,
            response_token_estimate=response_token_estimate,
        ))
    for content in hook_contents:
        additional_parts.append(format_context_entry("hook_script_output", content, model=model))
    summary_context = format_agent_context_summary(context_summary, model=model)
    assist_context = format_instruction_section("agent_context_assist_summary", context_assist_summary)
    task_list_context = format_context_entry(
        "meta_task_list", f"{format_agent_meta_task_list(meta_task_list)}\n", model=model, include_token_count=False
    )
    if active_context:
        additional_parts.append(format_context_entry("agent_context", f"{active_context}\n", model=model))
    history = format_agent_history(turns, turn_numbers, pinned_turn_numbers, visible_turn_numbers, model=model)
    if history:
        additional_parts.append(f"<agent_history>\n{history}\n</agent_history>")
    if revision_instruction:
        instruction_parts.append(
            "Replace the previous tool call with one that follows this user revision:\n" + revision_instruction
        )
    if summary_request:
        additional_parts.append(task_list_context)
    return build_agent_request_prompts(
        system_prompt=summary_system_prompt if summary_request else join_prompt_sections(system_prompt, task_priority_system_prompt),
        task="" if summary_request else task, context=context, response_format="text",
        additional_prompt=join_prompt_sections(*additional_parts),
        additional_instructions="" if summary_request else join_prompt_sections(*instruction_parts),
        current_unix_time=current_unix_time, shell_networking=shell_networking,
        pinned_file_paths=pinned_file_paths,
        instruction_prefix="" if summary_request else assist_context,
        instruction_suffix="" if summary_request else task_list_context, context_prefix=summary_context,
    )


def run_agent_hook_context_scripts(scripts: tuple[str, ...]) -> tuple[str, ...]:
    contents: list[str] = []
    for script in scripts:
        try:
            completed = subprocess.run(
                [script], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, env={**os.environ, **SHELL_PAGER_ENVIRONMENT}, check=False,
            )
        except Exception:
            continue
        if completed.returncode == 0:
            contents.append(completed.stdout)
    return tuple(contents)


def emit_agent_output(settings: AgentRunSettings, output_text: str) -> None:
    if settings.services.has_output_file():
        settings.services.write_output(output_text)
    elif not settings.suppress_response_output:
        print(output_text, flush=True)


def request_agent_model(
    settings: AgentRunSettings,
    system_prompt: str,
    user_prompt: str,
    task: str,
    json_schema: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    record_state: bool = True,
    summary_token_budget: int | None = None,
    reasoning_items: tuple[dict[str, Any], ...] = (),
    turn_metadata: dict[str, Any] | None = None,
    assist_type: str = "",
    image_urls: tuple[str, ...] = (),
    audio_urls: tuple[str, ...] = (),
) -> AgentModelResult:
    response_tool_schema = AGENT_ASSIST_TOOL_SCHEMAS.get(assist_type)
    if assist_type and response_tool_schema is None:
        raise ValueError(f"unknown agent assist type: {assist_type}")
    request_name = f"agent_{assist_type}_assist" if assist_type else "agent"
    if summary_token_budget is not None:
        if assist_type or json_schema is not None:
            raise ValueError("agent context summary requests cannot use assist tools or a JSON schema")
        response_tool_schema = AGENT_CONTEXT_SUMMARY_TOOL_SCHEMA
    if response_tool_schema is not None:
        tools = [response_tool_schema]
    append_log = partial(append_session_log, settings.log_path, enabled=settings.log_enabled)
    model_settings = settings.model_settings
    if response_tool_schema is not None:
        model_settings = replace(model_settings, extra_body={
            name: value for name, value in (model_settings.extra_body or {}).items()
            if name not in ("tools", "tool_choice", "parallel_tool_calls")
        })
    current_turn = settings.state_turn if record_state else max(0, settings.state_turn - 1)
    request = settings.services.record_model_turn(
        ModelRequestSettings(model_settings, settings.token_limit, settings.token_cost),
        settings.cumulative_stats, append_log, turn=current_turn, prefix=f"request_type={request_name}",
        response_tag=f"{request_name}_response", session_stats=settings.session_stats,
    )
    request.prepare(system_prompt, user_prompt, tools=tools)
    request.check_token_limit("agent input")
    turn_dir: Path | None = None
    if record_state:
        turn_dir = request.start_state(
            settings.state_session_dir, settings.state_turn, task, settings.file_paths, skip_missing_files=True
        )
        write_state_reasoning_items(turn_dir, reasoning_items)
        write_state_agent_runtime_state(turn_dir, settings, "request", turn_metadata)
    append_log(f"<{request_name}_request>\n")
    request.log_request()
    append_log(f"</{request_name}_request>\n")

    def request_response() -> tuple[Any, str, tuple[AgentToolCall, ...]]:
        response_obj, response = request.call(
            image_urls=tuple(dict.fromkeys((*settings.image_urls, *image_urls))),
            audio_urls=tuple(dict.fromkeys((*settings.audio_urls, *audio_urls))),
            image_detail="high", response_format="schema" if json_schema is not None else "text",
            json_schema=json_schema, retry=0, report_errors=False,
            parallel_tool_calls=False if response_tool_schema is not None else True if tools else None,
            reasoning_items=reasoning_items,
        )
        parsed_tool_calls: tuple[AgentToolCall, ...] = ()
        if response_tool_schema is not None:
            arguments = parse_agent_assist_response(
                response_obj, model_settings.model, response_tool_schema, model_settings.response_json_repair,
                available_prompts=agent_system_prompts(settings) if assist_type == "prompt" else None,
                token_budget=AGENT_CONTEXT_ASSIST_MAX_TOKENS if summary_token_budget is None else summary_token_budget,
            )
            response = json.dumps(arguments, ensure_ascii=False) if assist_type else arguments["summary"]
        elif tools:
            parsed_tool_calls = tuple(response_agent_tool_calls(
                response_obj, settings.agent_profiles, agent_expires_in_turns_schema(settings.agent_context_expires),
                response_json_repair=model_settings.response_json_repair, default_profile=settings.agent_profile_default,
            ))
            for tool_call in parsed_tool_calls:
                if tool_call.tool == AGENT_PATCH_TOOL:
                    try:
                        manifest = tool_call.arguments
                        if manifest is None:
                            raise ValueError("agent patch tool received no manifest")
                        build_patch_changes({}, manifest)
                    except ValueError as exc:
                        raise AgentControllerResponseError(f"agent patch arguments are invalid: {exc}") from exc
            try:
                response = format_agent_tool_calls(list(parsed_tool_calls))
            except (TypeError, ValueError, KeyError, UnicodeError, RecursionError, OverflowError) as exc:
                raise AgentControllerResponseError(f"agent tool calls could not be serialized: {exc}") from exc
            parse_agent_response_json(response, "agent tool calls")
        elif json_schema is not None:
            response = normalize_agent_json_response(response, json_schema, model_settings.response_json_repair)
        return response_obj, response, parsed_tool_calls

    try:
        try:
            with request.record():
                response_obj, response, parsed_tool_calls = settings.services.execute_request(
                    request_response, retry=model_settings.retry,
                    operation_name=f"Agent {assist_type} assist request" if assist_type else "Agent request",
                    report_errors=not assist_type and summary_token_budget is None,
                    error_logger=append_log,
                    retry_if=lambda exc: (
                        summary_token_budget is None and isinstance(exc, AgentControllerResponseError)
                        or settings.services.is_temporary_error(exc)
                    ),
                )
            if turn_dir is not None and not assist_type:
                settings.prior_token_estimates.append((current_turn, request.request_tokens))
                del settings.prior_token_estimates[:-AGENT_PRIOR_TOKEN_ESTIMATES_MAX_TURNS]
        finally:
            emit_stats(request.response_stats, append_log, f"{request_name}_response_stats", verbose=settings.services.verbose())
            if turn_dir is not None:
                write_state_agent_runtime_state(turn_dir, settings, turn_metadata=turn_metadata)
            elif settings.runtime_state_checkpoint is not None:
                settings.runtime_state_checkpoint()
        reasoning, response_reasoning_items = request.complete(response_obj, response)
        if turn_dir is not None:
            settings.state_turn += 1
            turn_unix_time = state_artifact_last_modified_time(turn_dir / "response")
        else:
            turn_unix_time = None
    except Exception as exc:
        request.record_error(exc)
        raise
    return AgentModelResult(
        response=response, reasoning=reasoning, turn_dir=turn_dir, turn_unix_time=turn_unix_time,
        tool_calls=parsed_tool_calls, reasoning_items=response_reasoning_items,
    )


@dataclass
class AgentAssist:
    settings: AgentRunSettings
    assist_type: str
    executor: ThreadPoolExecutor | None = None
    future: Future[AgentModelResult] | None = None
    request_settings: AgentRunSettings | None = None
    request_turn: int = 0
    request_summary: AgentContextSummary | None = None
    request_turn_ids: tuple[int, ...] = ()
    context_removal_handler: Callable[
        [list[int], list[int], str, int, tuple[int, ...]], tuple[list[int], list[int]],
    ] | None = field(default=None, repr=False)

    def restore_pending(self) -> None:
        pending = self.settings.pending_assists.get(self.assist_type)
        if pending is None:
            return
        self.request_turn = pending["turn"]
        session_dir = STATE_DIR / pending["session_name"]
        assist_dir = session_dir / f"{self.assist_type}_assist"
        turn_dir = assist_dir / str(self.request_turn)
        self.request_settings = replace(
            self.settings, state_session_dir=assist_dir, state_turn=self.request_turn, context="",
            file_context_ids=self.settings.file_context_ids.copy(),
            log_path=turn_dir / "log" if self.settings.log_enabled else None,
            cumulative_stats=CumulativeStats(),
            session_stats=self.settings.session_stats or self.settings.cumulative_stats, runtime_state_checkpoint=None,
        )
        self.settings.cumulative_stats.track_pending(self.request_settings.cumulative_stats)
        self.request_summary = AgentContextSummary()
        self.request_turn_ids = ()
        future: Future[AgentModelResult] = Future()
        self.future = future
        try:
            if any(path.is_symlink() for path in (session_dir, assist_dir, turn_dir)):
                raise ValueError("saved assist directories cannot be symbolic links")
            runtime_state = load_state_agent_runtime_state(turn_dir)
            if runtime_state is not None:
                self.request_settings.cumulative_stats.restore(runtime_state["cumulative_stats"])
                self.request_settings.file_context_ids = runtime_state["file_context_ids"].copy()
                metadata = runtime_state["turn_metadata"] or {}
                self.request_turn_ids = tuple(normalize_agent_context_assist_ids(metadata.get("reviewed_turn_ids", []), "reviewed_turn_ids"))
                reviewed_context = metadata.get("reviewed_file_context", "")
                if isinstance(reviewed_context, str):
                    if "reviewed_turn_ids" not in metadata:
                        reviewed_context = agent_context_assist_reviewed_file_context(
                            read_optional_state_artifact(turn_dir / "request") or "", reviewed_context
                        )
                    self.request_settings.context = reviewed_context
                history = reused_agent_runtime_history(ReusedAgentHistory((), "", ""), runtime_state)
                self.request_summary = history.context_summary or AgentContextSummary()
            else:
                self.request_summary = load_state_agent_context_summary(turn_dir) or AgentContextSummary()
            response = read_optional_state_artifact(turn_dir / "response")
            if response is None:
                raise ValueError("interrupted assist request has no saved response")
            future.set_result(AgentModelResult(
                response=response, reasoning=read_optional_state_artifact(turn_dir / "response_reasoning") or "",
                turn_dir=turn_dir,
            ))
        except Exception as exc:
            future.set_exception(exc)

    def is_due(self) -> bool:
        interval = getattr(self.settings, f"agent_{self.assist_type}_assist")
        current_turn = self.settings.state_turn
        last_turn = self.settings.assist_last_turns.get(self.assist_type, 0)
        retry_turn = self.settings.assist_retry_turns.get(self.assist_type)
        return (
            interval is not None and interval > 0 and current_turn > 0
            and (current_turn >= retry_turn if retry_turn is not None else (current_turn - last_turn) % interval == 0)
            and current_turn > last_turn
        )

    def start_if_due(
        self, system_prompt: str, user_prompt: str, tools: list[dict[str, Any]] | None, task: str,
        *, context_state: AgentResultState | None = None,
    ) -> None:
        self.collect()
        if not self.is_due():
            return
        interval = getattr(self.settings, f"agent_{self.assist_type}_assist")
        current_turn = self.settings.state_turn
        last_compaction_turn = self.settings.last_compaction_turn
        recently_compacted = last_compaction_turn is not None and 0 <= current_turn - last_compaction_turn <= interval
        if self.assist_type == "context" and (
            recently_compacted or self.settings.context_assist_skip_next_interval and self.assist_type not in self.settings.assist_retry_turns
        ):
            self.settings.context_assist_skip_next_interval = False
            self.settings.assist_retry_turns.pop(self.assist_type, None)
            self.settings.assist_last_turns[self.assist_type] = current_turn
            if self.settings.runtime_state_checkpoint is not None:
                self.settings.runtime_state_checkpoint()
            return
        summary = self.settings.context_summary
        request_summary = replace(summary) if summary is not None else AgentContextSummary()
        request_text = format_request_text(system_prompt, user_prompt, tools=tools)
        prompts = agent_system_prompts(self.settings)
        prompt_inventory = format_agent_system_prompt_inventory(self.settings) if self.assist_type == "prompt" else ""
        assist_system_prompt = join_prompt_sections(
            prompts[f"{self.assist_type}_assist_system_prompt"],
            f"The configured {self.assist_type} assist interval is {interval} agent turns. This review is for turn {current_turn}.",
        )
        assist_tools = [AGENT_ASSIST_TOOL_SCHEMAS[self.assist_type]]
        request_profile = getattr(self.settings, f"agent_{self.assist_type}_assist_settings") or ModelRequestSettings(
            self.settings.model_settings, self.settings.token_limit, self.settings.token_cost
        )

        def fits_assist_context(request: str) -> bool:
            return estimate_request_tokens(
                model=request_profile.model_settings.model, system_prompt=assist_system_prompt,
                user_prompt=join_prompt_sections(request, prompt_inventory), tools=assist_tools,
            ) <= request_profile.token_limit

        request_text = truncate_text_to_tokens(
            request_text, request_profile.model_settings.model, request_profile.token_limit,
            fits_context=fits_assist_context, marker="\n[... agent request truncated to fit the assist token limit ...]\n",
        )
        if not request_text:
            self.settings.assist_retry_turns[self.assist_type] = current_turn + 1
            if self.settings.runtime_state_checkpoint is not None:
                self.settings.runtime_state_checkpoint()
            print(
                f"WARNING: Agent {self.assist_type} assist request cannot fit within its token limit ({request_profile.token_limit}).",
                file=sys.stderr,
            )
            return
        reviewed_context = ""
        reviewed_turn_ids: tuple[int, ...] = ()
        if self.assist_type == "context":
            reviewed_context = agent_context_assist_reviewed_file_context(request_text, self.settings.context)
            if context_state is not None:
                reviewed_turn_ids = agent_context_assist_reviewed_turn_ids(
                    request_text, context_state.turns, context_state.pinned_turn_numbers, self.settings.model_settings.model
                )
        request_text = join_prompt_sections(request_text, prompt_inventory)
        state_session_dir = self.settings.state_session_dir / f"{self.assist_type}_assist"
        request_settings = replace(
            self.settings, model_settings=request_profile.model_settings, token_limit=request_profile.token_limit,
            token_cost=request_profile.token_cost, state_session_dir=state_session_dir, state_turn=current_turn,
            file_paths=[], context=reviewed_context,
            image_urls=self.settings.image_urls + (
                agent_history_image_urls(context_state.turns) if context_state is not None else ()
            ),
            audio_urls=self.settings.audio_urls + (
                agent_history_audio_urls(context_state.turns) if context_state is not None else ()
            ),
            log_path=state_session_dir / str(current_turn) / "log" if self.settings.log_enabled else None,
            context_summary=replace(request_summary), file_context_ids=self.settings.file_context_ids.copy(),
            system_prompt_overrides=self.settings.system_prompt_overrides.copy(),
            previous_system_prompts=self.settings.previous_system_prompts.copy(),
            original_system_prompts=self.settings.original_system_prompts.copy(),
            session_stats=self.settings.session_stats or self.settings.cumulative_stats,
            context_assist_summary="", context_assist_require_compaction=False, context_assist_skip_next_interval=False,
            prior_token_estimates=[], pending_revision_instruction="", advance_expirations=True,
            assist_last_turns={}, assist_retry_turns={}, pending_assists={}, runtime_state_checkpoint=None,
            cumulative_stats=CumulativeStats(token_cost=request_profile.token_cost),
        )
        self.settings.cumulative_stats.track_pending(request_settings.cumulative_stats)
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1)
        self.request_settings = request_settings
        self.request_turn = current_turn
        self.request_summary = request_summary
        self.request_turn_ids = reviewed_turn_ids
        self.settings.assist_last_turns[self.assist_type] = current_turn
        self.settings.pending_assists[self.assist_type] = {"session_name": self.settings.state_session_dir.name, "turn": current_turn}
        if self.settings.runtime_state_checkpoint is not None:
            self.settings.runtime_state_checkpoint()
        self.future = self.executor.submit(
            request_agent_model, request_settings, assist_system_prompt, request_text, task, assist_type=self.assist_type,
            turn_metadata={"reviewed_file_context": request_settings.context, "reviewed_turn_ids": list(reviewed_turn_ids)} if self.assist_type == "context" else None,
        )

    def collect(self) -> None:
        if self.future is None:
            self.restore_pending()
        if self.future is None or self.request_settings is None:
            return
        future = self.future
        request_settings = self.request_settings
        request_summary = self.request_summary or AgentContextSummary()
        try:
            result = future.result()
            assist = json.loads(result.response)
            if self.assist_type == "context":
                self.apply_context_result(assist, request_summary, request_settings.context, self.request_turn_ids)
            else:
                prompts = agent_system_prompts(self.settings)
                updates = normalize_agent_prompt_assist_updates(assist["prompts"], prompts)
                changed_prompts = {entry["name"]: entry["content"] for entry in updates if prompts[entry["name"]] != entry["content"]}
                self.settings.previous_system_prompts.update({name: prompts[name] for name in changed_prompts})
                self.settings.system_prompt_overrides.update(changed_prompts)
                updated_prompt_text = ", ".join(changed_prompts) or "none"
                emit_agent_output(self.settings, format_agent_turn_report(
                    f"Prompt assist:\nUpdated prompts: {updated_prompt_text}\nSummary:\n{assist['summary']}", self.request_turn
                ))
        except Exception as exc:
            self.settings.assist_retry_turns[self.assist_type] = self.request_turn + 1
            print(f"WARNING: Agent {self.assist_type} assist failed: {format_exception_message(exc)}", file=sys.stderr)
        else:
            self.settings.assist_retry_turns.pop(self.assist_type, None)
        finally:
            self.settings.pending_assists.pop(self.assist_type, None)
            self.settings.cumulative_stats.merge_pending(request_settings.cumulative_stats)
            self.future = None
            self.request_settings = None
            self.request_summary = None
            self.request_turn_ids = ()
            if self.settings.runtime_state_checkpoint is not None:
                self.settings.runtime_state_checkpoint()
        if request_settings.log_path is not None:
            try:
                log_text = read_optional_state_artifact(request_settings.log_path)
                if log_text is not None:
                    append_session_log(self.settings.log_path, log_text, self.settings.log_enabled)
            except Exception as exc:
                print(f"WARNING: Failed to append agent {self.assist_type} assist log: {exc}", file=sys.stderr)

    def apply_context_result(
        self, assist: dict[str, Any], request_summary: AgentContextSummary,
        reviewed_context: str = "", reviewed_turn_ids: tuple[int, ...] = (),
    ) -> None:
        remove_turn_ids = normalize_agent_context_assist_ids(assist.get("remove_turn_ids", []), "remove_turn_ids")
        remove_file_ids = normalize_agent_context_assist_ids(assist.get("remove_file_ids", []), "remove_file_ids")
        clear_stale_summary = assist["clear_stale_summary"]
        summary = self.settings.context_summary
        summary_updated = bool(summary is not None and summary.generated_turn is not None and summary.generated_turn >= self.request_turn)
        summary_compacted = bool(
            summary_updated and summary is not None
            and (summary.removed_file_paths, summary.removed_turn_numbers, summary.active_context_checksum)
            != (request_summary.removed_file_paths, request_summary.removed_turn_numbers, request_summary.active_context_checksum)
        )
        self.settings.context_assist_summary = assist["summary"]
        self.settings.context_assist_require_compaction = not clear_stale_summary and (
            self.settings.context_assist_require_compaction or assist["require_compaction"] and not summary_compacted
        )
        self.settings.context_assist_skip_next_interval = self.settings.context_assist_skip_next_interval or assist["skip_next_context_assist_interval"]
        summary_cleared = bool(clear_stale_summary and not summary_updated and summary is not None and summary.content and summary.content == request_summary.content)
        if summary_cleared:
            summary.content = ""
            summary.expires_in_turns = self.settings.agent_context_expires[0]
            summary.generated_turn = None
        removed_turn_ids: list[int] = []
        removed_file_ids: list[int] = []
        if self.context_removal_handler is not None and (remove_turn_ids or remove_file_ids):
            removed_turn_ids, removed_file_ids = self.context_removal_handler(
                remove_turn_ids, remove_file_ids, reviewed_context, self.request_turn, reviewed_turn_ids
            )
        emit_agent_output(self.settings, format_agent_context_assist_report(
            assist["summary"], self.settings.context_assist_require_compaction, self.request_turn,
            clear_stale_summary=summary_cleared, skip_next_context_assist_interval=self.settings.context_assist_skip_next_interval,
            removed_turn_ids=removed_turn_ids, removed_file_ids=removed_file_ids,
        ))

    def close(self) -> None:
        try:
            self.collect()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)


def run_agent_profile_tool(
    settings: AgentRunSettings, profile_name: str, task: str, context: str,
    reasoning_items: tuple[dict[str, Any], ...] = (),
    image_urls: tuple[str, ...] = (),
    pinned_file_paths: set[str] | None = None,
    audio_urls: tuple[str, ...] = (),
) -> AgentToolExecution:
    profiles = settings.agent_profiles
    if settings.agent_profile_default is not None:
        profiles += (settings.agent_profile_default,)
    try:
        profile = next(profile for profile in profiles if profile.name == profile_name)
    except StopIteration:
        return AgentToolExecution(f"ERROR: Agent profile does not exist: {profile_name}")
    try:
        profile_type = normalize_agent_profile_type(profile.profile_type)
        response_schema, schema_instructions = split_schema_instructions(agent_profile_response_schema(profile), "json_schema")
        prompts = agent_system_prompts(settings)
        worker_prompt_parts = [prompts["worker_system_prompt"]]
        if settings.add_line_numbers:
            worker_prompt_parts.append(prompts["linenum_system_prompt"])
        if profile_type == "patch":
            worker_prompt_parts.append(prompts["patch_system_prompt"])
        elif profile_type == "shell":
            worker_prompt_parts.append(prompts["shell_system_prompt"])
        worker_context = format_context_entry("agent_context", f"{context}\n", model=settings.model_settings.model) if context else ""
        worker_system_prompt, worker_user_prompt = build_agent_request_prompts(
            system_prompt=join_prompt_sections(*worker_prompt_parts), task=task, context=settings.context,
            response_format="schema", json_schema=response_schema, additional_prompt=worker_context,
            additional_instructions=join_prompt_sections(prompts[f"agent_profile_{profile.name}"].strip(), *schema_instructions),
            context_prefix=format_agent_context_summary(settings.context_summary, model=settings.model_settings.model),
            shell_networking=settings.shell_networking,
            pinned_file_paths=(
                set(settings.pinned_file_paths) if pinned_file_paths is None else pinned_file_paths
            ),
        )
        result = request_agent_model(
            settings, worker_system_prompt, worker_user_prompt, task, json_schema=response_schema,
            record_state=False, reasoning_items=reasoning_items, image_urls=image_urls,
            audio_urls=audio_urls,
        )
    except Exception as exc:
        return AgentToolExecution(f"ERROR: Agent profile tool failed: {exc}")
    return AgentToolExecution(result.response, reasoning_items=result.reasoning_items)


def run_agent_load_file_from_storage_tool(
    settings: AgentRunSettings,
    path_texts: list[str],
    current_token_estimate: int = 0,
    estimate_context_tokens: Callable[[tuple[tuple[str, str], ...], str], int] | None = None,
    *,
    response_token_estimate: int | None = None,
) -> AgentToolExecution:
    if not isinstance(path_texts, list) or not path_texts or any(not isinstance(path, str) for path in path_texts):
        return AgentToolExecution(f"ERROR: {AGENT_LOAD_FILE_FROM_STORAGE_TOOL} tool received invalid paths.")

    def estimate_file_context_tokens(contexts: tuple[tuple[str, str], ...]) -> int:
        return estimate_context_tokens(contexts, "\n".join(section for _, section in contexts)) if estimate_context_tokens is not None else 0

    if response_token_estimate is None:
        response_token_estimate = estimate_agent_response_tokens(
            settings.model_settings.model, [], settings.token_limit
        )
    try:
        sections = settings.services.build_context_sections(
            file_paths=list(dict.fromkeys(resolve_context_file_paths(path_texts))),
            max_file_size_kb=settings.max_file_size_kb, add_line_numbers=True,
            missing_file_expires_in_turns=settings.agent_context_expires[1], model=settings.model_settings.model,
            token_limit=max(0, settings.token_limit - response_token_estimate),
            current_token_estimate=current_token_estimate, existing_context_sections=parse_file_contexts(settings.context) or (),
            file_context_ids=settings.file_context_ids,
            estimate_context_tokens=estimate_file_context_tokens if estimate_context_tokens is not None else None,
        )
    except Exception as exc:
        return AgentToolExecution(f"ERROR: {AGENT_LOAD_FILE_FROM_STORAGE_TOOL} tool failed: {exc}")
    return AgentToolExecution("\n".join(section for _, section in sections), readfile_contexts=tuple(sections))


def run_agent_load_media_from_storage_tool(
    path_texts: list[str],
    turn_dir: Path,
    tool_call_index: int,
    media_type: str,
) -> AgentToolExecution:
    tool_name = f"load_{media_type}_from_storage"
    if not isinstance(path_texts, list) or not path_texts or any(not isinstance(path, str) for path in path_texts):
        return AgentToolExecution(f"ERROR: {tool_name} tool received invalid paths.")
    try:
        paths = list(dict.fromkeys(resolve_context_file_paths(path_texts)))
        load_urls = load_image_urls if media_type == "image" else load_audio_urls
        media_urls = load_urls(paths)
        write_state_artifact(
            turn_dir, f"response_agent_{media_type}_urls_{tool_call_index}",
            json.dumps(media_urls, ensure_ascii=False),
        )
    except Exception as exc:
        return AgentToolExecution(f"ERROR: {tool_name} tool failed: {exc}")
    label = "images" if media_type == "image" else "audio"
    return AgentToolExecution(
        f"Loaded {label} for subsequent model requests:\n" + "\n".join(str(path) for path in paths),
        image_urls=media_urls if media_type == "image" else (),
        audio_urls=media_urls if media_type == "audio" else (),
    )


def run_agent_load_image_from_storage_tool(
    settings: AgentRunSettings,
    path_texts: list[str],
    turn_dir: Path,
    tool_call_index: int = 0,
) -> AgentToolExecution:
    return run_agent_load_media_from_storage_tool(
        path_texts, turn_dir, tool_call_index, "image"
    )


def run_agent_load_audio_from_storage_tool(
    settings: AgentRunSettings,
    path_texts: list[str],
    turn_dir: Path,
    tool_call_index: int = 0,
) -> AgentToolExecution:
    return run_agent_load_media_from_storage_tool(
        path_texts, turn_dir, tool_call_index, "audio"
    )


def run_agent_meta_task_list_tool(
    settings: AgentRunSettings, task_list: list[dict[str, Any]], operations: list[dict[str, Any]],
) -> AgentToolExecution:
    try:
        task_list = apply_agent_meta_task_operations(task_list, operations, current_turn=max(0, settings.state_turn - 1))
        write_state_meta_task_list(settings.state_session_dir, task_list)
    except Exception as exc:
        return AgentToolExecution(f"ERROR: Failed to update task list: {exc}")
    return AgentToolExecution(format_agent_meta_task_list(task_list), meta_task_list=tuple(task_list))


def run_agent_shell_tool(
    settings: AgentRunSettings, commands: list[ShellStep], turn_dir: Path, previous_task: str, tool_call_index: int = 0,
) -> AgentToolExecution:
    review_action, revision_task = settings.services.review_shell(commands, accept_automatically=settings.agent_auto)
    if review_action == "edit":
        if revision_task is None:
            try:
                revision_task = settings.services.edit_revision_task(format_shell_commands(commands, include_reasons=False), previous_task)
            except Exception as exc:
                return AgentToolExecution(f"ERROR: Failed to edit shell tool task: {exc}")
        if revision_task:
            return AgentToolExecution("Shell command revision was requested.", revision_task)
        return AgentToolExecution("Shell command revision was abandoned.")
    if review_action == "save":
        return AgentToolExecution(
            "Shell commands were saved without execution.\n"
            f"<shell_commands>\n{format_shell_commands(commands, include_reasons=False)}\n</shell_commands>"
        )
    if review_action != "accept":
        return AgentToolExecution("Shell commands were rejected and were not run.")
    shell_output = settings.services.execute_shell(
        commands, settings.shell_timeout, contain=settings.contain, shell_networking=settings.shell_networking,
        print_exit_status=True, shell_trace=settings.shell_trace, turn_dir=turn_dir, tool_call_index=tool_call_index,
    )
    try:
        write_state_artifact(turn_dir, f"response_shell_output_{tool_call_index}", shell_output)
    except Exception as exc:
        return AgentToolExecution(f"ERROR: Failed to save shell tool output: {exc}")
    return AgentToolExecution(shell_output)


def load_agent_created_file_contexts(
    settings: AgentRunSettings, execution: AgentToolExecution, created_paths: tuple[str, ...],
    estimate_context_tokens: Callable[[tuple[tuple[str, str], ...], str], int] | None = None,
    *,
    response_token_estimate: int | None = None,
) -> AgentToolExecution:
    if not created_paths:
        return execution

    def estimate_created_context_tokens(contexts: tuple[tuple[str, str], ...], context_output: str) -> int:
        if estimate_context_tokens is None:
            return 0
        return estimate_context_tokens(contexts, join_prompt_sections(execution.output, agent_readfile_error_output(context_output, contexts)))

    loaded = run_agent_load_file_from_storage_tool(
        settings, list(created_paths),
        estimate_context_tokens=estimate_created_context_tokens if estimate_context_tokens is not None else None,
        response_token_estimate=response_token_estimate,
    )
    return replace(
        execution, output=join_prompt_sections(execution.output, agent_readfile_error_output(loaded.output, loaded.readfile_contexts)),
        readfile_contexts=loaded.readfile_contexts,
    )


def prepare_agent_context(settings: AgentRunSettings) -> AgentResultState:
    turns = list(settings.initial_turns)
    file_contexts = list(agent_context_file_sections(settings))
    pinned_file_contexts = [
        context for context in file_contexts if context[0] in settings.pinned_file_paths
    ]
    file_expires_in_turns = agent_file_context_expirations(file_contexts, settings.agent_context_expires[0])
    if settings.initial_turn_metadata is None:
        pinned_paths, pinned_turn_numbers = reused_agent_context_pins(
            file_contexts, turns, file_expires_in_turns, initial_pinned_paths=set(settings.pinned_file_paths),
            turn_number_base=settings.initial_turn_number_base, file_context_ids=settings.file_context_ids,
        )
    else:
        metadata = settings.initial_turn_metadata
        if not settings.refresh_initial_file_contexts:
            if metadata.get("file_contexts") is not None:
                file_contexts = list(normalize_state_agent_file_contexts(metadata["file_contexts"]))
            saved_expirations = metadata["file_expires_in_turns"]
            file_contexts[:] = [context for context in file_contexts if context[0] in saved_expirations]
            file_expires_in_turns = {path: saved_expirations[path] for path, _ in file_contexts}
        pinned_paths = set(metadata["pinned_file_paths"]).intersection(file_expires_in_turns)
        pinned_paths.update(settings.pinned_file_paths)
        pinned_turn_numbers = set(metadata["pinned_turn_numbers"])
    summary = replace(settings.context_summary) if settings.context_summary is not None else AgentContextSummary(expires_in_turns=settings.agent_context_expires[0])
    settings.context_summary = summary
    apply_agent_context_summary(summary, file_contexts, turns, file_expires_in_turns, pinned_paths, pinned_turn_numbers)
    if pinned_file_contexts:
        paths = {path for path, _ in pinned_file_contexts}
        contexts = dict(file_contexts)
        contexts.update(pinned_file_contexts)
        file_contexts[:] = list(contexts.items())
        file_expires_in_turns.update(
            agent_file_context_expirations(pinned_file_contexts, settings.agent_context_expires[0])
        )
        pinned_paths.update(paths)
        remove_agent_history_file_contexts(turns, paths)
        summary.removed_file_paths = tuple(
            path for path in summary.removed_file_paths if path not in paths
        )
    return AgentResultState(
        turns=turns, active_task=settings.task, active_context=settings.initial_active_context,
        meta_task_list=limit_agent_meta_task_list(normalize_agent_meta_task_list(list(settings.initial_meta_task_list))),
        context_summary=summary, file_contexts=file_contexts, file_expires_in_turns=file_expires_in_turns,
        pinned_paths=pinned_paths, pinned_turn_numbers=pinned_turn_numbers,
    )


def prepare_agent_context_summary_request(settings: AgentRunSettings) -> bool:
    summary = settings.context_summary
    return (
        settings.agent_compact_turns[0] > 0
        and (
            settings.compaction_retry_turn is None
            or settings.state_turn >= settings.compaction_retry_turn
        )
        and summary is not None and bool(summary.content)
        and summary.expires_in_turns <= 0 and summary.generated_turn != settings.state_turn - 1
    )


def build_agent_controller_request(
    settings: AgentRunSettings, state: AgentResultState,
    *, hook_contents: tuple[str, ...] = (), advance_expirations: bool = False,
    refresh_summary: bool = False, limit_context: bool = True, file_context_ids: dict[str, int] | None = None,
) -> AgentControllerRequest:
    controller_tools = agent_tool_schemas(
        settings.agent_profiles, agent_expires_in_turns_schema(settings.agent_context_expires),
        default_profile=settings.agent_profile_default, prompt_overrides=settings.system_prompt_overrides,
    )
    controller_tools = (settings.model_settings.extra_body or {}).get("tools", controller_tools)
    if (
        not isinstance(controller_tools, list) or not controller_tools
        or any(not isinstance(tool, dict) for tool in controller_tools)
    ):
        raise ValueError("agent tools must be a non-empty array of objects")
    file_contexts = state.file_contexts if state.file_contexts is not None else []

    def prune_context(
        pruning: AgentContextCompaction, context_turns: list[AgentTurn], clear_summary: bool,
    ) -> None:
        state.turns[:] = context_turns
        apply_agent_context_summary(
            AgentContextSummary(
                removed_file_paths=pruning.removed_file_paths,
                removed_turn_numbers=pruning.removed_turn_numbers,
            ),
            file_contexts, state.turns, state.file_expires_in_turns, state.pinned_paths, state.pinned_turn_numbers,
        )
        if pruning.active_context_checksum:
            state.active_context = ""
        if clear_summary and state.context_summary is not None:
            state.context_summary.content = ""
            state.context_summary.generated_turn = None

    prompts = agent_system_prompts(settings)
    system_prompt, user_prompt, budget, compaction = build_agent_context_window_prompts(
        model=settings.model_settings.model, token_limit=settings.token_limit, system_prompt=prompts["agent_system_prompt"],
        task=state.active_task, file_contexts=file_contexts,
        turns=state.turns, active_context=state.active_context, pinned_paths=state.pinned_paths,
        pinned_turn_numbers=state.pinned_turn_numbers, file_expires_in_turns=state.file_expires_in_turns,
        file_context_ids=settings.file_context_ids if file_context_ids is None else file_context_ids,
        revision_instruction=settings.pending_revision_instruction, controller_tools=controller_tools,
        hook_contents=hook_contents, meta_task_list=state.meta_task_list, prior_token_estimates=settings.prior_token_estimates,
        context_summary=state.context_summary, context_assist_summary=settings.context_assist_summary,
        require_compaction=settings.context_assist_require_compaction, advance_expirations=advance_expirations,
        refresh_summary=refresh_summary, limit_context=limit_context, current_turn=settings.state_turn,
        compact_turns=settings.agent_compact_turns, last_compaction_turn=settings.last_compaction_turn,
        compaction_retry_turn=settings.compaction_retry_turn,
        shell_networking=settings.shell_networking,
        tool_call_instructions=agent_controller_tool_call_instructions(settings),
        task_priority_system_prompt=prompts["task_priority_system_prompt"], summary_system_prompt=prompts["context_summary_system_prompt"],
        prune_context=prune_context,
    )
    tools = [AGENT_CONTEXT_SUMMARY_TOOL_SCHEMA] if budget is not None else controller_tools
    return AgentControllerRequest(
        system_prompt, user_prompt, tools,
        estimate_request_tokens(settings.model_settings.model, system_prompt, user_prompt, tools=tools), budget, compaction
    )


def estimate_agent_request_tokens(settings: AgentRunSettings) -> int:
    settings = replace(settings, file_context_ids=settings.file_context_ids.copy())
    state = prepare_agent_context(settings)
    refresh_agent_file_contexts(settings, state.file_contexts, state.turns, state.file_expires_in_turns)
    if settings.task_file_prompt is not None:
        state.active_task = settings.task_file_prompt.read()
    refresh_summary = prepare_agent_context_summary_request(settings)
    return build_agent_controller_request(
        settings, state, advance_expirations=settings.advance_expirations and not refresh_summary, refresh_summary=refresh_summary
    ).request_tokens


def copy_resumed_agent_turn(settings: AgentRunSettings, result: AgentModelResult) -> AgentModelResult:
    source_dir = result.turn_dir
    if source_dir is None:
        raise ValueError("resumed agent response has no state turn")
    if source_dir.parent.resolve() == settings.state_session_dir.resolve():
        return result
    turn_dir = start_state_turn(
        settings.state_session_dir, int(source_dir.name), read_state_artifact(source_dir / "request_system_prompt"),
        read_state_artifact(source_dir / "request_task"), settings.file_paths, skip_missing_files=True,
    )
    for path in source_dir.iterdir():
        if path.is_file() and not path.is_symlink() and not path.name.startswith("."):
            shutil.copy2(path, turn_dir / path.name)
    return replace(result, turn_dir=turn_dir)


def run_agent_mode(settings: AgentRunSettings) -> int:
    if not settings.original_system_prompts:
        settings.original_system_prompts = agent_system_prompts(settings)
    context_assist = AgentAssist(settings, assist_type="context")
    prompt_assist = AgentAssist(settings, assist_type="prompt")
    try:
        with closing(prompt_assist), closing(context_assist):
            return run_agent_controller(settings, context_assist, prompt_assist)
    finally:
        try:
            if settings.runtime_state_checkpoint is not None:
                settings.runtime_state_checkpoint()
        finally:
            settings.runtime_state_checkpoint = None


def run_agent_controller(settings: AgentRunSettings, context_assist: AgentAssist, prompt_assist: AgentAssist) -> int:
    state = prepare_agent_context(settings)
    turns = state.turns
    file_contexts = state.file_contexts
    file_expires_in_turns = state.file_expires_in_turns
    pinned_paths = state.pinned_paths
    pinned_turn_numbers = state.pinned_turn_numbers
    context_summary = state.context_summary
    write_state_meta_task_list(settings.state_session_dir, state.meta_task_list)
    reasoning_items = settings.initial_reasoning_items
    model_result = settings.initial_model_result
    pending_tool_outputs = list(settings.initial_tool_outputs)
    if model_result is not None:
        model_result = copy_resumed_agent_turn(settings, model_result)
        settings.state_turn = max(settings.state_turn, int(model_result.turn_dir.name) + 1)
    checkpoint_turn_dir = model_result.turn_dir if model_result is not None else None
    hook_contents: tuple[str, ...] = ()

    def current_file_context() -> str:
        return build_agent_files_context(
            file_contexts, file_expires_in_turns, set(range(len(file_contexts))), turns, list(range(len(turns))),
            set(agent_history_turn_numbers(turns)), model=settings.model_settings.model, file_context_ids=settings.file_context_ids,
        )

    def remove_stale_context(
        remove_turn_ids: list[int], remove_file_ids: list[int], reviewed_context: str,
        reviewed_turn: int, reviewed_turn_ids: tuple[int, ...],
    ) -> tuple[list[int], list[int]]:
        if remove_file_ids:
            refresh_agent_file_contexts(settings, file_contexts, turns, file_expires_in_turns)
        removed_ids = apply_agent_context_assist_removals(
            remove_turn_ids, remove_file_ids, reviewed_context, reviewed_turn, file_context_ids=settings.file_context_ids,
            file_contexts=file_contexts, turns=turns, file_expires_in_turns=file_expires_in_turns,
            pinned_paths=pinned_paths, pinned_turn_numbers=pinned_turn_numbers, reviewed_turn_ids=reviewed_turn_ids,
        )
        settings.context = current_file_context()
        return removed_ids

    context_assist.context_removal_handler = remove_stale_context

    def save_turn_metadata(turn_dir: Path, artifact_prefix: str = "response") -> None:
        write_state_agent_runtime_state(turn_dir, settings, artifact_prefix, build_agent_turn_metadata(state))

    def checkpoint_runtime_state() -> None:
        if checkpoint_turn_dir is not None:
            save_turn_metadata(checkpoint_turn_dir)

    settings.runtime_state_checkpoint = checkpoint_runtime_state

    def request_next(revision_instruction: str = "") -> AgentModelResult:
        nonlocal reasoning_items, checkpoint_turn_dir, hook_contents
        if revision_instruction:
            settings.pending_revision_instruction = revision_instruction
        advance_expirations = settings.advance_expirations

        def build_request(refresh_summary: bool) -> AgentControllerRequest:
            nonlocal advance_expirations
            try:
                return build_agent_controller_request(
                    settings, state, hook_contents=hook_contents,
                    advance_expirations=advance_expirations and not refresh_summary, refresh_summary=refresh_summary,
                )
            finally:
                if advance_expirations and not refresh_summary:
                    advance_expirations = False
                    settings.advance_expirations = False

        while True:
            checkpoint_turn_dir = start_state_turn(
                settings.state_session_dir, settings.state_turn, agent_system_prompts(settings)["agent_system_prompt"],
                state.active_task, settings.file_paths, skip_missing_files=True,
            )
            write_state_reasoning_items(checkpoint_turn_dir, reasoning_items)
            save_turn_metadata(checkpoint_turn_dir, "request")
            context_assist.collect()
            prompt_assist.collect()
            refresh_summary = prepare_agent_context_summary_request(settings)
            if settings.agent_backup is not None:
                settings.agent_backup.run_if_due()
            hook_contents = run_agent_hook_context_scripts(settings.agent_hook_context_scripts)
            if settings.task_file_prompt is not None:
                state.active_task = settings.task_file_prompt.read()
            refresh_agent_file_contexts(settings, file_contexts, turns, file_expires_in_turns)
            request = build_request(refresh_summary)
            if state.active_context and agent_context_checksum(state.active_context) == context_summary.active_context_checksum:
                state.active_context = ""
            settings.context = current_file_context()
            context_assist_due = request.compaction is None and context_assist.is_due()
            if context_assist_due or prompt_assist.is_due():
                assist_request = build_agent_controller_request(settings, state, hook_contents=hook_contents, limit_context=False)
                if request.compaction is None:
                    context_assist.start_if_due(
                        assist_request.system_prompt, assist_request.user_prompt, assist_request.tools, state.active_task, context_state=state
                    )
                prompt_assist.start_if_due(
                    assist_request.system_prompt, assist_request.user_prompt, assist_request.tools,
                    state.active_task, context_state=state,
                )
                context_assist.collect()
                prompt_assist.collect()
                refresh_summary = prepare_agent_context_summary_request(settings)
                request = build_request(refresh_summary)
                settings.context = current_file_context()
            try:
                result = request_agent_model(
                    settings, request.system_prompt, request.user_prompt, state.active_task, tools=request.tools,
                    summary_token_budget=request.summary_token_budget, reasoning_items=reasoning_items,
                    turn_metadata=build_agent_turn_metadata(state),
                    image_urls=agent_history_image_urls(turns),
                    audio_urls=agent_history_audio_urls(turns),
                )
            except Exception as exc:
                if request.summary_token_budget is None:
                    raise
                minimum_turns = settings.agent_compact_turns[0]
                settings.compaction_retry_turn = settings.state_turn + minimum_turns
                checkpoint_runtime_state()
                print(
                    "WARNING: Agent context summary generation failed; "
                    f"skipping compaction for {minimum_turns} turns "
                    f"(until turn {settings.compaction_retry_turn}): {format_exception_message(exc)}",
                    file=sys.stderr,
                )
                continue
            reasoning_items = result.reasoning_items
            if result.turn_dir is None:
                raise ValueError("agent controller request did not create a state turn")
            write_state_meta_task_list(result.turn_dir, state.meta_task_list, "response_agent_meta_task_list")
            if request.summary_token_budget is None:
                context_summary.expires_in_turns = max(0, context_summary.expires_in_turns - 1)
                settings.pending_revision_instruction = ""
                settings.advance_expirations = True
                save_turn_metadata(result.turn_dir)
                return result
            state.active_context = update_agent_context_summary(
                context_summary, result.response, state.active_context, file_contexts, turns, file_expires_in_turns,
                pinned_paths, pinned_turn_numbers, current_turn=int(result.turn_dir.name),
                expires_in_turns=settings.agent_context_expires[0], compaction=request.compaction,
            )
            settings.compaction_retry_turn = None
            if request.compaction is not None:
                settings.last_compaction_turn = int(result.turn_dir.name)
                settings.context_assist_require_compaction = False
            advance_expirations = refresh_summary
            settings.advance_expirations = advance_expirations
            save_turn_metadata(result.turn_dir)
            emit_agent_output(settings, format_agent_turn_report(
                "Context summary:\n"
                f"Context compacted: {'yes' if request.compaction is not None else 'no'}\n{context_summary.content}",
                int(result.turn_dir.name),
            ))

    try:
        if model_result is None:
            model_result = request_next()
        else:
            refresh_agent_file_contexts(settings, file_contexts, turns, file_expires_in_turns)
            settings.context = current_file_context()
            context_assist.collect()
            prompt_assist.collect()
            save_turn_metadata(model_result.turn_dir)
    except Exception as exc:
        settings.services.report_error(exc)
        return 1
    while True:
        tool_calls = list(model_result.tool_calls)
        tool_outputs = pending_tool_outputs
        pending_tool_outputs = []
        if not tool_calls:
            print(f"ERROR: {AGENT_CONTROLLER_NO_EXECUTABLE_TOOL_CALL_ERROR}", file=sys.stderr)
            return 1
        review_action, revision_task = settings.services.review_text(
            format_agent_tool_call_report(tool_calls[len(tool_outputs):], meta_task_list=state.meta_task_list),
            "Run these agent tool calls? [y/n/p/h/e/E <prompt>]: ", accept_automatically=settings.agent_auto,
        )
        if review_action == "save":
            return settings.services.emit_response(
                model_result.response, reasoning=model_result.reasoning, print_reasoning=settings.print_reasoning,
                skip_empty=True, suppress_response_output=settings.suppress_response_output,
            )
        if review_action == "reject":
            if settings.services.verbose():
                print("Aborted.", file=sys.stderr)
            return 0
        if review_action == "edit":
            if revision_task is None:
                try:
                    revision_task = settings.services.edit_revision_task(
                        format_agent_tool_call_report(tool_calls, meta_task_list=state.meta_task_list), state.active_task
                    )
                except Exception as exc:
                    print(f"ERROR: Failed to edit agent revision: {exc}", file=sys.stderr)
                    continue
            if not revision_task:
                continue
            try:
                model_result = request_next(revision_task)
            except Exception as exc:
                settings.services.report_error(exc)
                return 1
            continue
        tool_revision_instruction = ""
        readfile_contexts_for_turn = load_state_agent_file_contexts(model_result.turn_dir) if tool_outputs else None

        def save_tool_outputs(*, log_outputs: bool = True) -> bool:
            try:
                write_state_meta_task_list(model_result.turn_dir, state.meta_task_list, "response_agent_meta_task_list")
                if tool_outputs:
                    pending_outputs = [AGENT_TOOL_NOT_EXECUTED_OUTPUT] * (len(tool_calls) - len(tool_outputs))
                    tool_output_text = format_agent_tool_outputs(tool_calls, tool_outputs + pending_outputs)
                    write_state_artifact(model_result.turn_dir, "response_agent_tool_output", tool_output_text)
                    if log_outputs:
                        append_session_log(settings.log_path, f"<agent_tool_output>\n{tool_output_text}\n</agent_tool_output>\n", settings.log_enabled)
                write_state_reasoning_items(model_result.turn_dir, reasoning_items)
                if readfile_contexts_for_turn is not None:
                    write_state_agent_file_contexts(model_result.turn_dir, readfile_contexts_for_turn)
                save_turn_metadata(model_result.turn_dir)
            except Exception as exc:
                print(f"ERROR: Failed to save agent tool output: {exc}", file=sys.stderr)
                return False
            return True

        for tool_call_index in range(len(tool_outputs), len(tool_calls)):
            tool_call = tool_calls[tool_call_index]
            if settings.agent_auto:
                try:
                    emit_agent_output(settings, format_agent_tool_call_report(
                        [tool_call], current_turn=int(model_result.turn_dir.name), meta_task_list=state.meta_task_list,
                        tool_call_number_start=tool_call_index + 1, tool_call_count=len(tool_calls),
                    ))
                except Exception as exc:
                    save_tool_outputs()
                    print(f"ERROR: Failed to write agent tool call output: {exc}", file=sys.stderr)
                    return 1
            turn_task = state.active_task
            tool_context = "\n\n".join(value for value in (state.active_context, tool_call.context) if value)

            def estimate_loaded_context_tokens(contexts: tuple[tuple[str, str], ...], output: str) -> int:
                context_state = replace(
                    state, turns=turns.copy(), file_contexts=file_contexts.copy(),
                    file_expires_in_turns=file_expires_in_turns.copy(), pinned_paths=pinned_paths.copy(),
                    pinned_turn_numbers=pinned_turn_numbers.copy(), meta_task_list=[task.copy() for task in state.meta_task_list],
                    context_summary=replace(context_summary),
                )
                apply_agent_tool_result(
                    context_state, tool_call, AgentToolExecution(output, readfile_contexts=contexts),
                    state_turn=int(model_result.turn_dir.name), tool_call_index=tool_call_index, turn_unix_time=model_result.turn_unix_time,
                    file_context_ids=settings.file_context_ids,
                )
                context_state.turns = [limit_agent_shell_turn_for_context(turn, settings.model_settings.model, settings.token_limit) for turn in context_state.turns]
                return build_agent_controller_request(
                    settings, context_state, hook_contents=hook_contents, limit_context=False, file_context_ids=settings.file_context_ids.copy()
                ).request_tokens

            if tool_call.tool == AGENT_SESSION_TOOL:
                execution = AgentToolExecution("Agent session ended.")
            elif tool_call.tool == AGENT_META_CONTEXT_CONTROL_TOOL or tool_call.tool in AGENT_CONTEXT_REMOVAL_TOOLS:
                execution = AgentToolExecution("")
            elif tool_call.tool == AGENT_LOAD_FILE_FROM_STORAGE_TOOL:
                arguments = tool_call.arguments
                if arguments is None:
                    execution = AgentToolExecution(f"ERROR: {AGENT_LOAD_FILE_FROM_STORAGE_TOOL} tool received no paths.")
                else:
                    execution = run_agent_load_file_from_storage_tool(
                        settings, arguments.get("paths"), estimate_context_tokens=estimate_loaded_context_tokens,
                        response_token_estimate=estimate_agent_response_tokens(
                            settings.model_settings.model, turns, settings.token_limit
                        ),
                    )
            elif tool_call.tool in (
                AGENT_LOAD_IMAGE_FROM_STORAGE_TOOL, AGENT_LOAD_AUDIO_FROM_STORAGE_TOOL,
            ):
                arguments = tool_call.arguments
                if arguments is None:
                    execution = AgentToolExecution(f"ERROR: {tool_call.tool} tool received no paths.")
                else:
                    load_media = (
                        run_agent_load_image_from_storage_tool
                        if tool_call.tool == AGENT_LOAD_IMAGE_FROM_STORAGE_TOOL
                        else run_agent_load_audio_from_storage_tool
                    )
                    execution = load_media(
                        settings, arguments.get("paths"), model_result.turn_dir,
                        tool_call_index=tool_call_index,
                    )
            elif tool_call.tool == AGENT_META_TASK_LIST_TOOL:
                arguments = tool_call.arguments
                if not isinstance(arguments, dict):
                    execution = AgentToolExecution("ERROR: Task list tool received no operations.")
                else:
                    execution = run_agent_meta_task_list_tool(settings, state.meta_task_list, arguments.get("operations"))
            elif tool_call.tool == AGENT_PATCH_TOOL:
                patch_result = settings.services.patch_manager.run_agent_tool(
                    tool_call.arguments, model_result.turn_dir, turn_task, patch_suffix=settings.patch_suffix,
                    suffix_provided=settings.suffix_provided, patch_review=settings.patch_review, auto=settings.agent_auto,
                    suffix_argument_provided=settings.patch_suffix_argument_provided, tool_call_index=tool_call_index,
                )
                execution = load_agent_created_file_contexts(
                    settings, AgentToolExecution(patch_result.output, patch_result.revision_instruction),
                    patch_result.created_paths, estimate_context_tokens=estimate_loaded_context_tokens,
                    response_token_estimate=estimate_agent_response_tokens(
                        settings.model_settings.model, turns, settings.token_limit
                    ),
                )
            elif tool_call.tool == AGENT_SHELL_TOOL:
                arguments = tool_call.arguments
                if arguments is None:
                    execution = AgentToolExecution("ERROR: Shell tool received no command manifest.")
                else:
                    try:
                        commands, _ = parse_shell_response(arguments)
                    except ValueError as exc:
                        execution = AgentToolExecution(f"ERROR: Shell tool received invalid commands: {exc}")
                    else:
                        execution = run_agent_shell_tool(settings, commands, model_result.turn_dir, turn_task, tool_call_index=tool_call_index)
            elif tool_call.tool == AGENT_AGENT_TOOL:
                if tool_call.profile_name:
                    execution = run_agent_profile_tool(
                        settings, tool_call.profile_name, tool_call.task, tool_context,
                        reasoning_items=reasoning_items, image_urls=agent_history_image_urls(turns),
                        audio_urls=agent_history_audio_urls(turns),
                        pinned_file_paths=agent_pinned_file_paths(turns, pinned_paths, pinned_turn_numbers),
                    )
                    reasoning_items = execution.reasoning_items
                else:
                    execution = AgentToolExecution("Started the requested agent task for the next turn.")
            else:
                continue
            execution = apply_agent_tool_result(
                state, tool_call, execution, state_turn=int(model_result.turn_dir.name),
                tool_call_index=tool_call_index, turn_unix_time=model_result.turn_unix_time,
                file_context_ids=settings.file_context_ids,
            )
            tool_output = execution.output
            if (
                tool_call.tool == AGENT_AGENT_TOOL and not tool_call.profile_name and tool_output
                and not tool_output.startswith("ERROR:") and settings.task_file_prompt is not None
            ):
                settings.task_file_prompt.text = state.active_task
            if tool_call.tool in (AGENT_PATCH_TOOL, AGENT_SHELL_TOOL):
                tool_revision_instruction = execution.revision_instruction or ""
            if tool_output.startswith("ERROR:"):
                print(tool_output, file=sys.stderr)
            if execution.readfile_contexts is not None:
                readfile_contexts_for_turn = (readfile_contexts_for_turn or ()) + execution.readfile_contexts
            tool_outputs.append(tool_output)
            settings.context = current_file_context()
            if tool_revision_instruction:
                settings.pending_revision_instruction = tool_revision_instruction
            if not save_tool_outputs(log_outputs=tool_call_index + 1 == len(tool_calls)):
                return 1
            if tool_call.tool == AGENT_SESSION_TOOL:
                return settings.services.emit_response(
                    "" if settings.agent_auto else tool_call.reason, reasoning=model_result.reasoning,
                    print_reasoning=settings.print_reasoning, skip_empty=True,
                    suppress_response_output=settings.suppress_response_output, append_output=settings.agent_auto,
                )
        try:
            model_result = request_next(tool_revision_instruction)
        except Exception as exc:
            settings.services.report_error(exc)
            return 1

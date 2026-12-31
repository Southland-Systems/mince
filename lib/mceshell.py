from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from mcecore import (
    STATE_DIR,
    CumulativeStats,
    ModelRequestSettings,
    ModelResponseError,
    TaskFilePrompt,
    _load_reused_session_turn_artifacts,
    append_state_response_error,
    build_request_prompts,
    complete_state_turn,
    estimate_request_tokens,
    format_model_response_log,
    iter_completed_state_turn_directories,
    join_prompt_sections,
    last_completed_state_turn,
    parse_json_response,
    parse_session_turn,
    quote_tag_attribute,
    read_first_present_state_artifact,
    read_optional_state_artifact,
    read_state_artifact,
    start_state_turn,
    token_encoding_for_model,
    truncate_text_to_tokens,
    validate_session_name,
    write_state_artifact,
)


DEFAULT_SHELL_SYSTEM_PROMPT = (
    "Generate safe, necessary shell commands for the task. Return commands "
    "using the shell command JSON Schema. Each command has a command string "
    "and a concise, non-empty reason describing why it is needed. Use a lines "
    "array only when the command needs standard input; its entries are sent in "
    "order. Commands are reviewed before execution. After command output, use "
    "action=commands for more work or action=session_end with an empty commands "
    "array and a non-empty reason that completes the session."
)
DEFAULT_SHELL_CONFIG: dict[str, Any] = {
    "shell": "off",
    "shell_trace": "off",
    "shell_networking": "off",
    "shell_timeout": 0,
}
BUILTIN_SHELL_CONFIG_PROFILE: dict[str, Any] = {
    "explicit_prompt_cache": "on",
    "shell": "on",
    "shell_timeout": 300,
    "prompt_expansion": "on",
}
SHELL_STATE_TURN_ARTIFACTS = (
    "response_shell_output",
    "response_shell_trace",
)
SHELL_STATE_INDEXED_TURN_ARTIFACT_PATTERNS: dict[str, str] = {
    "response_shell_output": r"response_shell_output_[0-9]+",
    "response_shell_trace": r"response_shell_trace_[0-9]+_[0-9]+",
}
SHELL_OUTPUT_TOKEN_FRACTION = 0.8
SHELL_PAGER_ENVIRONMENT: dict[str, str] = {
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "SYSTEMD_PAGER": "cat",
    "MANPAGER": "cat",
    "GH_PAGER": "cat",
    "AWS_PAGER": "cat",
    "PSQL_PAGER": "cat",
}

SHELL_COMMAND_ITEM_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "command": {"type": "string", "minLength": 1},
            "reason": {"type": "string", "minLength": 1},
        },
        "required": ["command", "reason"],
    },
    {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "command": {"type": "string", "minLength": 1},
            "lines": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string"},
            },
            "reason": {"type": "string", "minLength": 1},
        },
        "required": ["command", "lines", "reason"],
    },
]
SHELL_COMMAND_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "name": "shell_commands",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "commands": {
                "type": "array",
                "minItems": 1,
                "items": {"anyOf": SHELL_COMMAND_ITEM_SCHEMAS},
            },
        },
        "required": ["commands"],
    },
}
SHELL_FOLLOWUP_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "name": "shell_followup",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["commands", "session_end"]},
            "commands": {
                "type": "array",
                "minItems": 0,
                "items": {"anyOf": SHELL_COMMAND_ITEM_SCHEMAS},
            },
            "reason": {"type": "string"},
        },
        "required": ["action", "commands", "reason"],
    },
}


@dataclass(frozen=True)
class ShellStep:
    command: str
    lines: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class ReusedShellTurn:
    turn_dir: Path
    task: str
    response: str
    reasoning: str
    shell_output: str | None


@dataclass(frozen=True)
class ShellTurn:
    commands: tuple[ShellStep, ...]
    output: str


@dataclass(frozen=True)
class ShellServices:
    record_model_turn: Callable[..., Any]
    execute_request: Callable[..., Any]
    is_temporary_error: Callable[[BaseException], bool]
    report_error: Callable[[BaseException], None]
    review_text: Callable[..., tuple[str, str | None]]
    edit_revision_task: Callable[..., str]
    emit_response: Callable[..., int]
    format_response_stats: Callable[..., str]
    verbose: Callable[[], bool]


def disable_shell_options(
    args: argparse.Namespace,
    *,
    include_execution: bool = False,
) -> None:
    disabled_options: dict[str, Any] = {"shell": False}
    if include_execution:
        disabled_options.update({
            "contain": None,
            "shell_networking": False,
            "shell_trace": False,
            "shell_timeout": 0,
            "shell_system_prompt": None,
        })
    for option_name, value in disabled_options.items():
        setattr(args, option_name, value)


def validate_shell_options(
    args: argparse.Namespace,
    config: dict[str, Any],
    contain: tuple[Path, ...] | None,
    task_files: list[Path],
) -> None:
    shell_mode = config["shell"]
    agent_mode = config["agent"]
    if config["patch"] and shell_mode:
        raise ValueError("--shell cannot be combined with --patch")
    if contain is not None and not (shell_mode or agent_mode):
        raise ValueError("--contain requires --shell or --agent")
    if config["shell_networking"] and not (shell_mode or agent_mode):
        raise ValueError("--shell-networking requires --shell or --agent")
    if config["shell_trace"] and not (shell_mode or agent_mode):
        raise ValueError("--shell-trace requires --shell or --agent")
    if config["shell_trace"] and shutil.which("strace") is None:
        raise ValueError("--shell-trace requires strace to be available in PATH")
    if (
        shell_mode
        and args.resume_session is None
        and not (args.task or task_files)
    ):
        raise ValueError("--shell requires --task or --task-file")
    if shell_mode and (args.ask or args.ask_file):
        raise ValueError("--shell only supports --task or --task-file")


def _shell_step_from_value(value: Any, index: int) -> ShellStep:
    if not isinstance(value, dict):
        raise ValueError(f"shell command {index} must be an object")
    allowed_keys = {"command", "lines", "reason"}
    unexpected = set(value) - allowed_keys
    if unexpected:
        raise ValueError(
            f"shell command {index} has unexpected fields: "
            + ", ".join(sorted(unexpected))
        )
    command_value = value.get("command")
    if not isinstance(command_value, str) or not command_value.strip():
        raise ValueError(f"shell command {index} requires a non-empty command")
    command = command_value.strip()
    if "\x00" in command:
        raise ValueError(f"shell command {index} cannot contain a null byte")
    reason_value = value.get("reason")
    if not isinstance(reason_value, str) or not reason_value.strip():
        raise ValueError(f"shell command {index} requires a non-empty reason")
    reason = reason_value.strip()
    if "lines" not in value:
        return ShellStep(command=command, reason=reason)
    raw_lines = value["lines"]
    if not isinstance(raw_lines, list) or not raw_lines:
        raise ValueError(f"shell script {index} requires a non-empty lines array")
    if any(not isinstance(line, str) for line in raw_lines):
        raise ValueError(f"shell script {index} lines must be strings")
    return ShellStep(command=command, lines=tuple(raw_lines), reason=reason)


def normalize_shell_commands(values: Any) -> list[ShellStep]:
    if not isinstance(values, list) or not values:
        raise ValueError("shell manifest commands must be a non-empty array")
    return [
        _shell_step_from_value(value, index)
        for index, value in enumerate(values, start=1)
    ]


def parse_shell_response(
    raw: Any,
    response_json_repair: bool = False,
    *,
    followup: bool | None = False,
) -> tuple[list[ShellStep], str | None]:
    response = (
        parse_json_response(raw, response_json_repair)
        if isinstance(raw, str)
        else raw
    )
    if followup is None:
        followup = isinstance(response, dict) and "action" in response
    label = "shell follow-up response" if followup else "shell manifest"
    if not isinstance(response, dict):
        raise ValueError(f"{label} must contain a JSON object")
    if not followup:
        if set(response) != {"commands"}:
            raise ValueError("shell manifest must contain only a commands field")
        return normalize_shell_commands(response["commands"]), None
    if set(response) != {"action", "commands", "reason"}:
        raise ValueError("shell follow-up response must contain only action, commands, and reason")
    action = response["action"]
    if action not in ("commands", "session_end"):
        raise ValueError("shell follow-up action must be commands or session_end")
    reason = response["reason"]
    if not isinstance(reason, str):
        raise ValueError("shell follow-up reason must be a string")
    commands_value = response["commands"]
    if not isinstance(commands_value, list):
        raise ValueError("shell follow-up commands must be an array")
    if action == "session_end":
        if not reason.strip():
            raise ValueError("shell follow-up session_end reason cannot be empty")
        if commands_value:
            raise ValueError("shell follow-up session_end commands must be empty")
        return [], reason
    return normalize_shell_commands(commands_value), None


def shell_heredoc_delimiter(lines: tuple[str, ...]) -> str:
    input_lines = set("\n".join(lines).splitlines())
    delimiter = "MINCE_SCRIPT"
    suffix = 1
    while delimiter in input_lines:
        delimiter = f"MINCE_SCRIPT_{suffix}"
        suffix += 1
    return delimiter


def format_shell_commands(
    commands: list[ShellStep],
    include_reasons: bool = True,
) -> str:
    blocks: list[str] = []
    for index, step in enumerate(commands, start=1):
        reason_prefix = (
            f"{step.reason}\n" if include_reasons and step.reason else ""
        )
        if step.lines:
            delimiter = shell_heredoc_delimiter(step.lines)
            block = (
                f"{reason_prefix}[{index}] $ {step.command} <<'{delimiter}'\n"
                + "\n".join(step.lines)
                + f"\n{delimiter}"
            )
        else:
            block = f"{reason_prefix}[{index}] $ {step.command}"
        blocks.append(block)
    return "\n\n".join(blocks)


def limit_shell_output_for_context(
    shell_output: str,
    model: str,
    token_limit: int,
    *,
    estimate_context_tokens: Callable[[str], int] | None = None,
) -> str:
    max_output_tokens = max(
        0, int(token_limit * SHELL_OUTPUT_TOKEN_FRACTION)
    )

    def fits_context(output: str) -> bool:
        return (
            estimate_context_tokens is None
            or estimate_context_tokens(output) <= token_limit
        )

    return truncate_text_to_tokens(
        shell_output, model, max_output_tokens, fits_context=fits_context
    )


def handle_shell_session_print_json(
    values: list[str],
    response_json_repair: bool = False,
) -> int:
    try:
        if len(values) not in (1, 2):
            raise ValueError(
                '--shell-session-print-json requires SESSION and optional TURN'
            )
        session_name = validate_session_name(values[0])
        requested_turn = (
            parse_session_turn(values[1], '--shell-session-print-json')
            if len(values) == 2
            else None
        )
        state_session_dir = STATE_DIR / session_name
        turn_dir = last_completed_state_turn(
            state_session_dir,
            requested_turn,
        )
        response = read_state_artifact(turn_dir / 'response')
        response_json = parse_json_response(response, response_json_repair)
        if not isinstance(response_json, dict):
            raise ValueError('shell session response must be a JSON object')
        print(json.dumps(response_json, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(
            f'ERROR: Failed to print shell session JSON: {exc}',
            file=sys.stderr,
        )
        return 1
    return 0


def load_reused_session_shell_turn(
    state_session_dir: Path,
    turn: int | None = None,
) -> ReusedShellTurn:
    turn_dir, artifacts = _load_reused_session_turn_artifacts(
        state_session_dir,
        turn,
        ("request_task", "response"),
        "completed shell turn has no request_task or response",
    )
    artifact = read_first_present_state_artifact((
        turn_dir / "response_shell_output_0",
        turn_dir / "response_shell_output",
    ))
    return ReusedShellTurn(
        turn_dir=turn_dir,
        task=artifacts["request_task"],
        response=artifacts["response"],
        reasoning=read_optional_state_artifact(
            turn_dir / "response_reasoning"
        ) or "",
        shell_output=artifact[1] if artifact is not None else None,
    )


def load_reused_session_shell_command_turn(
    state_session_dir: Path,
    turn: int | None = None,
    response_json_repair: bool = False,
) -> ReusedShellTurn:
    selected_turn_dir = last_completed_state_turn(
        state_session_dir,
        turn,
    )
    candidate_turns = iter_completed_state_turn_directories(
        state_session_dir,
        int(selected_turn_dir.name),
        reverse=True,
    )

    for candidate_turn, _ in candidate_turns:
        try:
            shell_turn = load_reused_session_shell_turn(
                state_session_dir,
                candidate_turn,
            )
            commands, _ = parse_shell_response(
                shell_turn.response, response_json_repair, followup=None
            )
        except ValueError:
            continue
        if commands:
            return shell_turn

    raise ValueError(
        "completed shell session has no reusable command turn: "
        f"{state_session_dir}"
    )


def load_reused_shell_session(
    state_session_dir: Path,
    *,
    turn: int | None,
    task: str,
    task_supplied: bool,
    task_file_prompt: TaskFilePrompt | None,
    response_json_repair: bool,
    expand_prompt: Callable[[str], str],
) -> tuple[ReusedShellTurn, str, str | None]:
    shell_turn = load_reused_session_shell_turn(state_session_dir, turn)
    reused_task = shell_turn.task
    revision_task = None
    if task_supplied:
        if not task:
            raise ValueError("resumed session revision task cannot be empty")
        revision_task = (
            task_file_prompt.text
            if task_file_prompt is not None
            else task
        )
    task = expand_prompt(reused_task)
    if revision_task is not None:
        shell_turn = load_reused_session_shell_command_turn(
            state_session_dir,
            turn=turn,
            response_json_repair=response_json_repair,
        )
        task = expand_prompt(shell_turn.task)
    return shell_turn, task, revision_task


def format_shell_command_archive(
    archived_turns: list[ShellTurn],
) -> str:
    turn_blocks: list[str] = []
    for turn in archived_turns:
        if not turn.commands:
            continue
        turn_blocks.append(
            f"<shell_turn index='{len(turn_blocks) + 1}'>\n"
            f"{format_shell_commands(list(turn.commands), include_reasons=False)}\n"
            "</shell_turn>"
        )
    return "\n".join(turn_blocks)


def build_shell_followup_prompts(
    system_prompt: str,
    task: str,
    shell_output: list[ShellTurn | str] | str,
    json_schema: dict[str, Any] | None = None,
    shell_command_archive: list[ShellTurn] | None = None,
) -> tuple[str, str]:
    output_values = (
        [shell_output] if isinstance(shell_output, str) else shell_output
    )
    output_history = [
        value
        if isinstance(value, ShellTurn)
        else ShellTurn(commands=(), output=str(value))
        for value in output_values
    ]
    archive_text = format_shell_command_archive(
        shell_command_archive or []
    )
    archive_block = (
        "<shell_command_context name='archive'>\n"
        f"{archive_text}\n"
        "</shell_command_context>"
        if archive_text
        else ""
    )
    shell_turn_blocks = "\n\n".join(
        f"<shell_turn index='{index}'>\n"
        f"<shell_output>\n{turn.output}\n</shell_output>\n"
        "</shell_turn>"
        for index, turn in enumerate(output_history, start=1)
    )
    return build_request_prompts(
        system_prompt=system_prompt,
        task=task,
        context=None,
        response_format="schema" if json_schema is not None else "text",
        json_schema=json_schema,
        additional_prompt=join_prompt_sections(archive_block, shell_turn_blocks),
        additional_instructions=(
            "The accepted shell commands from each turn have now been executed. "
            "Their actual output is in `<shell_output>`. Decide whether more "
            "commands are needed or end the session. Use action=commands with "
            "a non-empty commands array when more shell work is needed; otherwise "
            "use action=session_end with an empty commands array and a non-empty "
            "reason that completes the session."
        ),
    )


def review_shell_commands(
    commands: list[ShellStep],
    accept_noninteractive: bool = False,
    accept_automatically: bool = False,
    *,
    review_text: Callable[..., tuple[str, str | None]],
) -> tuple[str, str | None]:
    return review_text(
        format_shell_commands(commands),
        'Run these shell commands? [y/n/p/h/e/E <prompt>]: ',
        accept_automatically=accept_automatically,
        accept_noninteractive=accept_noninteractive,
    )


def _shell_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "")


def _terminate_shell_process(
    process: Any,
    unit_name: str | None = None,
) -> None:
    if unit_name is not None:
        try:
            subprocess.run(
                [
                    "/usr/bin/systemctl",
                    "--user",
                    "kill",
                    "--signal=SIGKILL",
                    "--kill-whom=all",
                    unit_name,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except Exception:
            pass
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    if process.poll() is None:
        process.kill()


def _contained_shell_command(
    command: list[str],
    paths: tuple[Path, ...],
    shell_networking: bool,
    unit_name: str,
    timeout: int | None = None,
) -> list[str]:
    if sys.platform != "linux":
        raise OSError("shell containment requires Linux")
    arguments = [
        "/usr/bin/systemd-run",
        "--user",
        "--quiet",
        "--wait",
        "--collect",
        f"--unit={unit_name}",
        "--pipe",
        f"--working-directory={Path.cwd()}",
        "--property=Type=exec",
        "--property=ProtectSystem=strict",
        "--property=ProtectHome=read-only",
        "--property=PrivateTmp=yes",
        "--property=PrivateDevices=yes",
        "--property=NoNewPrivileges=yes",
        "--property=ProtectClock=yes",
        "--property=ProtectControlGroups=yes",
        "--property=ProtectHostname=yes",
        "--property=ProtectKernelLogs=yes",
        "--property=ProtectKernelModules=yes",
        "--property=ProtectKernelTunables=yes",
        "--property=LockPersonality=yes",
        "--property=RestrictRealtime=yes",
        "--property=RestrictSUIDSGID=yes",
        "--property=RestrictNamespaces=yes",
        f"--property=RuntimeMaxSec={timeout if timeout is not None else 'infinity'}",
    ]
    arguments.extend(
        f"--setenv={name}={value}"
        for name, value in SHELL_PAGER_ENVIRONMENT.items()
    )
    if paths:
        read_write_paths = " ".join(
            json.dumps(str(path), ensure_ascii=False) for path in paths
        )
        arguments.append(f"--property=ReadWritePaths={read_write_paths}")
    if not shell_networking:
        arguments.extend(
            [
                "--property=PrivateNetwork=yes",
                "--property=RestrictAddressFamilies=AF_UNIX",
            ]
        )
    return [*arguments, "--", *command]


def _shell_address_family_restriction() -> Callable[[], None]:
    if sys.platform != "linux":
        raise OSError("shell networking restrictions require Linux")
    import pyseccomp as seccomp

    seccomp_filter = seccomp.SyscallFilter(defaction=seccomp.ALLOW)
    denied_action = seccomp.ERRNO(errno.EAFNOSUPPORT)
    for syscall in ("socket", "socketpair"):
        seccomp_filter.add_rule(
            denied_action,
            syscall,
            seccomp.Arg(0, seccomp.NE, socket.AF_UNIX),
        )
    return seccomp_filter.load


def execute_shell_commands(
    commands: list[ShellStep],
    timeout: int | None = None,
    contain: tuple[Path, ...] | None = None,
    shell_networking: bool = False,
    print_exit_status: bool = False,
    shell_trace: bool = False,
    turn_dir: Path | None = None,
    tool_call_index: int = 0,
    *,
    verbose: Callable[[], bool] = lambda: True,
) -> str:
    output_blocks: list[str] = []
    command_timeout = int(timeout) if timeout else None
    for index, step in enumerate(commands, start=1):
        script_input = None
        if step.lines:
            script_input = "\n".join(step.lines) + "\n"
        command_start_time = time.perf_counter()
        try:
            command = ["/bin/sh", "-c", step.command]
            paths = contain
            if shell_trace:
                if sys.platform != "linux":
                    raise OSError("shell tracing requires Linux")
                if turn_dir is None:
                    raise ValueError(
                        "shell tracing requires a state turn directory"
                    )
                trace_path = turn_dir.resolve() / (
                    f"response_shell_trace_{tool_call_index}_{index}"
                )
                trace_fd = os.open(
                    trace_path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                os.close(trace_fd)
                command = [
                    "strace",
                    "-f",
                    "-ttt",
                    "-T",
                    "-s",
                    "0",
                    "-v",
                    "-yy",
                    "-e",
                    "trace=all",
                    "-o",
                    str(trace_path),
                    "--",
                    *command,
                ]
                if paths is not None:
                    paths = (*paths, trace_path)
            unit_name: str | None = None
            preexec_fn: Callable[[], None] | None = None
            if paths is not None:
                unit_name = f"mince-shell-{os.getpid()}-{time.time_ns()}.service"
                command = _contained_shell_command(
                    command,
                    paths,
                    shell_networking,
                    unit_name,
                    command_timeout,
                )
            elif not shell_networking:
                preexec_fn = _shell_address_family_restriction()
            use_shell = contain is None and not shell_trace
            process = subprocess.Popen(
                step.command if use_shell else command,
                shell=use_shell,
                stdin=subprocess.PIPE if script_input is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, **SHELL_PAGER_ENVIRONMENT},
                start_new_session=os.name == "posix",
                preexec_fn=preexec_fn,
            )
            try:
                stdout, stderr = process.communicate(
                    script_input,
                    timeout=command_timeout,
                )
                status = str(process.returncode)
            except subprocess.TimeoutExpired:
                _terminate_shell_process(process, unit_name)
                stdout, stderr = process.communicate()
                status = "timeout"
                stderr = (
                    _shell_text(stderr) + "\n"
                    if stderr
                    else ""
                ) + (
                    f"command exceeded timeout of {command_timeout} seconds"
                )
            except BaseException:
                _terminate_shell_process(process, unit_name)
                try:
                    process.communicate()
                except Exception:
                    pass
                raise
            stdout = _shell_text(stdout)
            stderr = _shell_text(stderr)
        except Exception as exc:
            status = "error"
            stdout = ""
            stderr = f"{type(exc).__name__}: {exc}"

        if verbose() and print_exit_status:
            elapsed = time.perf_counter() - command_start_time
            status_text = (
                "timed out" if status == "timeout"
                else "execution error" if status == "error"
                else f"{status}"
            )
            print(
                f"Exit status {index}/{len(commands)}: {status_text} "
                f"({elapsed:.1f}s)",
                file=sys.stderr,
                flush=True,
            )

        stdout = "\n" + stdout if stdout != "" else stdout
        stderr = "\n" + stderr if stderr != "" else stderr
        output_blocks.append(
            f"<shell_command index='{index}'>\n"
            f"<shell>\n{format_shell_commands([step])}\n</shell>\n"
            f"<exit_status>{status}</exit_status>\n"
            f"<stdout>{stdout}</stdout>\n"
            f"<stderr>{stderr}</stderr>\n"
            "</shell_command>"
        )
    return "\n".join(output_blocks)


def run_shell_mode(
    *,
    args: argparse.Namespace,
    services: ShellServices,
    settings: ModelRequestSettings,
    task: str,
    task_file_prompt: TaskFilePrompt | None,
    base_full_system_prompt: str,
    full_system_prompt: str,
    user_prompt: str,
    context: str,
    state_session_dir: Path,
    initial_state_turn: int,
    file_paths: list[Path],
    contain: tuple[Path, ...] | None,
    shell_networking: bool,
    shell_timeout: int,
    shell_trace: bool,
    print_reasoning: bool,
    suppress_response_output: bool,
    cumulative_stats: CumulativeStats,
    append_log: Callable[[str], None],
    log_response_stats: Callable[[str], None],
    expand_prompt: Callable[[str], str],
    reused_shell_turn: ReusedShellTurn | None = None,
    shell_revision_task: str | None = None,
    resumed: bool = False,
    initial_reasoning_items: tuple[dict[str, Any], ...] = (),
    before_turn: Callable[[], Any] | None = None,
    image_urls: tuple[str, ...] = (),
    audio_urls: tuple[str, ...] = (),
) -> int:
    model_settings = settings.model_settings
    model = model_settings.model
    token_limit = settings.token_limit
    response_json_repair = model_settings.response_json_repair
    state_turn = initial_state_turn
    reasoning_items = initial_reasoning_items
    resume_reused_shell_turn = (
        args.noninteractive and reused_shell_turn is not None
    )
    complete_reused_shell_turn_after_execution = (
        resume_reused_shell_turn and shell_revision_task is not None
    )
    request_tokens = estimate_request_tokens(
        model=model,
        system_prompt=full_system_prompt,
        user_prompt=user_prompt,
    )
    if args.estimate_only:
        print(request_tokens)
        return 0
    if not resume_reused_shell_turn and request_tokens > token_limit:
        print(
            f"ERROR: Estimated input token count ({request_tokens}) exceeds "
            f"token limit ({token_limit})",
            file=sys.stderr,
        )
        return 1

    state_turn_path: Path | None = None

    def emit_shell_response(text: str, reasoning: str) -> int:
        return services.emit_response(
            text,
            reasoning=reasoning,
            print_reasoning=print_reasoning,
            suppress_response_output=suppress_response_output,
            output_file_path=args.output_file,
        )

    def request_model_turn(
        request_system_prompt: str,
        request_user_prompt: str,
        *,
        json_schema_override: dict[str, Any] | None = None,
        request_tokens: int | None = None,
    ) -> tuple[str, str]:
        nonlocal state_turn, state_turn_path, reasoning_items
        if before_turn is not None:
            before_turn()
        request = services.record_model_turn(
            settings,
            cumulative_stats,
            append_log,
            turn=state_turn,
            prefix="request_type=shell",
        )
        request.prepare(
            request_system_prompt, request_user_prompt,
            request_tokens=request_tokens,
        )
        request.check_token_limit()
        request.log_request()
        request.start_state(
            state_session_dir, state_turn, task, file_paths
        )
        try:
            with request.record():
                def request_response() -> tuple[str, Any]:
                    response_obj, response = request.call(
                        image_urls=image_urls,
                        audio_urls=audio_urls,
                        response_format="schema",
                        json_schema=(
                            SHELL_COMMAND_SCHEMA
                            if json_schema_override is None
                            else json_schema_override
                        ),
                        retry=0,
                        report_errors=False,
                        reasoning_items=reasoning_items,
                    )
                    if not response.strip():
                        raise ModelResponseError("LLM returned an empty response")
                    return response, response_obj

                response, response_obj = services.execute_request(
                    request_response,
                    retry=model_settings.retry,
                    operation_name="API request",
                    error_logger=append_log,
                    retry_if=services.is_temporary_error,
                )
                parse_shell_response(
                    response,
                    response_json_repair,
                    followup=json_schema_override is SHELL_FOLLOWUP_SCHEMA,
                )
                reasoning, response_reasoning_items = request.complete(
                    response_obj, response
                )
                if request.turn_dir is not None:
                    state_turn += 1
                reasoning_items = response_reasoning_items
        except Exception as exc:
            request.record_error(exc)
            raise
        finally:
            log_response_stats(request.response_stats)
        state_turn_path = request.turn_dir
        return response, reasoning

    if resume_reused_shell_turn:
        result = reused_shell_turn.response
        reasoning = reused_shell_turn.reasoning
        try:
            if before_turn is not None:
                before_turn()
            state_turn_path = start_state_turn(
                state_session_dir,
                state_turn,
                full_system_prompt,
                task,
                file_paths=file_paths,
            )
            parse_shell_response(result, response_json_repair, followup=None)
            reused_request = read_optional_state_artifact(
                reused_shell_turn.turn_dir / "request"
            )
            if reused_request is not None:
                write_state_artifact(
                    state_turn_path,
                    "request",
                    reused_request,
                )
            if reused_shell_turn.shell_output is not None:
                write_state_artifact(
                    state_turn_path,
                    "response_shell_output_0",
                    reused_shell_turn.shell_output,
                )
            complete_state_turn(
                state_turn_path, reasoning, result, reasoning_items
            )
            state_turn += 1
        except Exception as exc:
            if state_turn_path is not None:
                append_state_response_error(state_turn_path, exc)
            print(
                f"ERROR: Failed to save resumed shell turn: {exc}",
                file=sys.stderr,
            )
            return 1
        reused_request_characters = (
            len(reused_request) if reused_request is not None else 0
        )
        reused_request_tokens = (
            len(token_encoding_for_model(model).encode(reused_request))
            if reused_request is not None
            else 0
        )
        append_log(
            f"<resumed_shell_turn path={quote_tag_attribute(reused_shell_turn.turn_dir)}>\n"
        )
        if reused_request is not None:
            reused_record = services.record_model_turn(
                ModelRequestSettings(model_settings, token_limit, None),
                cumulative_stats,
                append_log,
                turn=int(state_turn_path.name),
                prefix="request_type=shell reused=true",
                request_text=reused_request,
                request_tokens=reused_request_tokens,
                request_characters=reused_request_characters,
            )
            reused_record.log_request()
        else:
            append_log(
                "<request_unavailable>Saved shell turn has no request text.</request_unavailable>\n"
            )
        append_log(format_model_response_log(result, reasoning))
        log_response_stats(
            services.format_response_stats(
                request_characters=reused_request_characters,
                request_tokens=reused_request_tokens,
                processing_time=0.0,
                response_text=result,
                cumulative_stats=cumulative_stats,
                turn=int(state_turn_path.name),
                prefix="request_type=shell reused=true",
            )
        )
        append_log("</resumed_shell_turn>\n")
    else:
        try:
            result, reasoning = request_model_turn(
                full_system_prompt,
                user_prompt,
                request_tokens=request_tokens,
            )
        except Exception as exc:
            services.report_error(exc)
            return 1

    shell_turn_history: list[ShellTurn] = []
    archived_shell_turns: list[ShellTurn] = []
    pending_reused_shell_output = (
        reused_shell_turn.shell_output
        if resume_reused_shell_turn and reused_shell_turn is not None
        else None
    )

    def request_shell_revision(
        revision_task: str,
        shell_commands: list[ShellStep],
    ) -> tuple[str, str]:
        nonlocal task, full_system_prompt
        previous_task = task
        if task_file_prompt is None:
            task = expand_prompt(revision_task)
        else:
            task_file_prompt.text = revision_task
            task = task_file_prompt.read()
        full_system_prompt, revision_user_prompt = build_request_prompts(
            system_prompt=base_full_system_prompt,
            task=task,
            context=context,
            response_format="schema",
            json_schema=SHELL_COMMAND_SCHEMA,
            additional_prompt=(
                '<shell_revision>\n'
                f'<previous_task>\n{previous_task}\n</previous_task>\n'
                '<previous_commands>\n'
                f'{format_shell_commands(shell_commands, include_reasons=False)}\n'
                '</previous_commands>\n'
                '</shell_revision>'
            ),
            additional_instructions=(
                "Use the `<previous_task>` and `<previous_commands>` with the "
                "provided updated user instructions; keep everything as-is that "
                "was not changed by the updated user instructions."
            ),
        )
        return request_model_turn(
            full_system_prompt,
            revision_user_prompt,
        )

    def request_shell_followup(
        shell_output: str,
        shell_commands: list[ShellStep],
    ) -> tuple[str, str]:
        nonlocal task
        if task_file_prompt is not None:
            task = task_file_prompt.read()
        followup_schema = SHELL_FOLLOWUP_SCHEMA
        shell_turn_history.append(
            ShellTurn(
                commands=tuple(shell_commands),
                output=limit_shell_output_for_context(
                    shell_output,
                    model,
                    token_limit,
                ),
            )
        )

        def build_followup_request(
            history: list[ShellTurn],
        ) -> tuple[str, str, int]:
            followup_system_prompt, followup_user_prompt = build_shell_followup_prompts(
                system_prompt=base_full_system_prompt,
                task=task,
                shell_output=history,
                json_schema=followup_schema,
                shell_command_archive=archived_shell_turns,
            )
            return (
                followup_system_prompt,
                followup_user_prompt,
                estimate_request_tokens(
                    model=model,
                    system_prompt=followup_system_prompt,
                    user_prompt=followup_user_prompt,
                ),
            )

        while True:
            (
                followup_system_prompt, followup_user_prompt,
                followup_request_tokens,
            ) = build_followup_request(shell_turn_history)
            if followup_request_tokens <= token_limit:
                break
            if len(shell_turn_history) > 1:
                removed_turn = shell_turn_history.pop(0)
                if removed_turn.commands:
                    archived_shell_turns.append(removed_turn)
                continue
            if archived_shell_turns:
                archived_shell_turns.pop(0)
                continue
            current_turn = shell_turn_history[-1]

            def estimate_shell_context_tokens(output: str) -> int:
                candidate_history = [
                    *shell_turn_history[:-1],
                    replace(current_turn, output=output),
                ]
                return build_followup_request(candidate_history)[2]

            empty_request_tokens = estimate_shell_context_tokens("")
            if empty_request_tokens > token_limit:
                raise ValueError(
                    f'Estimated shell follow-up input token count '
                    f'({empty_request_tokens}) exceeds token limit '
                    f'({token_limit})'
                )
            shell_turn_history[-1] = replace(
                current_turn,
                output=limit_shell_output_for_context(
                    shell_output,
                    model,
                    token_limit,
                    estimate_context_tokens=estimate_shell_context_tokens,
                ),
            )
        return request_model_turn(
            followup_system_prompt,
            followup_user_prompt,
            json_schema_override=followup_schema,
            request_tokens=followup_request_tokens,
        )

    try:
        shell_steps, session_reason = parse_shell_response(
            str(result or ''),
            response_json_repair,
            followup=None if resume_reused_shell_turn else False,
        )
        if session_reason is not None:
            return emit_shell_response(session_reason, reasoning)
    except Exception as exc:
        print(f'ERROR: Failed to parse shell command manifest: {exc}', file=sys.stderr)
        return 1
    shell_response_reasoning = reasoning
    pending_shell_revision_task = shell_revision_task
    while True:
        pending_revision = pending_shell_revision_task is not None
        if pending_revision:
            review_action = 'edit'
            revision_task = pending_shell_revision_task
            pending_shell_revision_task = None
        else:
            review_action, revision_task = review_shell_commands(
                shell_steps,
                accept_noninteractive=resume_reused_shell_turn,
                review_text=services.review_text,
            )
        if review_action == 'edit':
            pending_reused_shell_output = None
            if revision_task is None:
                try:
                    revision_task = services.edit_revision_task(
                        format_shell_commands(shell_steps, include_reasons=False),
                        task,
                    )
                except Exception as exc:
                    print(
                        f'ERROR: Failed to edit shell revision: {exc}',
                        file=sys.stderr,
                    )
                    continue
            if not revision_task and not (
                pending_revision and task_file_prompt is not None
            ):
                continue
            try:
                result, shell_response_reasoning = request_shell_revision(
                    revision_task,
                    shell_steps,
                )
            except Exception as exc:
                services.report_error(exc)
                return 1
            try:
                shell_steps, _ = parse_shell_response(
                    str(result or ''), response_json_repair
                )
            except Exception as exc:
                print(
                    f'ERROR: Failed to parse shell command manifest: {exc}',
                    file=sys.stderr,
                )
                return 1
            continue
        if review_action == 'save':
            return emit_shell_response(
                str(result or ''), shell_response_reasoning
            )
        if review_action != 'accept':
            if services.verbose():
                print('Aborted.', file=sys.stderr)
            return 0
        shell_output_is_new = pending_reused_shell_output is None
        if shell_output_is_new:
            shell_output = execute_shell_commands(
                shell_steps,
                shell_timeout,
                contain=contain,
                shell_networking=shell_networking,
                shell_trace=shell_trace,
                turn_dir=state_turn_path,
                verbose=services.verbose,
            )
        else:
            shell_output = pending_reused_shell_output
            pending_reused_shell_output = None
        append_log(
            f"<shell_execution reused='{str(not shell_output_is_new).lower()}'>\n"
            f"{shell_output}\n"
            "</shell_execution>\n"
        )
        if shell_output_is_new and state_turn_path is not None:
            try:
                write_state_artifact(
                    state_turn_path,
                    "response_shell_output_0",
                    shell_output,
                )
            except Exception as exc:
                print(f"ERROR: Failed to save shell output: {exc}", file=sys.stderr)
                return 1

        if services.verbose():
            print("<shell_execution>", file=sys.stderr)
            print(shell_output, file=sys.stderr)
            print("</shell_execution>", file=sys.stderr)
        if resumed and (
            not resume_reused_shell_turn
            or complete_reused_shell_turn_after_execution
        ):
            return emit_shell_response(
                "Shell command turn completed.", shell_response_reasoning
            )
        try:
            result, followup_reasoning = request_shell_followup(
                shell_output,
                shell_steps,
            )
        except Exception as exc:
            services.report_error(exc)
            return 1
        try:
            next_shell_steps, session_reason = parse_shell_response(
                result, response_json_repair, followup=True
            )
        except Exception as exc:
            print(f"ERROR: Failed to parse shell follow-up response: {exc}", file=sys.stderr)
            return 1
        if session_reason is None:
            shell_steps = next_shell_steps
            continue
        return emit_shell_response(session_reason, followup_reasoning)
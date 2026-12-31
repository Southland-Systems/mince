from __future__ import annotations

import argparse
import dbm
import fnmatch
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from mcecore import (
    API_RETRY_MAX_DELAY_SECONDS,
    APP_DIR,
    CumulativeStats,
    ModelRequestSettings,
    ModelSettings,
    append_session_log,
    build_request_prompts,
    emit_stats,
    estimate_request_tokens,
    format_exception_message,
    format_model_response_log,
    format_response_output,
    join_prompt_sections,
    log_api_request_event,
    next_state_turn_index,
    parse_retry_count,
    pretty_json,
    quote_tag_attribute,
    read_files_list,
    read_prompt_argument,
    state_session_chain,
    validate_session_name,
)

if TYPE_CHECKING:
    from mceagent import AgentBackup


BUILTIN_TREE_CONFIG_PROFILE: dict[str, Any] = {
    "explicit_prompt_cache": "on",
    "prompt_expansion": "on",
}
TreePrompts = tuple[dict[str, str], str | None, str | None]


@dataclass(frozen=True)
class TreeServices:
    build_context_sections: Callable[..., list[tuple[str, str]]]
    record_model_turn: Callable[..., Any]
    is_temporary_error: Callable[[BaseException], bool]
    verbose: Callable[[], bool]


def disable_tree_options(args: argparse.Namespace) -> None:
    disabled_options: dict[str, Any] = {
        "tree_files": None,
        "tree_files_list": None,
        "tree_task": None,
        "tree_task_file": None,
        "tree_system_prompt_file": None,
        "tree_exclude": None,
        "tree_exclude_git": None,
        "tree_include": None,
        "tree_show_only": False,
        "tree_parallel": None,
    }
    for option_name, value in disabled_options.items():
        setattr(args, option_name, value)


def tree_mode_requested(args: argparse.Namespace) -> bool:
    return args.tree_files is not None or args.tree_files_list is not None


def validate_tree_options(args: argparse.Namespace) -> None:
    if tree_mode_requested(args):
        if any(
            value is not None
            for value in (
                args.ask,
                args.ask_file,
                args.task,
                args.task_file,
                args.files,
                args.files_list,
            )
        ):
            raise ValueError(
                "tree mode cannot be combined with regular task, ask, or file options"
            )
        if not args.tree_show_only and args.tree_task is None and args.tree_task_file is None:
            raise ValueError(
                "tree mode requires --tree-task or --tree-task-file"
            )
    elif any(
        value is not None
        for value in (
            args.tree_task,
            args.tree_task_file,
            args.tree_system_prompt_file,
            args.tree_exclude,
            args.tree_include,
            args.tree_exclude_git,
            args.tree_parallel,
        )
    ) or args.tree_show_only:
        raise ValueError(
            "tree options require --tree-files or --tree-files-list"
        )


def validate_tree_mode_options(
    config: dict[str, Any],
    contain: tuple[Path, ...] | None,
) -> None:
    if (
        config["plan"]
        or config["patch"]
        or config["shell"]
        or contain is not None
        or config["shell_networking"]
        or config["shell_trace"]
        or config["agent"]
    ):
        raise ValueError(
            "tree mode cannot be combined with --plan, --patch, --shell, "
            "--contain, --shell-networking, --shell-trace, or --agent"
        )


def read_tree_task(args: argparse.Namespace) -> tuple[str, TreePrompts]:
    if args.tree_show_only:
        return "", ({}, None, None)
    if args.tree_task is not None:
        return read_prompt_argument(args.tree_task), ({}, None, None)
    return "", read_tree_prompt_file(args.tree_task_file)


def read_tree_prompt_file(
    path: Path | list[Path],
) -> TreePrompts:
    prompt_paths = path if isinstance(path, list) else [path]
    lines: list[str] = []
    for prompt_path in prompt_paths:
        try:
            lines.extend(
                prompt_path.read_text(encoding="utf-8").splitlines()
            )
        except Exception as exc:
            raise ValueError(
                f"cannot read tree prompt file {prompt_path} ({exc})"
            ) from exc
    default_key = "__default__"
    prompt_lines: dict[str, list[str]] = {}

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        key, separator, value = raw_line.partition(":")
        extension = key.strip().lower()
        if separator and (extension == "*" or extension.startswith(".")):
            prompt_lines.setdefault(extension, []).append(value.strip())
        else:
            prompt_lines.setdefault(default_key, []).append(line)

    prompts = {
        extension: "\n".join(lines_for_prompt).strip()
        for extension, lines_for_prompt in prompt_lines.items()
    }
    exact_prompts = {
        extension: prompt
        for extension, prompt in prompts.items()
        if extension not in (default_key, "*")
    }
    return exact_prompts, prompts.get("*"), prompts.get(default_key)


def expand_tree_prompt_values(
    prompts: TreePrompts,
    expand_prompt: Callable[[str], str],
) -> TreePrompts:
    exact_prompts, wildcard_prompt, default_prompt = prompts
    return (
        {
            extension: expand_prompt(prompt)
            for extension, prompt in exact_prompts.items()
        },
        (
            expand_prompt(wildcard_prompt)
            if wildcard_prompt is not None
            else None
        ),
        (
            expand_prompt(default_prompt)
            if default_prompt is not None
            else None
        ),
    )


def tree_prompt_for_path(
    path: Path,
    prompts: TreePrompts,
    fallback: str,
) -> str:
    exact_prompts, wildcard_prompt, default_prompt = prompts
    suffixes = path.suffixes
    extension_candidates: list[str] = []
    if suffixes:
        extension_candidates.append("".join(suffixes).lower())
        extension_candidates.extend(suffix.lower() for suffix in reversed(suffixes))

    selected_prompt: str | None = None
    for extension in extension_candidates:
        if extension in exact_prompts:
            selected_prompt = exact_prompts[extension]
            break

    if selected_prompt is None:
        selected_prompt = wildcard_prompt
    if selected_prompt is None:
        selected_prompt = default_prompt
    if selected_prompt is None:
        return fallback
    if default_prompt is not None and selected_prompt != default_prompt:
        return join_prompt_sections(default_prompt, selected_prompt)
    return selected_prompt


def _tree_path_candidates(path: Path, roots: list[Path]) -> set[str]:
    candidates = {path.as_posix(), path.name}
    cwd = Path.cwd().resolve()
    try:
        candidates.add(path.relative_to(cwd).as_posix())
    except ValueError:
        pass

    for root in roots:
        base = root if root.is_dir() else root.parent
        try:
            relative = path.relative_to(base)
        except ValueError:
            continue
        candidates.add(relative.as_posix())
        candidates.add((Path(base.name) / relative).as_posix())
    return candidates


def _tree_pattern_matches(path: Path, patterns: list[str], roots: list[Path]) -> bool:
    candidates = _tree_path_candidates(path, roots)
    for raw_pattern in patterns:
        pattern = raw_pattern.replace("\\", "/")
        for candidate in candidates:
            if fnmatch.fnmatchcase(candidate, pattern):
                return True
            try:
                if Path(candidate).match(pattern):
                    return True
            except Exception:
                continue
    return False


def expand_tree_file_paths(
    input_names: list[str],
    include_patterns: list[str],
    exclude_patterns: list[str],
    exclude_git: bool = True,
) -> tuple[list[Path], list[Path]]:
    roots: list[Path] = []
    candidates: list[Path] = []

    for raw_name in input_names:
        root = Path(raw_name).expanduser().resolve()
        if not root.exists():
            raise ValueError(f"tree input does not exist: {raw_name}")
        roots.append(root)
        if root.is_dir():
            if exclude_git and ".git" in root.parts:
                continue
            for current_root, dir_names, file_names in os.walk(root):
                if exclude_git:
                    dir_names[:] = [
                        name for name in dir_names if name != ".git"
                    ]
                for name in file_names:
                    path = Path(current_root) / name
                    if path.is_file():
                        candidates.append(path)
        elif root.is_file():
            candidates.append(root)
        else:
            raise ValueError(f"tree input is not a file or directory: {raw_name}")

    unique_candidates: dict[Path, None] = {}
    for path in candidates:
        if exclude_git and ".git" in path.parts[:-1]:
            continue
        resolved = path.resolve()
        if resolved in unique_candidates:
            continue
        if exclude_git and ".git" in resolved.parts[:-1]:
            continue
        if exclude_patterns and _tree_pattern_matches(resolved, exclude_patterns, roots):
            continue
        if include_patterns and not _tree_pattern_matches(resolved, include_patterns, roots):
            continue
        unique_candidates[resolved] = None

    return sorted(unique_candidates, key=lambda path: path.as_posix()), roots


def resolve_tree_file_paths(
    args: argparse.Namespace,
) -> tuple[list[Path], list[Path]]:
    input_names = (
        read_files_list(args.tree_files_list)
        if args.tree_files_list
        else list(args.tree_files or [])
    )
    file_paths, roots = expand_tree_file_paths(
        input_names,
        include_patterns=args.tree_include or [],
        exclude_patterns=args.tree_exclude or [],
        exclude_git=(
            args.tree_exclude_git
            if args.tree_exclude_git is not None
            else True
        ),
    )
    if not file_paths:
        raise ValueError("No files matched the tree inputs and filters.")
    return file_paths, roots


def tree_result_relative_path(path: Path, roots: list[Path]) -> Path:
    cwd = Path.cwd().resolve()
    try:
        relative = path.relative_to(cwd)
    except ValueError:
        relative = None
        for root in roots:
            base = root if root.is_dir() else root.parent
            try:
                under_root = path.relative_to(base)
            except ValueError:
                continue
            relative = Path(base.name) / under_root
            break
        if relative is None:
            relative = Path(*path.parts[1:])
    safe_parts = [part for part in relative.parts if part not in ("", ".", "..")]
    if not safe_parts:
        safe_parts = [path.name or "file"]
    return Path(*safe_parts)


def handle_tree_show_only(args: argparse.Namespace) -> int:
    try:
        file_paths, _ = resolve_tree_file_paths(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for file_path in file_paths:
        print(file_path)
    return 0


def handle_tree_view(
    session_name: str,
    *,
    pager: Callable[[str], None],
) -> int:
    try:
        session_name = validate_session_name(session_name)
        path = APP_DIR / "trees" / session_name / f"{session_name}.md"
        if not path.is_file():
            raise ValueError(f"session file does not exist: {path}")
        pager(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(
            f"ERROR: Failed to view tree session: {exc}",
            file=sys.stderr,
        )
        return 1
    return 0


def build_tree_request_prompts(
    *,
    services: TreeServices,
    file_path: Path,
    task: str,
    tree_task_prompts: TreePrompts,
    tree_system_prompts: TreePrompts,
    system_prompt: str,
    linenum_system_prompt: str,
    add_line_numbers: bool,
    max_file_size_kb: int,
    model: str,
    response_format: str,
    json_schema: dict[str, Any] | None,
) -> tuple[str, str, str]:
    context = "\n".join(
        section
        for _, section in services.build_context_sections(
            file_paths=[file_path],
            max_file_size_kb=max_file_size_kb,
            add_line_numbers=add_line_numbers,
            model=model,
        )
    )
    selected_task = tree_prompt_for_path(
        file_path, tree_task_prompts, task
    )
    selected_system_prompt = tree_prompt_for_path(
        file_path, tree_system_prompts, system_prompt
    )
    full_system_prompt, user_prompt = build_request_prompts(
        system_prompt=join_prompt_sections(
            selected_system_prompt,
            linenum_system_prompt if add_line_numbers else "",
        ),
        task=selected_task,
        context=context,
        response_format=response_format,
        json_schema=json_schema,
    )
    return selected_task, full_system_prompt, user_prompt


def run_tree_mode(
    *,
    args: argparse.Namespace,
    services: TreeServices,
    task: str,
    tree_task_prompts: TreePrompts,
    system_prompt: str,
    linenum_system_prompt: str,
    add_line_numbers: bool,
    max_file_size_kb: int,
    token_limit: int,
    model_settings: ModelSettings,
    response_format: str,
    json_schema: dict[str, Any] | None,
    token_cost: tuple[float, float] | None,
    print_reasoning: bool,
    session_stem: str,
    state_session_dir: Path,
    log_enabled: bool,
    log_path: Path | None,
    cumulative_stats: CumulativeStats,
    expand_prompt: Callable[[str], str],
    initial_state_turn: int | None = None,
    agent_backup: AgentBackup | None = None,
    image_urls: tuple[str, ...] = (),
    audio_urls: tuple[str, ...] = (),
) -> int:
    model = model_settings.model
    try:
        file_paths, roots = resolve_tree_file_paths(args)
        tree_parallel = args.tree_parallel if args.tree_parallel is not None else 16
        if tree_parallel < 1:
            raise ValueError("--tree-parallel must be at least 1.")
        tree_task_prompts = expand_tree_prompt_values(
            tree_task_prompts, expand_prompt
        )
        tree_system_prompts = (
            expand_tree_prompt_values(
                read_tree_prompt_file(args.tree_system_prompt_file),
                expand_prompt,
            )
            if args.tree_system_prompt_file
            else ({}, None, None)
        )
        relative_paths: dict[Path, Path] = {}
        used_relative_paths: set[Path] = set()
        for file_path in file_paths:
            relative_path = tree_result_relative_path(file_path, roots)
            if relative_path in used_relative_paths:
                raise ValueError(
                    f"Multiple tree inputs map to the same result path: {relative_path}"
                )
            used_relative_paths.add(relative_path)
            relative_paths[file_path] = relative_path
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.estimate_only:
        tree_request_tokens = 0
        for file_path in file_paths:
            (
                _, estimate_system_prompt, estimate_user_prompt,
            ) = build_tree_request_prompts(
                services=services,
                file_path=file_path,
                task=task,
                tree_task_prompts=tree_task_prompts,
                tree_system_prompts=tree_system_prompts,
                system_prompt=system_prompt,
                linenum_system_prompt=linenum_system_prompt,
                add_line_numbers=add_line_numbers,
                max_file_size_kb=max_file_size_kb,
                model=model,
                response_format=response_format,
                json_schema=json_schema,
            )
            tree_request_tokens += estimate_request_tokens(
                model=model,
                system_prompt=estimate_system_prompt,
                user_prompt=estimate_user_prompt,
            )
        print(tree_request_tokens)
        return 0

    tree_session_dir = APP_DIR / "trees" / session_stem
    combined_tree_path = tree_session_dir / f"{session_stem}.md"
    try:
        tree_session_dir.mkdir(parents=True, exist_ok=True)
        state_session_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        print(f"ERROR: Failed to create tree output/state directory {tree_session_dir}: {exc}", file=sys.stderr)
        return 1

    retry = max(1, parse_retry_count(model_settings.retry))
    log_lock = threading.Lock()
    db_lock = threading.Lock()
    state_turn_lock = threading.Lock()
    next_state_turn = (
        next_state_turn_index(state_session_dir)
        if initial_state_turn is None
        else initial_state_turn
    )

    def append_tree_log(text: str) -> None:
        with log_lock:
            append_session_log(log_path, text, log_enabled)

    def save_tree_state_turn(
        request: Any,
        task: str,
        response_obj: Any,
        response: str,
        error: str | None,
    ) -> None:
        nonlocal next_state_turn
        with state_turn_lock:
            turn = next_state_turn
            next_state_turn += 1
            request.start_state(state_session_dir, turn, task, file_paths)
            if error is not None:
                request.record_error(error)
                return
            try:
                request.complete(response_obj, response)
            except Exception as exc:
                request.record_error(exc)
                raise

    state_db_path = str(tree_session_dir / f"{session_stem}.dbm")
    rel_to_path = {
        relative_paths[path].as_posix(): path
        for path in file_paths
    }
    try:
        with db_lock, dbm.open(state_db_path, "c") as state_db:
            for source_dir, _ in state_session_chain(state_session_dir)[1:]:
                source_tree_dir = APP_DIR / "trees" / source_dir.name
                source_db_path = str(
                    source_tree_dir / f"{source_dir.name}.dbm"
                )
                if not dbm.whichdb(source_db_path):
                    continue
                with dbm.open(source_db_path, "r") as source_db:
                    for rel in rel_to_path:
                        key = rel.encode("utf-8")
                        if key in state_db or key not in source_db:
                            continue
                        status = source_db[key]
                        source_output_path = source_tree_dir / rel
                        if source_output_path.is_file():
                            output_path = tree_session_dir / rel
                            output_path.parent.mkdir(
                                parents=True, exist_ok=True
                            )
                            shutil.copyfile(
                                source_output_path, output_path
                            )
                        elif status.startswith(b"complete"):
                            status = b"pending"
                        state_db[key] = status
            for rel in rel_to_path:
                key = rel.encode("utf-8")
                if key not in state_db:
                    state_db[key] = b"pending"
            for key in list(state_db.keys()):
                try:
                    val = state_db[key].decode("utf-8", errors="replace")
                    if val.startswith(("perm", "temp_error_exhausted")):
                        state_db[key] = b"pending"
                except Exception:
                    pass
    except Exception as exc:
        print(f"ERROR: Failed to open tree state db {state_db_path}: {exc}", file=sys.stderr)
        return 1

    def get_statuses() -> dict[str, str]:
        statuses: dict[str, str] = {}
        with db_lock, dbm.open(state_db_path, "c") as state_db:
            for rel in rel_to_path:
                key = rel.encode("utf-8")
                status = "pending"
                if key in state_db:
                    try:
                        status = state_db[key].decode("utf-8", errors="replace")
                    except Exception:
                        pass
                statuses[rel] = status
        return statuses

    def set_status(rel: str, status: str) -> None:
        with db_lock, dbm.open(state_db_path, "c") as state_db:
            state_db[rel.encode("utf-8")] = status.encode("utf-8")

    failed_retries: dict[str, int] = {}

    def schedule_tree_retry(rel: str, error_text: str) -> bool:
        failed_retries[rel] = failed_retries.get(rel, 0) + 1
        failed_attempt = failed_retries[rel]
        failure_message = (
            f"ERROR: Tree file {rel} failed "
            f"(attempt {failed_attempt}/{retry}): {error_text}"
        )
        print(failure_message, file=sys.stderr)
        log_api_request_event(append_tree_log, failure_message)
        if failed_attempt >= retry:
            set_status(rel, f"temp_error_exhausted:{error_text}")
            return False
        return True

    def process_file(file_path: Path) -> dict[str, Any]:
        relative_path = relative_paths[file_path]
        rel_str = relative_path.as_posix()
        output_path = tree_session_dir / relative_path
        result = ""
        reasoning = ""
        response_obj: Any = None
        error_text: str | None = None
        error_type: str = "none"
        selected_task = task

        def append_file_log(text: str) -> None:
            append_tree_log(
                f"<tree_file path={quote_tag_attribute(file_path)}>\n"
                f"{text}</tree_file>\n"
            )

        def log_response(text: str, response_reasoning: str) -> None:
            nonlocal reasoning
            reasoning = response_reasoning
            append_file_log(format_model_response_log(text, response_reasoning))

        request = services.record_model_turn(
            ModelRequestSettings(model_settings, token_limit, token_cost),
            cumulative_stats,
            append_file_log,
            prefix=f"request_type=tree tree_file={quote_tag_attribute(file_path)}",
        )
        if agent_backup is not None:
            with state_turn_lock:
                agent_backup.run_if_due()
        with request.record():
            try:
                (
                    selected_task, full_system_prompt, user_prompt,
                ) = build_tree_request_prompts(
                    services=services,
                    file_path=file_path,
                    task=task,
                    tree_task_prompts=tree_task_prompts,
                    tree_system_prompts=tree_system_prompts,
                    system_prompt=system_prompt,
                    linenum_system_prompt=linenum_system_prompt,
                    add_line_numbers=add_line_numbers,
                    max_file_size_kb=max_file_size_kb,
                    model=model,
                    response_format=response_format,
                    json_schema=json_schema,
                )
                request.prepare(full_system_prompt, user_prompt)
                request.check_token_limit()
                request.log_request()
                response_obj, result = request.call(
                    image_urls=image_urls,
                    audio_urls=audio_urls,
                    response_format=response_format,
                    json_schema=json_schema,
                    retry=0,
                    report_errors=False,
                    response_logger=log_response,
                )
                if not result.strip():
                    error_text = "LLM returned an empty response"
                    error_type = "temp"
                if response_format in ("json", "schema") and result.strip():
                    try:
                        result = pretty_json(
                            result, model_settings.response_json_repair
                        )
                    except (ValueError, TypeError) as exc:
                        error_text = f"Failed to parse JSON response: {exc}"
                        error_type = "temp"
            except BaseException as exc:
                error_text = format_exception_message(exc, include_type=True)
                error_type = "temp" if services.is_temporary_error(exc) else "perm"
        statsline = request.response_stats
        stored_result = result
        if not stored_result:
            stored_result = f"ERROR: {error_text}" if error_text else ""
        stored_result = format_response_output(stored_result, reasoning, print_reasoning)
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(stored_result, encoding="utf-8")
        except Exception as exc:
            if error_text is None:
                error_text = format_exception_message(exc, include_type=True)
            error_type = "perm"
        save_tree_state_turn(
            request=request,
            task=selected_task,
            response_obj=response_obj,
            response=result,
            error=(
                f"{file_path}: {error_text}"
                if error_text is not None
                else None
            ),
        )
        success = error_text is None
        statsline += f" status={'ok' if success else 'error'}"
        if error_text:
            append_file_log(f"<error>{error_text}</error>\n")
        emit_stats(statsline, append_file_log, verbose=services.verbose())
        timestamp = int(time.time())
        append_file_log(
            f"<end_time>{time.ctime(timestamp)} [{timestamp}]</end_time>\n"
        )
        if success:
            set_status(rel_str, "complete")
            error_type = "none"
        else:
            if error_type == "none":
                error_type = "perm"
            set_status(rel_str, f"{error_type}_error:{error_text or 'unknown'}")
        return {
            "success": success,
            "error_type": error_type,
            "error": error_text,
        }

    backoff = 5
    concurrency = max(1, tree_parallel)
    while True:
        pending = [
            (rel, rel_to_path[rel])
            for rel, status in get_statuses().items()
            if not status.startswith(
                ("complete", "perm_error", "temp_error_exhausted")
            )
        ]
        if not pending:
            break
        workers = min(concurrency, len(pending))
        if workers < 1:
            workers = 1
        temp_errors_this_round = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_rel: dict = {}
                for rel, fp in pending:
                    fut = executor.submit(process_file, fp)
                    future_to_rel[fut] = rel
                for future in as_completed(future_to_rel):
                    rel = future_to_rel[future]
                    try:
                        record = future.result()
                        if record.get("success"):
                            failed_retry_count = failed_retries.pop(rel, 0)
                            if failed_retry_count:
                                reset_message = (
                                    f"INFO: Tree file {rel} succeeded after "
                                    f"{failed_retry_count} "
                                    f"{'retry' if failed_retry_count == 1 else 'retries'}; "
                                    "retry counter reset."
                                )
                                log_api_request_event(
                                    append_tree_log, reset_message
                                )
                        elif record.get("error_type") == "temp":
                            if schedule_tree_retry(
                                rel,
                                str(record.get("error") or "unknown error"),
                            ):
                                temp_errors_this_round += 1
                        else:
                            failure_message = (
                                f"ERROR: Tree file {rel} failed: "
                                f"{record.get('error') or 'unknown error'}"
                            )
                            print(failure_message, file=sys.stderr)
                            log_api_request_event(
                                append_tree_log, failure_message
                            )
                    except BaseException as exc:
                        error_text = format_exception_message(exc, include_type=True)
                        set_status(rel, f"temp_error:{error_text}")
                        if schedule_tree_retry(rel, error_text):
                            temp_errors_this_round += 1
        except Exception as exc:
            print(f"ERROR: Failed to run tree workers: {exc}", file=sys.stderr)
            temp_errors_this_round += 1
        if temp_errors_this_round > 0:
            concurrency = max(1, concurrency // 2)
            backoff = min(backoff * 2, API_RETRY_MAX_DELAY_SECONDS)
            time.sleep(backoff)
        else:
            concurrency = min(tree_parallel, concurrency + 1)
            backoff = 1
    all_complete = all(
        status.startswith("complete")
        for status in get_statuses().values()
    )
    combined_parts: list[str] = []
    for rel in sorted(rel_to_path.keys()):
        out_path = tree_session_dir / rel
        try:
            res = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
        except Exception:
            res = f"ERROR: cannot read {out_path}"
        combined_parts.append(
            f"------------------------------------------------------------------------\n"
            f"# **{rel}**\n"
            f"------------------------------------------------------------------------\n"
            f"\n{res.rstrip()}\n\n"
        )
    try:
        combined_tree_path.parent.mkdir(parents=True, exist_ok=True)
        combined_tree_path.write_text("\n".join(combined_parts), encoding="utf-8")
    except Exception as exc:
        print(f"ERROR: Failed to write combined tree result {combined_tree_path}: {exc}", file=sys.stderr)
        return 1
    if services.verbose():
        print(
            f"tree_output_file={combined_tree_path} "
            f"tree_output_directory={tree_session_dir}",
            file=sys.stderr,
        )
    return 0 if all_complete else 1
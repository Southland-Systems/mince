from __future__ import annotations

import difflib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from mcecore import (
    append_suffix_to_path,
    coerce_bool,
    join_prompt_sections,
    read_json_document,
    read_text_preserving_line_endings,
    resolve_optional_string_setting,
    validate_storage_name,
)


DEFAULT_PATCH_SYSTEM_PROMPT = "Generate a text block based patch using the provided JSON Schema named `line_replace_manifest` for one or more text files. Ensure file patches are grouped together."
DEFAULT_PATCH_SUFFIX = ".mcepatched"
PATCH_BRANCH_PREFIX = 'mce'
PATCH_BRANCH_DEFAULT_NAME = f'{PATCH_BRANCH_PREFIX}branch'

PATCH_MANIFEST_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "name": "line_replace_manifest",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "files": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "document": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "path": {"type": "string", "minLength": 1},
                                "encoding": {"type": "string", "enum": ["utf-8"]},
                                "line_ending": {"type": "string", "enum": ["lf", "crlf"]},
                            },
                            "required": ["path", "encoding", "line_ending"],
                        },
                        "patches": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "patch_id": {"type": "string", "minLength": 1},
                                    "block_id": {"type": "string", "minLength": 1},
                                    "start_line": {"type": "integer", "minimum": 1},
                                    "end_line": {"type": "integer", "minimum": 1},
                                    "content_line_array": {
                                        "type": "array",
                                        "minItems": 0,
                                        "items": {"type": "string"},
                                    },
                                    "summary_message": {"type": "string", "minLength": 1},
                                },
                                "required": [
                                    "patch_id",
                                    "block_id",
                                    "start_line",
                                    "end_line",
                                    "content_line_array",
                                    "summary_message",
                                ],
                            },
                        },
                    },
                    "required": ["document", "patches"],
                },
            },
            "commit_message": { "type": "string", "minLength": 1},
        },
        "required": ["files", "commit_message"],
    },
}

PATCH_STATE_TURN_ARTIFACTS = (
    "response_schema_patch",
    "response_diff_patch",
    "response_schema_patch_applied",
)
PATCH_STATE_INDEXED_TURN_ARTIFACT_PATTERNS: dict[str, str] = {
    "response_schema_patch": r"response_schema_patch_[0-9]+",
    "response_diff_patch": r"response_diff_patch_[0-9]+",
    "response_schema_patch_applied": r"response_schema_patch_applied_[0-9]+",
}


def git_repository_root(cwd: Path | None = None) -> Path:
    completed = run_git_command(
        cwd or Path.cwd(),
        ['rev-parse', '--show-toplevel'],
        check=False,
    )
    output = completed.stdout.strip()
    if completed.returncode != 0 or not output:
        raise ValueError('not inside a git worktree')
    return Path(output).resolve()


def run_git_command(
    repo_root: Path,
    arguments: list[str],
    input_text: str | None = None,
    check: bool = True,
 ) -> Any:
    try:
        completed = subprocess.run(
            ['git', *arguments],
            cwd=repo_root,
            input=input_text,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ValueError('git executable was not found') from exc
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        if not detail:
            detail = f'exit status {completed.returncode}'
        command = 'git ' + ' '.join(arguments)
        raise ValueError(f'{command} failed: {detail}')
    return completed


def validate_git_branch_name(repo_root: Path, branch_name: str) -> str:
    branch_name = branch_name.strip()
    if not branch_name:
        raise ValueError('git branch name cannot be empty')
    if branch_name in ('.', '..', 'HEAD') or branch_name.startswith('-'):
        raise ValueError(f'invalid git branch name: {branch_name}')
    check = run_git_command(
        repo_root,
        ['check-ref-format', f'refs/heads/{branch_name}'],
        check=False,
    )
    if check.returncode != 0:
        detail = (check.stderr or check.stdout).strip()
        raise ValueError(
            f'invalid git branch name {branch_name!r}'
            + (f': {detail}' if detail else '')
        )
    return branch_name


def resolve_patch_branch_name(branch_argument: str | None) -> str:
    branch_name = str(branch_argument or '').strip()
    if not branch_name:
        return PATCH_BRANCH_DEFAULT_NAME
    if not branch_name.startswith(PATCH_BRANCH_PREFIX):
        branch_name = f'{PATCH_BRANCH_PREFIX}{branch_name}'
    return branch_name


def prepare_patch_worktree(
    repo_root: Path,
    branch_name: str | None = None,
) -> None:
    status = run_git_command(
        repo_root,
        ['status', '--porcelain=v1', '--untracked-files=no'],
    ).stdout.strip()
    if not status:
        return
    if branch_name is None:
        raise ValueError(
            'git worktree must be clean before using a patch branch; '
            'commit or stash existing changes first'
        )
    run_git_command(
        repo_root,
        ['commit', '-a', '-m', f'Uncommitted {branch_name} changes.'],
    )


def git_branch_exists(repo_root: Path, branch_name: str) -> bool:
    result = run_git_command(
        repo_root,
        ['show-ref', '--verify', '--quiet', f'refs/heads/{branch_name}'],
        check=False,
    )
    if result.returncode not in (0, 1):
        detail = (result.stderr or result.stdout).strip()
        raise ValueError(f'git show-ref failed: {detail}')
    return result.returncode == 0


def git_current_branch(repo_root: Path) -> str | None:
    result = run_git_command(
        repo_root,
        ['symbolic-ref', '--quiet', '--short', 'HEAD'],
        check=False,
    )
    if result.returncode != 0:
        return None
    branch_name = result.stdout.strip()
    return branch_name or None


def git_relative_path(repo_root: Path, path: Path) -> str:
    resolved_path = path.resolve()
    try:
        relative_path = resolved_path.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(
            f'patch path is outside the git repository: {path}'
        ) from exc
    if not relative_path.parts or '.git' in relative_path.parts:
        raise ValueError(f'patch path is not a worktree file: {path}')
    return relative_path.as_posix()


def prepare_patch_branch(
    repo_root: Path,
    branch_name: str,
    paths: Iterable[Path] = (),
) -> None:
    branch_name = validate_git_branch_name(repo_root, branch_name)
    for path in dict.fromkeys(paths):
        git_relative_path(repo_root, path)
    branch_exists = git_branch_exists(repo_root, branch_name)
    if branch_exists and git_current_branch(repo_root) == branch_name:
        prepare_patch_worktree(repo_root, branch_name)
        return
    prepare_patch_worktree(repo_root)
    run_git_command(
        repo_root,
        ['switch', '--' if branch_exists else '--create', branch_name],
    )


def git_commit_patch(
    repo_root: Path,
    paths: list[Path],
    commit_message: str,
 ) -> None:
    if not commit_message.strip():
        raise ValueError('patch commit message cannot be empty')
    relative_paths = list(dict.fromkeys(
        git_relative_path(repo_root, path) for path in paths
    ))
    if not relative_paths:
        raise ValueError('patch did not contain any files to commit')
    run_git_command(repo_root, ['add', '--', *relative_paths])
    staged = run_git_command(
        repo_root,
        ['diff', '--cached', '--name-only'],
    ).stdout.strip()
    if not staged:
        raise ValueError(
            'git did not stage any patch files; the files may be ignored'
        )
    run_git_command(
        repo_root,
        ['commit', '--file=-'],
        input_text=commit_message.rstrip() + chr(10),
    )


def handle_patch_branch_action(
    branch_name: str | None,
    commit_message: str | None = None,
    *,
    repo_root: Path | None = None,
) -> int:
    merge = commit_message is not None
    action = 'merge' if merge else 'remove'
    try:
        repo_root = repo_root or git_repository_root()
        branch_name = validate_git_branch_name(
            repo_root, resolve_patch_branch_name(branch_name)
        )
        if not git_branch_exists(repo_root, branch_name):
            raise ValueError(f'git branch does not exist: {branch_name}')
        current_branch = git_current_branch(repo_root)
        if merge and current_branch is None:
            raise ValueError('patch merge requires a checked-out branch')
        if current_branch == branch_name:
            prepare_patch_worktree(
                repo_root, branch_name if merge else None
            )
            run_git_command(repo_root, ['switch', '-'])
            current_branch = git_current_branch(repo_root)
            if merge and current_branch is None:
                raise ValueError(
                    'git switch - did not leave a checked-out branch'
                )
            if current_branch == branch_name:
                raise ValueError(
                    'git switch - did not switch away from patch branch'
                )
        elif merge:
            prepare_patch_worktree(repo_root)
        if commit_message is not None:
            run_git_command(repo_root, ['merge', '--squash', branch_name])
            staged_result = run_git_command(
                repo_root,
                ['diff', '--cached', '--quiet'],
                check=False,
            )
            if staged_result.returncode == 0:
                raise ValueError(
                    'squash merge produced no changes; the patch branch was not deleted'
                )
            if staged_result.returncode != 1:
                detail = (staged_result.stderr or staged_result.stdout).strip()
                raise ValueError(f'could not inspect squash merge: {detail}')
            run_git_command(
                repo_root,
                ['commit', '--file=-'],
                input_text=commit_message.rstrip() + chr(10),
            )
        run_git_command(
            repo_root,
            ['branch', '-D', '--', branch_name],
        )
    except (OSError, ValueError) as exc:
        print(f'ERROR: Failed to {action} patch branch: {exc}', file=sys.stderr)
        return 1
    status = 'merged' if merge else 'removed'
    print(f'patch_branch_{status}={branch_name}')
    return 0


def generate_unified_diff(
    original: str,
    updated: str,
    path: str,
    original_exists: bool = True,
) -> str:
    original_lines = original.splitlines(keepends=True)
    updated_lines = updated.splitlines(keepends=True)

    fromfile = path if original_exists else "/dev/null"
    tofile = path

    diff_lines = list(
        difflib.unified_diff(
            original_lines,
            updated_lines,
            fromfile=fromfile,
            tofile=tofile,
        )
    )
    if not diff_lines:
        return ""
    return "".join(diff_lines) + "\n"


def detect_line_ending(text: str) -> str:
    endings = re.findall(r"\r\n|\r|\n", text)
    if not endings or all(ending == "\n" for ending in endings):
        return "lf"
    if all(ending == "\r\n" for ending in endings):
        return "crlf"
    return "mixed"


def write_text_preserving_line_endings(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        file.write(text)


def normalize_patch_ranges(
    patches: list[dict[str, Any]],
    total_lines: int | None = None,
) -> list[dict[str, Any]]:
    for index, patch in enumerate(patches, start=1):
        if not isinstance(patch, dict):
            raise ValueError(f"patch {index}: patch must be an object")
        patch_id = patch.get("patch_id")
        if not isinstance(patch_id, str) or not patch_id:
            raise ValueError(
                f"patch {index}: patch_id must be a non-empty string"
            )
        for name in ("block_id", "summary_message"):
            value = patch.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{patch_id}: {name} must be a non-empty string")
        start_line = patch.get("start_line")
        end_line = patch.get("end_line")
        if isinstance(start_line, bool) or not isinstance(start_line, int):
            raise ValueError(f"{patch_id}: start_line must be an integer")
        if isinstance(end_line, bool) or not isinstance(end_line, int):
            raise ValueError(f"{patch_id}: end_line must be an integer")
        if start_line < 1:
            raise ValueError(f'{patch_id}: start_line must be >= 1')
        if end_line < 1:
            raise ValueError(f'{patch_id}: end_line must be >= 1')
        if start_line > end_line:
            raise ValueError(f'{patch_id}: start_line cannot be greater than end_line')
        if total_lines == 0 and start_line != 1:
            raise ValueError(
                f'{patch_id}: empty documents only support line 1 insertion'
            )
        content_lines = patch.get("content_line_array")
        if not isinstance(content_lines, list) or any(
            not isinstance(line, str) for line in content_lines
        ):
            raise ValueError(
                f"{patch_id}: content_line_array must be an array of strings"
            )

    merged: list[dict[str, Any]] = []
    for patch in sorted(
        patches,
        key=lambda patch: (patch["start_line"], patch["end_line"]),
    ):
        if not merged or patch["start_line"] > merged[-1]["end_line"]:
            merged.append(patch)
            continue
        previous = merged[-1]
        if patch["start_line"] != previous["end_line"]:
            raise ValueError(
                'Overlapping or nested blocks detected: '
                f"{previous['patch_id']} [{previous['start_line']}, {previous['end_line']}] "
                f"and {patch['patch_id']} [{patch['start_line']}, {patch['end_line']}]"
            )
        merged[-1] = {
            **previous,
            "end_line": patch["end_line"],
            "content_line_array": (
                previous["content_line_array"] + patch["content_line_array"]
            ),
            "summary_message": join_prompt_sections(
                previous["summary_message"], patch["summary_message"]
            ),
        }
    return merged


def apply_combined_patch_manifest(
    original_texts: dict[str, str],
    manifest: dict[str, Any],
) -> dict[str, str]:
    updated_texts: dict[str, str] = {}

    for path, file_entry in patch_manifest_documents(manifest):
        path_text = str(path)
        if path_text not in original_texts and path.exists():
            raise ValueError(f"patch document original was not loaded: {path}")
        original = original_texts.get(path_text, "")
        updated = apply_file_patch_manifest(original, file_entry)
        updated_texts[path_text] = updated

    for path, text in original_texts.items():
        if path not in updated_texts:
            updated_texts[path] = text

    return updated_texts


def patch_document_line_ending(document: Any) -> str:
    if not isinstance(document, dict):
        raise ValueError("patch document metadata must be an object")
    if document.get("encoding") != "utf-8":
        raise ValueError("patch document encoding must be utf-8")
    line_ending = document.get("line_ending")
    if line_ending not in ("lf", "crlf"):
        raise ValueError("patch document line_ending must be lf or crlf")
    return line_ending


def apply_file_patch_manifest(original_text: str, file_manifest: dict[str, Any]) -> str:
    patches = file_manifest.get("patches")
    if patches is None:
        return original_text
    if not isinstance(patches, list):
        raise ValueError("patch document patches must be an array")
    if not patches:
        return original_text

    line_ending = patch_document_line_ending(file_manifest.get("document"))
    eol = "\r\n" if line_ending == "crlf" else "\n"

    lines = original_text.splitlines(keepends=False)
    total_lines = len(lines)
    if original_text:
        detected_line_ending = detect_line_ending(original_text)
        if detected_line_ending == "mixed":
            raise ValueError(
                "patch document uses mixed line endings, which are unsupported"
            )
        if detected_line_ending != line_ending:
            raise ValueError(
                "patch document line ending does not match source: "
                f"expected {detected_line_ending}, got {line_ending}"
            )

    patches = normalize_patch_ranges(patches, total_lines)
    file_manifest["patches"] = patches

    for patch in reversed(patches):
        start_line = patch["start_line"]
        end_line = patch["end_line"]
        lines[start_line - 1 : end_line] = patch["content_line_array"]
    result = eol.join(lines)
    if lines and original_text.endswith(eol):
        result += eol
    return result


def normalize_patch_manifest(
    manifest: Any,
    *,
    require_files: bool = False,
    require_commit_message: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("patch manifest must contain a JSON object")
    require_files = require_files or strict
    require_commit_message = require_commit_message or strict
    files = manifest.get("files", [])
    if not isinstance(files, list) or require_files and not files:
        requirement = "a non-empty files array" if require_files else "a files array"
        raise ValueError(f"patch manifest must contain {requirement}")
    if require_commit_message:
        commit_message = manifest.get("commit_message")
        if not isinstance(commit_message, str) or not commit_message.strip():
            raise ValueError("patch manifest commit_message cannot be empty")
    for index, file_entry in enumerate(files, start=1):
        label = f"patch files entry {index}"
        if not isinstance(file_entry, dict):
            raise ValueError(f"{label} must be an object")
        if strict and set(file_entry) != {"document", "patches"}:
            raise ValueError(f"{label} requires document and patches")
        document = file_entry.get("document")
        if not isinstance(document, dict) or (
            strict
            and set(document) != {"path", "encoding", "line_ending"}
        ):
            raise ValueError(f"{label} requires document metadata")
        path = document.get("path")
        if not isinstance(path, str) or not path.strip() or "\x00" in path:
            raise ValueError(f"{label} document requires a path")
        patches = file_entry.get("patches")
        if patches is None and not strict:
            continue
        if not isinstance(patches, list) or strict and not patches:
            requirement = (
                "a non-empty patches array" if strict else "a patches array"
            )
            raise ValueError(f"{label} requires {requirement}")
        if not patches:
            continue
        patch_document_line_ending(document)
        file_entry["patches"] = normalize_patch_ranges(patches)
    return manifest


def patch_manifest_documents(
    manifest: dict[str, Any],
) -> list[tuple[Path, dict[str, Any]]]:
    documents: list[tuple[Path, dict[str, Any]]] = []
    seen_paths: set[Path] = set()
    for file_entry in manifest.get("files", []):
        path = Path(str(file_entry["document"]["path"])).expanduser().resolve()
        if path in seen_paths:
            raise ValueError(f"patch contains duplicate document path: {path}")
        seen_paths.add(path)
        documents.append((path, file_entry))
    return documents


def resolve_patch_suffix(
    config: dict[str, Any],
    patch_suffix_argument: str | None,
 ) -> tuple[str, bool]:
    configured_suffix = str(
        config.get('patch_suffix', DEFAULT_PATCH_SUFFIX) or ''
    ).strip()
    if patch_suffix_argument is not None:
        return patch_suffix_argument, True
    if configured_suffix and configured_suffix.lower() != 'off':
        return configured_suffix, configured_suffix != DEFAULT_PATCH_SUFFIX
    return DEFAULT_PATCH_SUFFIX, False


def build_patch_changes(
    original_texts: dict[str, str],
    manifest: dict[str, Any] | list[dict[str, Any]],
 ) -> tuple[dict[str, str], str, list[tuple[str, str]]]:
    manifests = manifest if isinstance(manifest, list) else [manifest]
    for manifest in manifests:
        normalize_patch_manifest(manifest)
        original_texts = load_patch_original_texts(manifest, original_texts)
    updated_texts = original_texts
    for manifest in manifests:
        updated_texts = apply_combined_patch_manifest(
            updated_texts,
            manifest,
        )
    diffs: list[str] = []
    changed_items: list[tuple[str, str]] = []
    for path, updated_text in updated_texts.items():
        original_text = original_texts.get(path, "")
        if path in original_texts and updated_text == original_text:
            continue
        changed_items.append((path, updated_text))
        diff = generate_unified_diff(
            original_text,
            updated_text,
            path,
            original_exists=path in original_texts,
        )
        if diff:
            diffs.append(diff)
    return updated_texts, "\n".join(diffs), changed_items


def load_patch_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"patch JSON file does not exist: {path}")
    return normalize_patch_manifest(
        read_json_document(path, "patch JSON file"),
        require_files=True,
        require_commit_message=True,
    )


def load_patch_original_texts(
    manifest: dict[str, Any],
    original_texts: dict[str, str] | None = None,
 ) -> dict[str, str]:
    original_texts = {} if original_texts is None else original_texts.copy()
    for path, _ in patch_manifest_documents(manifest):
        path_text = str(path)
        if path_text in original_texts or not path.exists():
            continue
        if not path.is_file():
            raise ValueError(f"patch document path is not a file: {path}")
        try:
            original_texts[path_text] = read_text_preserving_line_endings(path)
        except Exception as exc:
            raise ValueError(f"cannot read patch document {path} ({exc})") from exc
    return original_texts


def write_patch_files(
    changed_items: list[tuple[str, str]],
    target_paths: list[Path],
    created_paths: list[str] | None = None,
    *,
    verbose: bool = True,
) -> list[str]:
    if len(changed_items) != len(target_paths):
        raise ValueError(
            "patch changed items and target paths must have equal lengths"
        )
    written_paths: list[str] = []
    for (_, updated_text), target_path in zip(changed_items, target_paths):
        original_exists = target_path.exists()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        write_text_preserving_line_endings(target_path, updated_text)
        written_paths.append(str(target_path))
        if created_paths is not None and not original_exists:
            created_paths.append(str(target_path))
        if verbose:
            print(f"patch_file_written={target_path}")
    return written_paths


def write_patch_changes(
    changed_items: list[tuple[str, str]],
    all_paths: list[Path],
    patch_review: bool,
    patch_suffix: str,
    suffix_provided: bool,
    patch_branch_setting: str | None,
    patch_commit_message: str,
    created_paths: list[str] | None = None,
    *,
    verbose: bool = True,
) -> list[str]:
    target_paths = [Path(path_text) for path_text, _ in changed_items]
    if patch_branch_setting is not None:
        branch_name = resolve_patch_branch_name(patch_branch_setting)
        repo_root = git_repository_root()
        if git_current_branch(repo_root) is None:
            raise ValueError("patch branch mode requires a checked-out branch")
        prepare_patch_branch(
            repo_root, branch_name, (*all_paths, *target_paths)
        )
        written_paths = write_patch_files(
            changed_items, target_paths, created_paths, verbose=verbose
        )
        git_commit_patch(
            repo_root,
            target_paths,
            patch_commit_message,
        )
        if verbose:
            print(f"patch_branch={branch_name}")
        return written_paths

    if not patch_review or suffix_provided:
        target_paths = [
            append_suffix_to_path(path, patch_suffix)
            for path in target_paths
        ]
    return write_patch_files(
        changed_items, target_paths, created_paths, verbose=verbose
    )


def format_patch_manifest(manifest: dict[str, Any]) -> str:
    file_blocks: list[str] = []
    for file_index, file_entry in enumerate(manifest["files"], start=1):
        document = file_entry["document"]
        patch_blocks: list[str] = []
        for patch_index, patch in enumerate(
            file_entry["patches"],
            start=1,
        ):
            patch_blocks.append(
                f"  Change {patch_index}: lines {patch['start_line']}-"
                f"{patch['end_line']}\n"
                f"    Summary: {patch['summary_message']}"
            )
        file_blocks.append(
            f"[{file_index}] {document['path']}\n"
            + "\n".join(patch_blocks)
        )
    return (
        f"Patch summary: {manifest['commit_message']}\n\n"
        + "\n\n".join(file_blocks)
    )


def format_patch_context(response: str, task: str | None = None) -> str:
    task_block = (
        f"<json_patch_task>\n{task}\n</json_patch_task>\n"
        if task is not None
        else ""
    )
    return f"{task_block}<json_patch>\n{response}\n</json_patch>"


@dataclass(frozen=True)
class PatchTurn:
    task: str
    response: str
    reasoning_items: tuple[dict[str, Any], ...] = ()
    turn_dir: Path | None = None


@dataclass(frozen=True)
class PatchToolResult:
    output: str
    revision_instruction: str | None = None
    created_paths: tuple[str, ...] = ()


@dataclass
class PatchSession:
    branch_setting: str | None = None
    original_texts: dict[str, str] = field(default_factory=dict)
    branch_name: str | None = None
    repo_root: Path | None = None
    original_branch: str | None = None

    def prepare_branch(self, paths: Iterable[Path] = ()) -> None:
        if self.branch_setting is None:
            return
        self.branch_name = resolve_patch_branch_name(self.branch_setting)
        self.repo_root = git_repository_root()
        self.original_branch = git_current_branch(self.repo_root)
        if self.original_branch is None:
            raise ValueError('patch branch mode requires a checked-out branch')
        prepare_patch_branch(self.repo_root, self.branch_name, paths)

    def restore_branch(self) -> None:
        if (
            self.branch_setting is None
            or self.repo_root is None
            or self.original_branch is None
        ):
            return
        if git_current_branch(self.repo_root) != self.original_branch:
            run_git_command(
                self.repo_root,
                ['switch', '--', self.original_branch],
            )

    def load_originals(self, paths: Iterable[Path]) -> None:
        for path in paths:
            try:
                self.original_texts[str(path)] = read_text_preserving_line_endings(path)
            except Exception as exc:
                raise ValueError(f"Could not read '{path}': {exc}") from exc

    def build_changes(
        self,
        manifest: Any,
    ) -> tuple[dict[str, str], str, list[tuple[str, str]]]:
        manifest = normalize_patch_manifest(
            manifest, require_commit_message=self.branch_setting is not None
        )
        if self.branch_setting is not None:
            if self.repo_root is None or self.branch_name is None:
                raise ValueError("patch branch was not prepared")
            for path, _ in patch_manifest_documents(manifest):
                if str(path) in self.original_texts:
                    continue
                relative_path = git_relative_path(self.repo_root, path)
                branch_path = run_git_command(
                    self.repo_root,
                    [
                        "ls-tree", "--name-only", "-z",
                        self.branch_name, "--", relative_path,
                    ],
                ).stdout
                if path.exists() or branch_path:
                    raise ValueError(
                        "existing patch branch targets must be included "
                        f"in file context: {path}"
                    )
        return build_patch_changes(self.original_texts, manifest)


@dataclass
class PatchManager:
    state_dir: Path
    turn_directories: Callable[[Path], list[tuple[int, Path]]]
    artifact_paths: Callable[[Path, str], list[Path]]
    completed_turn: Callable[..., Path]
    load_turn_artifacts: Callable[..., tuple[Path, dict[str, str]]]
    write_artifact: Callable[[Path, str, str], None]
    review_text: Callable[..., tuple[str, str | None]]
    process_review_input: Callable[..., str | None]
    edit_revision_task: Callable[[str, str], str]
    verbose: Callable[[], bool]
    noninteractive: Callable[[], bool]

    def load_reused_turn(
        self,
        state_session_dir: Path,
        turn: int | None = None,
    ) -> PatchTurn:
        turn_dir, artifacts = self.load_turn_artifacts(
            state_session_dir,
            turn,
            ("request_task", "response"),
            "completed patch turn has no request_task or response",
        )
        return PatchTurn(
            task=artifacts["request_task"],
            response=artifacts["response"],
            turn_dir=turn_dir,
        )

    def write_artifacts(
        self,
        turn_dir: Path,
        manifest_text: str,
        diff_text: str,
        tool_call_index: int | None = None,
    ) -> None:
        suffix = "" if tool_call_index is None else f"_{tool_call_index}"
        for artifact_name, content in (
            ("response_schema_patch", manifest_text),
            ("response_diff_patch", diff_text),
        ):
            self.write_artifact(turn_dir, artifact_name + suffix, content)

    def review_changes(
        self,
        diff_text: str,
        suffix_provided: bool,
        accept_automatically: bool = False,
        *,
        prompt: str = "Apply these changes? [y/n/p/h/S/e/E <prompt>]: ",
        allow_revision: bool = True,
        allow_navigation: bool = False,
        display_text: bool = True,
     ) -> tuple[str, str | None, bool]:
        options = (
            "[y]es, [n]o, [p]ager, [h]elp, "
            "[S] toggle patch suffix"
        )
        if allow_navigation:
            options += ", [<]prevturn, [>]nextturn"
        if allow_revision:
            options += ", [e]dit, E <prompt>"
        usage = f"Usage: {options}"

        def process_input(patch_input: str) -> str | None:
            nonlocal suffix_provided
            choice = self.process_review_input(
                patch_input,
                diff_text,
                usage,
            )
            if choice is not None and choice.lower() == "s":
                suffix_provided = not suffix_provided
                state = "enabled" if suffix_provided else "disabled"
                print(f"Patch suffix {state}.")
                return None
            return choice

        review_action, revision_task = self.review_text(
            diff_text,
            prompt,
            accept_automatically=accept_automatically,
            input_processor=process_input,
            invalid_choice_message=usage,
            allow_revision=allow_revision,
            additional_actions=("<", ">") if allow_navigation else (),
            display_text=display_text,
        )
        return review_action, revision_task, suffix_provided

    def resolve_file_argument(
        self,
        value: str,
        turn: int | None = None,
        option_name: str = "--patch-file-apply",
     ) -> list[Path]:
        raw_value = value.strip()
        if not raw_value:
            raise ValueError("patch session or file path cannot be empty")
        try:
            session_name = validate_storage_name(raw_value, "session name")
        except ValueError as exc:
            if turn is not None:
                raise ValueError(
                    f"{option_name} TURN requires a session name"
                ) from exc
            return [Path(raw_value).expanduser()]
        state_session_dir = self.state_dir / session_name
        if turn is not None or state_session_dir.is_dir():
            if option_name == "--patch-file-apply" and state_session_dir.is_dir():
                for applied_turn, entry in self.turn_directories(state_session_dir):
                    if any(
                        path.is_file()
                        for path in self.artifact_paths(
                            entry, "response_schema_patch_applied"
                        )
                    ):
                        raise ValueError(
                            "response_schema_patch_applied already exists in "
                            f"patch session {state_session_dir}/{applied_turn}"
                        )
            turn_dir = self.completed_turn(
                state_session_dir,
                turn,
                required_file="response_schema_patch",
            )
            if option_name == "--patch-file-apply" and any(
                path.is_file()
                for path in self.artifact_paths(
                    turn_dir, "response_schema_patch_applied"
                )
            ):
                raise ValueError(
                    "response_schema_patch_applied already exists in "
                    f"patch session {turn_dir}"
                )
            return [
                path
                for path in self.artifact_paths(turn_dir, "response_schema_patch")
                if path.is_file() and not path.is_symlink()
            ]
        return [Path(raw_value).expanduser()]

    def apply_file(
        self,
        patch_file_argument: str,
        config: dict[str, Any],
        patch_review_argument: bool | None,
        patch_suffix_argument: str | None,
        patch_branch_argument: str | None,
        patch_turn: int | None = None,
     ) -> int:
        try:
            patch_paths = self.resolve_file_argument(
                patch_file_argument,
                turn=patch_turn,
            )
            manifests = [load_patch_manifest(path) for path in patch_paths]
        except Exception as exc:
            print(f"ERROR: Failed to load patch file: {exc}", file=sys.stderr)
            return 1

        patch_review = not self.noninteractive() and coerce_bool(
            config.get("patch_review", False)
            if patch_review_argument is None
            else patch_review_argument
        )
        patch_suffix, suffix_provided = resolve_patch_suffix(
            config, patch_suffix_argument
        )

        try:
            patch_branch_setting = resolve_optional_string_setting(
                config.get("patch_branch", "off")
                if patch_branch_argument is None
                else patch_branch_argument,
                "patch_branch",
            )
        except ValueError as exc:
            print(f"ERROR: Invalid patch branch value: {exc}", file=sys.stderr)
            return 1
        if patch_branch_setting is not None:
            patch_suffix = ""
            suffix_provided = False

        patch_commit_message = "\n\n".join(
            str(manifest["commit_message"]).strip() for manifest in manifests
        )
        try:
            updated_texts, diff_text, changed_items = build_patch_changes(
                {},
                manifests,
            )
        except Exception as exc:
            print(f"ERROR: Failed to apply patch manifest: {exc}", file=sys.stderr)
            return 1

        if not changed_items:
            if self.verbose():
                print("No changes.", file=sys.stderr)
            return 0

        if self.verbose() or patch_review:
            print()
            print(diff_text)

        if patch_review:
            review_action, _, suffix_provided = self.review_changes(
                diff_text,
                suffix_provided,
                prompt="Apply these changes? [y/n/p/h/S]: ",
                allow_revision=False,
                display_text=False,
            )
            if review_action != "accept":
                if self.verbose():
                    print("Aborted.", file=sys.stderr)
                return 0

        try:
            written_patch_paths = write_patch_changes(
                changed_items=changed_items,
                all_paths=[Path(path) for path in updated_texts],
                patch_review=patch_review,
                patch_suffix=patch_suffix,
                suffix_provided=suffix_provided,
                patch_branch_setting=patch_branch_setting,
                patch_commit_message=patch_commit_message,
                verbose=self.verbose(),
            )
            written_by_source = {
                path: written_path
                for (path, _), written_path in zip(changed_items, written_patch_paths)
            }
            for patch_path, manifest in zip(patch_paths, manifests):
                if re.fullmatch(
                    r"response_schema_patch(?:_[0-9]+)?", patch_path.name
                ) is None:
                    continue
                self.write_artifact(
                    patch_path.parent,
                    patch_path.name.replace(
                        "response_schema_patch", "response_schema_patch_applied", 1
                    ),
                    "\n".join(
                        written_by_source[str(path)]
                        for path, _ in patch_manifest_documents(manifest)
                        if str(path) in written_by_source
                    ),
                )
        except Exception as exc:
            action = (
                "write and commit patch branch"
                if patch_branch_setting is not None
                else "write patch files"
            )
            print(f"ERROR: Failed to {action}: {exc}", file=sys.stderr)
            return 1
        return 0

    def print_file(
        self,
        patch_file_argument: str,
        patch_turn: int | None = None,
     ) -> int:
        try:
            patch_paths = self.resolve_file_argument(
                patch_file_argument,
                turn=patch_turn,
                option_name="--patch-file-print",
            )
            manifests = [load_patch_manifest(path) for path in patch_paths]
            _, diff_text, _ = build_patch_changes(
                {},
                manifests,
            )
        except Exception as exc:
            print(
                f"ERROR: Failed to print patch file: {exc}",
                file=sys.stderr,
            )
            return 1
        sys.stdout.write(diff_text)
        return 0

    def run_agent_tool(
        self,
        manifest: dict[str, Any] | None,
        turn_dir: Path,
        previous_task: str,
        *,
        patch_suffix: str,
        suffix_provided: bool,
        patch_review: bool,
        auto: bool,
        suffix_argument_provided: bool = False,
        tool_call_index: int = 0,
    ) -> PatchToolResult:
        if manifest is None:
            return PatchToolResult("ERROR: Patch tool received no manifest.")
        if auto and not suffix_argument_provided:
            patch_suffix = ""
            suffix_provided = False
        try:
            updated_texts, diff_text, changed_items = build_patch_changes(
                {},
                manifest,
            )
            manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
            self.write_artifacts(
                turn_dir,
                manifest_text,
                diff_text,
                tool_call_index=tool_call_index,
            )
        except Exception as exc:
            return PatchToolResult(f"ERROR: Patch tool failed: {exc}")

        review_action, revision_task, suffix_provided = self.review_changes(
            diff_text,
            suffix_provided,
            auto,
            prompt="Apply this agent patch? [y/n/p/h/S/e/E <prompt>]: ",
        )
        if review_action == "edit":
            if revision_task is None:
                try:
                    revision_task = self.edit_revision_task(
                        diff_text,
                        previous_task,
                    )
                except Exception as exc:
                    return PatchToolResult(
                        f"ERROR: Failed to edit patch tool task: {exc}"
                    )
            if revision_task:
                return PatchToolResult(
                    "Patch revision was requested.",
                    revision_task,
                )
            return PatchToolResult("Patch tool revision was abandoned.")
        if review_action == "save":
            return PatchToolResult(
                "Patch manifest was saved in the session without writing files."
            )
        if review_action != "accept":
            return PatchToolResult(
                "Patch changes were rejected and were not written."
            )
        created_paths: list[str] = []
        try:
            written_paths = write_patch_changes(
                changed_items=changed_items,
                all_paths=[Path(path) for path in updated_texts],
                patch_review=patch_review,
                patch_suffix=patch_suffix,
                suffix_provided=suffix_provided,
                patch_branch_setting=None,
                patch_commit_message=str(
                    manifest.get("commit_message", "Agent patch")
                ).strip() or "Agent patch",
                created_paths=created_paths,
                verbose=self.verbose(),
            )
            self.write_artifact(
                turn_dir,
                f"response_schema_patch_applied_{tool_call_index}",
                "\n".join(written_paths),
            )
        except Exception as exc:
            output = f"ERROR: Failed to write patch tool changes: {exc}"
        else:
            written_paths_text = "\n".join(written_paths)
            output = (
                "Patch changes were written.\n"
                f"<written_paths>\n{written_paths_text}\n</written_paths>"
            )
        return PatchToolResult(output, created_paths=tuple(created_paths))

    def run_mode(
        self,
        session: PatchSession,
        initial_turn: PatchTurn,
        *,
        patch_review: bool,
        patch_suffix: str,
        suffix_provided: bool,
        parse_response: Callable[[str], Any],
        build_prompts: Callable[..., tuple[str, str]],
        expand_prompt: Callable[[str], str],
        request_turn: Callable[
            [str, str, str, tuple[dict[str, Any], ...]], PatchTurn
        ],
        report_error: Callable[[BaseException], None],
    ) -> int:
        turn_history = [initial_turn]
        turn_index = 0
        current_turn = initial_turn

        def request_revision(revision_task: str) -> None:
            nonlocal current_turn, turn_index
            task = expand_prompt(revision_task)
            system_prompt, user_prompt = build_prompts(
                task=task,
                additional_prompt=format_patch_context(
                    current_turn.response, current_turn.task
                ),
            )
            current_turn = request_turn(
                task, system_prompt, user_prompt, current_turn.reasoning_items
            )
            del turn_history[turn_index + 1:]
            turn_history.append(current_turn)
            turn_index += 1

        while True:
            result = current_turn.response
            try:
                if not result or not result.strip():
                    print(
                        'ERROR: LLM returned empty response for patch manifest',
                        file=sys.stderr,
                    )
                    return 1
                manifest = parse_response(result)
            except (ValueError, TypeError) as exc:
                print('<invalid_json_patch>')
                print(result)
                print('</invalid_json_patch>')
                print(
                    f'ERROR: Failed to parse patch manifest JSON: {exc}',
                    file=sys.stderr,
                )
                return 1

            try:
                updated_texts, diff_text, changed_items = session.build_changes(
                    manifest
                )
                patch_commit_message = (
                    manifest["commit_message"].strip()
                    if session.branch_setting is not None
                    else ''
                )
                result = json.dumps(manifest, indent=2, ensure_ascii=False)
                current_turn = replace(current_turn, response=result)
                turn_history[turn_index] = current_turn
            except Exception as exc:
                print(
                    f'ERROR: Failed to apply patch manifest: {exc}',
                    file=sys.stderr,
                )
                return 1

            if current_turn.turn_dir is not None:
                try:
                    self.write_artifacts(
                        current_turn.turn_dir,
                        result,
                        diff_text,
                    )
                except Exception as exc:
                    print(
                        f'ERROR: Failed to save validated patch artifacts to '
                        f'{current_turn.turn_dir}: {exc}',
                        file=sys.stderr,
                    )
                    return 1

            if not changed_items:
                if self.verbose():
                    print('No changes.', file=sys.stderr)
                return 0
            if self.noninteractive():
                return 0
            if self.verbose() or patch_review:
                print()
                print(diff_text)

            revision_task: str | None = None
            navigate_turn = False
            if patch_review:
                while True:
                    review_action, revision_task, suffix_provided = self.review_changes(
                        diff_text,
                        suffix_provided,
                        prompt=(
                            'Apply these changes? '
                            '[y/n/p/h/S/</>/e/E <prompt>]: '
                        ),
                        allow_navigation=True,
                        display_text=False,
                    )
                    if review_action in ('<', '>'):
                        next_turn_index = turn_index + (
                            -1 if review_action == '<' else 1
                        )
                        if next_turn_index < 0:
                            print('Already at the first patch turn.')
                            continue
                        if next_turn_index >= len(turn_history):
                            print('No later patch turn is available.')
                            continue
                        turn_index = next_turn_index
                        current_turn = turn_history[turn_index]
                        navigate_turn = True
                        break
                    if review_action == 'edit':
                        if revision_task is None:
                            try:
                                revision_task = self.edit_revision_task(
                                    diff_text,
                                    current_turn.task,
                                )
                            except Exception as exc:
                                print(
                                    f'ERROR: Failed to edit patch revision: {exc}',
                                    file=sys.stderr,
                                )
                                continue
                        if not revision_task:
                            continue
                    break
                if navigate_turn:
                    continue
                if review_action == 'reject':
                    if self.verbose():
                        print('Aborted.', file=sys.stderr)
                    return 0
                if review_action == 'edit':
                    try:
                        request_revision(revision_task)
                    except Exception as exc:
                        report_error(exc)
                        return 1
                    continue

            try:
                written_patch_paths = write_patch_changes(
                    changed_items=changed_items,
                    all_paths=[Path(path) for path in updated_texts],
                    patch_review=patch_review,
                    patch_suffix=patch_suffix,
                    suffix_provided=suffix_provided,
                    patch_branch_setting=session.branch_setting,
                    patch_commit_message=patch_commit_message,
                    verbose=self.verbose(),
                )
                if current_turn.turn_dir is not None:
                    self.write_artifact(
                        current_turn.turn_dir,
                        "response_schema_patch_applied",
                        "\n".join(written_patch_paths),
                    )
            except Exception as exc:
                action = (
                    'write and commit patch branch'
                    if session.branch_setting is not None
                    else 'write patch files'
                )
                print(f'ERROR: Failed to {action}: {exc}', file=sys.stderr)
                return 1
            return 0
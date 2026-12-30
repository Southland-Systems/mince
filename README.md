![mce logo](mce.svg)

## What it does

mce is a command-line assistant for engineering workflows that use local files as model context. It connects to OpenAI-compatible Responses API endpoints and supports focused analysis, precise edits, and reviewable automation.

- **Targeted file changes:** proposes edits to existing or new text files, shows unified diffs, and supports review and iterative revisions.
- **Flexible patch workflows:** standalone patch mode writes suffixed copies by default, supports approved in-place changes, and can commit changes on dedicated Git branches. Agents can run an entire session on a patch branch.
- **Multi-turn agents:** uses native function calls for file and image loading, patches, shell commands, worker delegation, and task tracking. Tools execute automatically by default; use `--agent-review` for confirmation.
- **Long-running workflow support:** automatic context summaries and compaction, plus optional directory backups, independent context reviews, and in-memory prompt adjustments.
- **Reviewed shell execution:** explains each proposed command and supports revisions, follow-up turns, and per-command timeouts. Network socket creation is restricted unless explicitly enabled.
- **Filesystem containment with `mcec`:** limits filesystem writes on Linux. Private temporary directories, assistant state, and explicitly granted paths remain writable by default; containment does not hide all host files or credentials.
- **Cost controls:** provides input-token limits, usage and cost estimates, service-tier selection, configurable retries, and optional explicit prompt caching.
- **Provider customization:** supports OpenAI-compatible endpoints, credentials, proxies, organization and project settings, sampling, and reasoning options.
- **Background responses:** waits for background jobs on supported Responses API endpoints and records their response IDs and status locally.
- **Flexible output:** returns text, streamed text, JSON, or schema-constrained responses, with optional JSON repair and output files.
- **Reusable prompts and profiles:** reads prompts and context from files, file lists, standard input, or `$EDITOR`, and supports prompt-library entries and inherited configuration profiles.
- **Planning before execution:** prepares a next-step prompt for review or editing before the main request.
- **Recursive batch processing:** applies tasks across filtered file trees, with parallel requests, saved progress, and combined Markdown reports.
- **Saved sessions:** retains task context, responses, patches, and shell output for inspection and resumption. Optional tracing helps diagnose command execution.
- **Operational diagnostics:** includes model discovery, request statistics, local logging, API-side storage controls, and debug output.

## Requirements

- Python 3.10 or newer and the `pip` package manager
- Linux and `systemd-run`, and a running systemd user manager for contained shell commands
- `make` from GNU Make or compatible for a managed installation
- An OpenAI-compatible API endpoint
- Optional: `strace` for system call logging

Agent mode requires native function-call support from the endpoint and model. Patch, shell, and custom-schema workflows require compatible structured-output support. Image attachments and background responses also require support from the selected endpoint and model.

## Install and Update

```bash
git clone https://github.com/Southland-Systems/mince.git
cd mince
make install
```

Update

```bash
cd mince
make update
```

Uninstall

```bash
cd mince
make uninstall-user
```

Standard proxy setup

```bash
export HTTP_PROXY="http://localhost:8888"
export HTTPS_PROXY="http://localhost:8888"
```

Manual install

```bash
(cd mince && cp -a mince ~/.local/bin/ && chmod +x ~/.local/bin/mince \
  && pip install -U -r requirements.txt)
```

Run offline tests (mce must be installed)

```bash
cd mince
python mce-test
```

## First run

```bash
mce --init
```

`--init` opens a full-screen terminal configuration editor. Use Tab or the arrow keys to move, Enter to edit or toggle a value, and F2 or Ctrl+S to save. Press `?` for help.

### Configuration presets

Select a built-in preset with `-p`: `ask`, `task`, `tree`, `patch`, `planpatch`, `shell`, `plantask`, or `agent`. These inherit shared settings from `config`, so you can configure your endpoint and credentials once.

Internal `mce_*` profiles are read-only. Customize a preset with `mce --edit-profile NAME`, or create an inherited profile for your own workflow. Configuration profiles are separate from agent worker profiles.

## Use cases

### Patch a script defined in a task file

Put the requested changes in `AGENTS.md` and include the existing files to edit:

```bash
mce -p patch -f script.py module.py -T AGENTS.md -S .1
```

The `patch` preset enables diff review. The explicit suffix writes accepted changes to copies such as `script.py.1` and `module.py.1`, leaving the source files unchanged.

### Run an agent with backups and independent reviews

Run from the parent of a `workspace` directory containing the task file `AGENTS.md`. The reviewers need an ordinary configuration profile named `openai`, not an agent worker profile. For a new reviewer profile, inherit your shared configuration and then edit its endpoint and credentials:

```bash
mce --profile config --inherit-profile openai
mce --edit-profile openai
```

The default backup directory is outside the workspace, so create it and grant it write access separately:

```bash
mkdir -p workspace .mce-agent-backup
mcec -W workspace -p agent --chdir workspace \
  --agent-backup --agent-backup-interval 10 \
  --agent-context-assist 8 openai max gpt-6-luna \
  --agent-prompt-assist 14 openai max gpt-6-luna \
  -T AGENTS.md
```

`--chdir` takes effect before `AGENTS.md` is read and before the working directory is backed up. A startup snapshot is followed by interval checks before later turns; context and prompt reviews are scheduled every 8 and 14 agent turns, respectively. Replace the reviewer profile or model names as needed for your endpoint.

The `agent` preset executes tools automatically and normally patches source files in place. Add `--agent-review` to review tool calls and changes. This example enables agent mode through a profile; pass `--agent` explicitly as well if you want the wrapper's separate shell-containment services described below.

### Inspect the resulting session

Use the printed session name to review its log:

```bash
mce --log-view SESSION_NAME
```

## Basic Usage

Ask a direct question without file context:

```bash
mce -p ask -a "How are two strings concatenated?"
```

Draft deployment files in a contained, writable workspace reading the API key at runtime so it does not need to be stored locally:

```bash
mkdir -p ~/workspace
cd ~/workspace
mcec -p agent --apikey --reasoning max --response-verbosity high \
  --task 'Draft an Apache HTTPD deployment and hardening script to be run as root, ' \
  'plus a short README. Write files only in this workspace; the system is read-only, ' \
  'do not install services or change system configuration.'
```

Run a task with local files as context:

```bash
mce -p task -t "Summarize this project" -f README.md src/main.py
```

Read the task and context-file paths from files:

```bash
mce --task-file review-task.txt --files-list review-files.txt
```

`--task-file` can be repeated. Its files are combined in order after any `--task` text. If omitted, mce uses the profile's `task_files` setting. Agent controller and shell requests reread these files between turns.

Run tree mode over files and directories:

```bash
mce --tree-files src tests --tree-task-file tree-task.txt \
  --tree-include '*.py' --tree-exclude '*/.venv/*' --tree-parallel 24
```

The `--tree-task-file` file contains a list of extensions and tasks. Lines may be `.ext:task`, `*:task` or an overall `task`, and they can be repeated.

```text
.py:Create python specific documentation for the provided script.
.py:Use Markdown to format the documentation.
*:Create best effort documentation for the provided file.
Ensure documentation is concise, complete and relevant to the content.
Keep the documentation technical and without conversation.
```

Request JSON output:

```bash
mce --response-format json \
  --task "Extract the key settings" \
  --files config.yml
```

Write a response to a file:

```bash
mce -t "Add single-user locking to the provided script. Only output the whole script." \
  -f taskedit.py -o taskedit-new.py
```

Request structured output using the included example JSON Schema:

```bash
mce --task "Provide the file name and line count as JSON" \
  --files README.md requirements.txt --response-format schema \
  --schema-file filemeta-schema.json
```

Generate a patch, review the diff, and write approved existing-file changes in place (the manifest may also create new files):

```bash
cp /etc/passwd .
mce --patch --patch-review -f passwd -t "Remove lines 1-5 from 'passwd' \
and create a new file called 'passwd-new' with those lines."
```

Manage patch changes using a Git branch named `mcebranch`:

```bash
mce --patch --patch-review --patch-branch -f mce README.md \
  -t 'Update README.md to match the command-line options in mce. Leave mce unchanged.'

mce --patch --patch-review --patch-branch -f README.md \
  -t 'Make the usage examples concise and consistent.'

mce -M "Refresh README usage documentation"
```

Accepted standalone patches are committed on the patch branch, which stays checked out after the write. `-M` squash-merges the selected patch branch and deletes it after a successful commit. If the patch branch is still checked out, the merge command switches to the previously checked-out branch first.

With `--agent`, `--patch-branch` (alias `--branch`) checks out the patch branch for the whole session and leaves it checked out. Agent tool changes are not automatically committed as tools run or at session end. Review and commit the intended changes, including new files, before merging.

Switching from another branch requires a clean tracked worktree and index. If you start on the patch branch, mce can commit existing tracked or staged changes before proceeding. Branch mode overrides patch suffixes; it does not provide filesystem containment.

Apply a suffixed copy of a saved patch after declining review (turn `1` is the second saved turn):

```bash
mce -S .patched --patch-file-apply SESSION 1
```

Plan mode asks the model to create a prompt for the next step using the supplied context:

```bash
mce --plan \
  --task "Review the error handling and propose the next implementation step" \
  --files src/main.py README.md
```

Generate, review, and execute shell commands:

```bash
mce -p task --shell \
  --task 'List the current directory, write the listing to "listing.txt", and then read "/etc/passwd".'
```

Add `--shell-trace` to retain traces of executed commands in session state. Tracing requires Linux and `strace`; trace files may contain sensitive data.

Run a task in automatic agent mode with `mcec`:

```bash
mcec  -p task --agent \
  --task 'Determine the globally installed software development tools and write using "patch" as Markdown format to filename `sdk.md`.'
```

Create or extend a text-based chess game:

```bash
mcec -p ollama --agent --shell-networking \
  --task 'Create or continue a text-based chess game using the python.chess module in .venv. Create or update support scripts as needed.'
```

Agent tool calls execute without confirmation by default. Add `--agent-review` to review calls and changes. Outside branch mode, automatic agent patches overwrite source paths unless `--patch-suffix` is explicitly supplied; a configured suffix alone is ignored. Reviewed agent patches follow the usual `--patch-review` and suffix settings.

Create a custom profile that inherits the `task` preset:

```bash
mce -p task --inherit-profile review
mce -p review --set-config response_verbosity=low
mce -p review -t 'Review the public API for compatibility risks.' -f src/api.py
```

Only your overrides are stored in the child profile; shared settings continue to come from its parent.

Preview the files selected by tree filters without making API requests:

```bash
mce --tree-files src tests --tree-include '*.py' --tree-exclude '*/.venv/*' --tree-show-only
```

Create and reuse a prompt-library entry:

```bash
mce --prompt-edit review 'Review the public API for compatibility risks.'
mce --prompt-expansion --task '^^review^^' --files src/api.py
```

Prepend the prompt-library entry to the default system prompt:

```bash
mce --profile config --prompt-assign review system
mce --get-config system_prompt
```

Inspect the selected profile's effective settings, including expanded prompts, or print the built-in defaults:

```bash
mce --get-config-detail
mce --print-default-config
```

Read an ask prompt from standard input:

```bash
mce --ask - <file
```

Compose an ask prompt in `$EDITOR`:

```bash
mce --ask e
```

Estimate input tokens without making an API request:

```bash
mce --estimate-only --task "Summarize the project" --files README.md mce
```

Stream a text response directly to the terminal:

```bash
mce --stream --task "Explain the project structure" --files README.md mce
```

Review saved logs and tree reports, or regenerate a saved patch's diff against current files:

```bash
mce --log-view SESSION
mce --patch-file-print SESSION
mce --tree-view SESSION
```

Copy a configuration option from another profile:

```bash
mce --profile aws_grok --set-config-from base_url aws
```

Request the `flex` service tier and explicit prompt caching when the endpoint supports them:

```bash
mce --service-tier flex --explicit-prompt-cache on \
  --task "Identify one actionable reliability issue" --files src/main.py
```

Service-tier availability, caching behavior, and pricing depend on the provider. Explicit caching is off in the base configuration and on in the built-in presets. Disabling it does not disable the provider's automatic caching.

Configure an API safety identifier in the selected configuration profile:

```bash
mce --set-config safety_identifier=engineering-cli
```

Attempt JSON repair before parsing structured output:

```bash
mce --response-format json --response-json-repair \
  --task "Extract the key settings as JSON" --files config.yml
```

Run a reviewed agent session with a named patch worker and configurable context expiry:

```bash
mce --agent-profile-type code_patch patch
mce --agent-profile-description code_patch 'Generate minimal, focused patches.'
mce --agent-tool-list --agent-profile code_patch
mce --agent --agent-review --patch-review --agent-profile code_patch \
  --agent-context-expires 24 12 48 \
  --task "Review the module and fix one clearly identified defect" --files src/main.py
```

Use a stored worker profile for the generic `agent` tool instead of controller continuation:

```bash
mce --agent --agent-profile-default code_patch \
  --task "Fix one clearly identified defect" --files src/main.py
```

`--agent-profile-default` changes only the generic `agent` tool; it does not replace the controller. Additional named worker tools can still be selected with `--agent-profile`.


Provide fresh context from an existing, trusted executable before each agent controller request:

```bash
mce --agent --agent-hook-context ./project-status.sh \
  --task "Assess the project's current status" --files README.md
```

Hook scripts run directly, without tool-call review or the shell tool's timeout and socket restrictions. Only standard output from successful executions is included, in `<hook_script_output>` blocks. Use trusted executables; when invoked through `mcec`, hooks still run inside the wrapper's sandbox.

Inspect the expanded agent system prompt or restore its built-in library entry:

```bash
mce --get-config-detail agent_system_prompt
mce --prompt-reset-default agent
```

### Image attachments

A task can use local images with or without text-file context:

```bash
mce --task 'Summarize this diagram' --images diagram.png
```

Repeat `--images` to add paths, or set `images` in the active configuration profile. The same attachments accompany each per-file request in tree mode. mce sends the original file bytes as base64 `input_image` data without resizing or format conversion. Agent model requests use `detail=high`; other requests use `detail=original`. Local token estimates and the estimated input limit do not count image tokens.

In agent mode, `load_image_from_storage` attaches one or more local `paths` to later requests, including those sent to workers and independent reviewers. These are saved snapshots rather than live file context. Use `meta_context_control` with `turn:N` to pin the loading turn or change its expiry. Expiry or removal of that turn, including through compaction, drops the images from future requests.

Agent resumption restores retained tool-loaded snapshots. To reuse command-line attachments on resume, supply `--images` again or use the active profile's `images` setting.

### Background responses

Use background processing on an endpoint that supports it:

```bash
mce --background --background-window 2h \
  --task 'Summarize this project' --files README.md
```

`--background` is off by default. It submits a background job to the Responses API, but mce stays running and waits for the result. Without streaming, it polls while the job is `queued` or `in_progress`. `--llm-timeout` applies to individual API operations, not the total wait. Profiles can set `background` and `background_window`.

- `soonest` is the default window. It keeps the normal service-tier setting and permits streaming for text workflows that support it.
- `2h` and `8h` disable live streaming and force `service_tier=default` (Standard), overriding the selected tier.

mce sends the selected window as `background_options.completion_window`. It uses the local session name for `background_options.continuation_id` unless you supply one there through `--extra-body`. After a transient stream interruption, mce can reconnect using the response ID and `starting_after` the last received event sequence number. This happens within the running invocation; `--resume-session` does not reconnect to a previously submitted API job.

Background requests still use temporary API storage with `--api-log off`. mce does not request `reasoning.encrypted_content` for background responses.

### Backups and independent agent reviews

Backups are off by default. Bare `--agent-backup` snapshots the working directory to `../.mce-agent-backup/DIRECTORY-SESSION_NAME-TIMESTAMP`, using the backup's Unix timestamp in seconds. If that name already exists, mce adds a numeric suffix. It takes a snapshot at startup, then checks before subsequent request turns. The default interval is `12` real-time minutes; `--agent-backup-interval 0` snapshots before every turn in addition to startup. This is not a background timer.

Use `--agent-backup on SRC...` or `--agent-backup '' SRC...` to select the default sibling backup directories for explicit sources. With `--agent-backup DEST [SRC...]`, each source's absolute parent hierarchy is mirrored beneath `DEST`, with the same snapshot naming scheme. Copies use `cp -a --reflink=auto`, preserving attributes and using reflinks when available, otherwise copying the data.

Backup directories must be outside all source directories. Under `mcec`, create and grant the backup destinations write access before starting the assistant. Snapshots include hidden files and are not pruned by `--remove-expired-data`. These options also apply outside agent mode; even `--estimate-only` can take the startup snapshot when backups are enabled. Use `--agent-backup off` to override an enabled setting.

`--agent-context-assist` and `--agent-prompt-assist` both accept `INTERVAL [PROFILE] [REASONING] [MODEL]` and default to disabled (`0` or `off`). Without a profile, they reuse the active request settings. A named configuration profile supplies its own API settings, including endpoint, credentials, token limits, pricing, and `api_log`; main command-line API/model overrides are not carried into it. The optional reasoning and model values override that reviewer profile, and an explicit reviewer model disables its configured cost estimates.

Reviews make additional API requests. When both are due, they can run in parallel with each other; mce collects their results before sending the scheduled controller request. The serialized controller request may be truncated to fit the reviewer's token limit.

- **Context assist** provides progress guidance and can remove reviewed history turns or unchanged file context without deleting anything on disk. Removing a turn keeps its loaded text files unless they are separately removed, but drops its image attachments. The review can also clear an obsolete summary, skip the next scheduled review, or request compaction as a last resort. Context reviews can be skipped when compaction is due or recent.
- **Prompt assist** adjusts named in-memory controller, worker, tool-call, and selected worker-profile instructions. Saved agent checkpoints preserve the current, previous, and original prompt versions for resumption. Prompt assist does not rewrite stored configuration, prompt-library files, or worker profiles.

### Agent context retention and compaction

Successfully loaded text paths supplied with `--files` start pinned. Other context follows its expiry in controller turns. Use `--agent-context-expires DEFAULT [MIN] [MAX]` to set the default and bounds, or the `meta_context_control` tool to pin an available file or turn or change its expiry. Pins prevent ordinary expiry, not compaction or removal by context assist.

`--agent-compact-turns [MIN] [MAX]` accepts non-negative turn counts separated by spaces or a colon and defaults to `5 0`. `MIN` is the minimum gap after a compaction. A nonzero `MAX` makes compaction due after that many turns when there is context to compact, and must be at least `MIN`. `MAX=0` disables only scheduled compaction; token pressure or context assist can still trigger it. An expired summary can be refreshed without compacting live context.

### Saved state and resumption

Inspect artifacts from the first saved session turn, replacing `SESSION` with the printed session name:

```bash
mce --state-print-json SESSION 0 request_task response
```

Validated standalone patch manifests and diffs are saved as `response_schema_patch` and `response_diff_patch` under `~/.local/state/mince/state/SESSION/TURN/`, even when logging is off. Agent patch calls use indexed `_N` variants. Successful writes record matching `response_schema_patch_applied` or `response_schema_patch_applied_N` markers.

Applying a patch by session name is rejected if that session, or the selected inherited patch turn, is already marked applied. `--patch-file-print` remains available to inspect a manifest against current files.

Shell output and optional traces use indexed files named `response_shell_output_*` and `response_shell_trace_*`. Older sessions may use the unindexed `response_shell_output` filename.

For a turn that executed commands with tracing enabled, export all its shell output and trace files:

```bash
mce --state-print-json SESSION 0 response_shell_output response_shell_trace
```

Replace `0` with the saved turn you want to inspect. You can also request an exact indexed filename.

Background response metadata is saved under `~/.local/state/mince/state/SESSION/background/RESPONSE_ID`, independently of local logging. It includes the last observed status, completion window, continuation ID, requested tier, and stream sequence number when available. Requests that open a saved turn before submission also write a `response_background` artifact there. Inspect it with `mce --state-print-json SESSION TURN response_background`. With verbose output, mce also prints `background_response_id` on stderr.

Agent image loads save base64 snapshots as `response_agent_image_urls_N`, where `N` is the tool-call index. Use `response_agent_image_urls` with `--state-print-json` to export all such snapshots for a turn.

Resume a saved task or agent session in a new session:

```bash
mce --resume-session SESSION
mce --agent --resume-session SESSION
mce --patch --resume-session SESSION 1 \
  --task "Revise the previous patch without changing the public API"
```

Resumption creates a new session linked to saved history. Ordinary task, shell, and patch workflows use the latest completed turn by default; agent mode can also resume a request checkpoint without a completed response. An explicit `TURN` becomes the new session's starting turn, and later numbered turns from the source session are not inherited. In agent mode, this restarts the selected turn from its request checkpoint rather than reusing its results. It does not undo any changes already made on disk.

Agent resumption restores saved history, tasks, summaries, retention metadata, and in-memory prompt versions when available. When resuming the latest agent state without a new task or plan, mce can continue the remaining calls in a saved batch without repeating calls whose results were recorded. Calls interrupted before their results were saved can run again. Saved hook scripts are restored unless you supply a new `--agent-hook-context` list; resume only trusted agent sessions.

Context paths and SHA-256 checksums come from saved state. Verification is on unless you pass `--resume-session-skip-verify`; use that override only when changes are intentional. Patch resumption requires a new `--task`. To continue a tree run, supply the tree inputs and task options again so mce can reuse matching per-file results. Keep referenced source sessions when cleaning up state.

With `--shell --resume-session SESSION --noninteractive`, saved command turns can execute automatically. Previously recorded shell output is reused instead of rerunning those commands, and a saved `session_end` response exits without execution. Supply a new `--task` to request a revision of the latest reusable command turn within the selected history.

## Local model servers

Use any OpenAI‑compatible base URL, including Ollama:

```bash
mce --base-url http://localhost:11434/v1 \
  --task "Summarize the project" \
  --files README.md
```

## Security and Containment

- Agent mode executes tools without confirmation by default. Use `--agent-review` for approval, avoid running as root, and grant only the paths needed for the task.
- Use `mcec` as a drop-in replacement for `mce` to limit filesystem writes. State and private temporary directories remain writable by default; the working directory is not automatically writable, use `-W .` to grant it writes.
- By default, shell commands can create only Unix sockets; `--shell-networking` permits other socket families. This setting does not govern API calls or hook scripts.
- Containment is not complete isolation or a guarantee against data leaks. Host files and credentials can remain accessible, and Unix sockets can provide access to host services. Only send context you are authorized to share with the main provider and any assist-profile providers.
- Logs, saved state, backups, and traces can contain sensitive content. Review them before sharing. Use `mcec --contain-help` and the argument reference below to check sandbox options and their scope.


## Notes

- Large files are skipped automatically
- Binary files are not supported as text context; use `--images` for image attachments.
- JSON Schema mode is best when you need machine‑readable output
- Token estimation is provided by `tiktoken` which will download an encoder on first use
- `mce` is tested with and assisted by `GPT 6.1 Sol` and locally tested on `Qwen3.5-Ornith15-DSV4Pro-SLERP-9B-GGUF`


## Usage Notes

**Adjust agent context expiration depending on context window size**

Adjusting `--agent-context-expires` may be required when using long context windows over many turns.  This setting and its default are still experimental and may change.

**Prevent incorrect cost calculation when specifying --model**

Specifying `--model` without `--token-cost` will disable token cost calculation.  Models will have unique pricing making the configured token pricing incorrect.

**Token estimation influences token limits**

Token estimation and actual input token usage may vary greatly model depending, adjust the token limit with the difference included for ideal results.

## Known Issues and Reporting

**Command line arguments may clash**

Mixing combinations of command line arguments may lead to untested behaviour.

**`mcec` container maps `root` user to `nobody`**

`systemd-run` performs this mapping and requires root access to solve properly.  Alternative containment methods may be added in the future.

**Reporting Issues**

Create an Issue on GitHub or fill out the contact form on https://southlandsys.com or email contact@southlandsys.com (no reply will be given). Include as much detail as possible to ensure the issue is resolved.

Reporting an issue is much appreciated, reporting improves quality for everyone.


## Command line arguments for `mce`

Public arguments implemented by `mce`. Select a stored configuration profile with `-p` or `--profile`; the default is `config`. Most runtime settings fall back to that profile when not overridden on the command line.

Options shown with `[BOOL]` accept `on`/`off`, `true`/`false`, `yes`/`no`, or `1`/`0`. Session `TURN` values are zero-based, non-negative integers.

| Argument | Description |
|----------|-------------|
| `-h`, `--help` | Show the help message and exit. |
| `--chdir PATH` | Change directory before task/context loading, backups, and execution; overrides the profile's `chdir`. Relative input and output paths use this directory. |
| `-a TEXT...`, `--ask TEXT...` | Prompt without file context; may be repeated. Use `-` for standard input or `e` to edit with `$EDITOR`. |
| `--ask-file FILE...` | Read and combine ask prompts from one or more files; may be repeated. |
| `-t TEXT...`, `--task TEXT...` | Supply a task using one or more text arguments; may be repeated. Use `-` for standard input or `e` to edit. Patch, shell, and agent tasks, and tasks using `--images`, may omit text-file context. |
| `-T FILE...`, `--task-file FILE...`, `--task-files FILE...` | Read and combine task prompts from one or more files, after any `--task` text; may be repeated. Overrides the profile's `task_files`. Agent controller and shell workflows reread the task files between request turns. |
| `--plan [BOOL]` | Generate a next-step prompt from the task and context for review or editing before using it as the task. With `--noninteractive`, save the plan and stop. |
| `--agent [BOOL]` | Run a multi-turn agent session. Calls execute automatically by default. Outside branch mode, automatic patches overwrite source paths unless `--patch-suffix` is explicitly supplied. Standalone `--patch` and `--shell` modes are disabled, but their tool settings can still apply. |
| `--agent-backup [DEST [SRC...]]` | Enable startup and periodic directory snapshots using `cp -a --reflink=auto`. Defaults to the working directory and sibling `.mce-agent-backup` destination; use `on` or an empty destination with explicit sources, or `off` to disable. Custom destinations mirror absolute source-parent paths. |
| `--agent-backup-interval MINUTES` | Set finite, non-negative real-time minutes between backups, checked before turns. Defaults to `12`; `0` snapshots before every turn. Used only when backups are enabled. |
| `--agent-review` | Review agent tool calls and changes before execution. Requires agent mode; accepted patches follow the usual patch-review and suffix settings unless branch mode is active. |
| `--agent-compact-turns [MIN] [MAX]` | Set minimum and mandatory turns between agent context compactions, separated by spaces or a colon. Defaults to `5 0`; `MAX` must be `0` to disable mandatory compaction or at least `MIN`. Requires agent mode. |
| `--agent-context-expires DEFAULT [MIN] [MAX]` | Set agent context expiry in controller turns, separated by spaces or a colon. Built-in defaults are `24 12 48`; omitted bounds retain their built-in values. Values must satisfy `MIN <= DEFAULT <= MAX`. Requires agent mode. |
| `--agent-context-assist INTERVAL [PROFILE] [REASONING] [MODEL]` | Schedule independent progress/context reviews every `INTERVAL` agent turns. Optionally select a configuration profile and override its reasoning and model. Defaults to `0` or `off` (disabled); requires agent mode. |
| `--agent-prompt-assist INTERVAL [PROFILE] [REASONING] [MODEL]` | Review and adjust named in-memory agent prompts every `INTERVAL` turns without rewriting stored prompts. Optional configuration profile, reasoning, and model settings are independent of the controller. Defaults to `0` or `off`; requires agent mode. |
| `--agent-hook-context SCRIPT...` | Execute trusted scripts before each controller request and include successful stdout in `<hook_script_output>` blocks. Scripts run directly without tool-call review. Requires agent mode. |
| `--agent-profile NAME[,NAME...]` | Load stored profiles as `agent_NAME` controller tools; accepts comma-separated names and may be repeated. Use with `--agent` or `--agent-tool-list`. |
| `--agent-profile-default NAME` | Replace the generic `agent` continuation tool with the selected schema-constrained worker profile. Use with `--agent` or `--agent-tool-list`. |
| `--agent-tool-list` | List built-in and selected profile tool names and descriptions, including any `--agent-profile-default` replacement, without running a session. |
| `-f FILE...`, `--files FILE...` | Include text files as context; use `-` for standard input. In agent mode, successfully loaded context supplied here is initially pinned. |
| `--files-list FILE...` | Read context paths from one or more list files; blank lines and lines beginning with `#` are ignored. May be repeated. |
| `--images PATH...` | Attach local images as base64 `input_image` data without image processing. May be repeated. Uses the profile's `images` setting if omitted. |
| `-p NAME`, `--profile NAME` | Select an existing configuration profile. |
| `-o FILE`, `--output-file FILE` | Write response output to the given file, overwriting it if it exists. |
| `--shell [BOOL]` | Generate, review, and execute shell-command manifests for the task, with follow-up turns as needed. |
| `--shell-trace [BOOL]` | Trace executed shell commands with `strace` and save traces in session state. Defaults to `off`; requires Linux, `strace`, and shell or agent mode. |
| `--shell-timeout SECONDS` | Set the per-command timeout for standalone and agent shell execution. The base default is `0` (disabled); the `shell` and `agent` presets use `300`. Must be non-negative and is independent of `--llm-timeout`. |
| `--shell-networking [BOOL]` | Permit non-`AF_UNIX` socket creation for shell commands, including agent shell tools. Defaults to `off`; requires shell or agent mode. Does not control API requests or hook scripts. |
| `--patch [BOOL]` | Generate a line-based, multi-file patch for existing or new files, with optional context. Include existing targets as context so the model sees their current lines; this is required in branch mode. Standard input is not supported. Changed files use suffixed output unless review or branch settings select in-place writes. |
| `--patch-branch [BOOL\|NAME]`, `--branch [BOOL\|NAME]` | Use an `mce`-prefixed Git branch for standalone patch commits or for the entire agent session. Uses `mcebranch` when enabled without a name and overrides suffix settings. Also selects the branch for `--patch-merge` or `--patch-file-apply`. |
| `-D [NAME]`, `--patch-branch-remove [NAME]`, `--branch-remove [NAME]` | Delete a patch branch, including unmerged commits; defaults to `mcebranch`. |
| `-M TEXT...`, `--patch-merge TEXT...`, `--branch-merge TEXT...` | Squash-merge the selected patch branch, commit with the supplied message, and delete the branch after success. Select a custom branch with `--patch-branch` or `--branch`. |
| `--patch-review [BOOL]` | Review diffs before writing. Approved changes use original paths unless a suffix override is active; patch generation supports revisions and navigation between patch turns. |
| `-S SUFFIX`, `--patch-suffix SUFFIX` | Override the suffix for patched files; the built-in default is `.mcepatched`. |
| `--patch-file-apply SESSION_OR_PATH [TURN]` | Apply a saved session patch, optionally from a specific turn, or a JSON patch manifest file. Honors review, suffix, and branch settings; makes no API request. `TURN` requires a session name. |
| `--patch-file-print SESSION_OR_PATH [TURN]` | Print a unified diff against current files from a saved session patch or JSON manifest, without an API request. `TURN` requires a session name. |
| `--noninteractive` | Disable prompts, force quiet mode and local logging, and print the session name. Task/plan output, generated patches, and fresh shell proposals are saved. `--agent` still executes tools unless `--agent-review` is set; resumed shell sessions and `--patch-file-apply` can also execute commands or write files. |
| `-R SESSION_NAME [TURN]`, `--resume-session SESSION_NAME [TURN]` | Start a new linked task, shell, patch, agent, or tree session. An explicit `TURN` is the new starting turn; agent mode restarts it from its request checkpoint. Without `TURN`, use the latest saved progress. Patch revision requires `--task`. |
| `--resume-session-skip-verify` | Skip SHA-256 verification of resumed context files; use when file changes are intentional. |
| `--tree-files PATH...` | Recursively process the specified files or directories in tree mode. |
| `--tree-files-list FILE...` | Read tree-mode file or directory roots from one or more list files; may be repeated. |
| `--tree-task TEXT...` | Set the tree-mode task directly; use `-` for standard input or `e` to edit. |
| `--tree-task-file FILE...` | Combine extension-specific, wildcard, and overall tasks from files. Lines use `.ext:task`, `*:task`, or an unprefixed overall task; may be repeated. |
| `--tree-system-prompt-file FILE...` | Read and combine extension-specific, wildcard, and overall system prompts from one or more files, using the same line format as `--tree-task-file`. May be repeated. |
| `--tree-exclude PATTERN...` | Exclude tree files matching any supplied pattern. |
| `--tree-exclude-git [BOOL]` | Exclude `.git` directories from tree search; defaults to `on`. |
| `--tree-include PATTERN...` | Include only tree files matching at least one supplied pattern. |
| `--tree-show-only` | Print the filtered tree file list and exit without making API requests. |
| `--tree-parallel [N]` | Set the maximum number of concurrent tree requests; defaults to `16`. `N` must be at least `1`. |
| `--system-prompt TEXT` | Override the configured system prompt. |
| `--system-prompt-file FILE` | Read the system prompt from the given file. |
| `--linenum-system-prompt TEXT` | Override instructions for handling context-file line numbers. |
| `--patch-system-prompt TEXT` | Override the patch-mode system prompt. |
| `--shell-system-prompt TEXT` | Override the shell-mode system prompt. |
| `--agent-system-prompt TEXT` | Override the agent-mode system prompt. |
| `--plan-system-prompt TEXT` | Override the plan-mode system prompt. |
| `--prompt-expansion [BOOL]` | Expand `^^promptname^^` references using the prompt library, including nested references; defaults to `off`. |
| `--model MODEL` | Override the configured model. |
| `--list-models` | List models available from the configured endpoint. |
| `--apikey` | Prompt for an API key without echoing it; overrides `OPENAI_API_KEY` and the selected profile's key. |
| `--apikey-from-fd FD` | Read the API key from an already-open, non-negative file descriptor; overrides `OPENAI_API_KEY` and the selected profile's key. Cannot be combined with `--apikey`. |
| `--base-url URL` | Set the OpenAI-compatible API base URL. |
| `--proxy-server URL` | Set an HTTP(S) proxy URL. |
| `--meta-organization TEXT` | Set an optional organization ID. |
| `--meta-project TEXT` | Set an optional project name or ID. |
| `--service-tier {off,auto,default,flex,scale,priority}` | Select a provider service tier; `off` omits the request parameter. The `2h` and `8h` background windows override this selection with `default` (Standard). |
| `--background [BOOL]` | Run a supported Responses API request in background mode and wait for the result. Defaults to `off`. |
| `--background-window {soonest,2h,8h}` | Set the completion window for background requests. Defaults to `soonest`, the only window that supports streaming. The `2h` and `8h` windows use Standard processing. |
| `--response-format {text,json,schema}` | Select text, JSON objects, or a JSON Schema response contract. Custom schema output requires `--schema-file`; patch and shell modes supply built-in schemas. |
| `--response-json-repair [BOOL]` | Attempt to repair malformed JSON before parsing responses or tool arguments; defaults to `off`. |
| `--stream [BOOL]` | Stream eligible text responses. JSON/schema responses, noninteractive task output, and tree and agent modes do not stream. In background mode only `soonest` supports live streaming. Displayed reasoning is buffered with the response. |
| `--explicit-prompt-cache [BOOL]` | Request explicit prompt caching when supported by the endpoint. Off in the base configuration; enabled by the built-in presets. |
| `--schema-file FILE` | Load a JSON Schema response-format document for `--response-format schema`. |
| `--response-verbosity {low,medium,high,off}` | Set verbosity for text responses; defaults to `off`, which omits the setting. |
| `--temperature FLOAT` | Set sampling temperature from `0.0` to `2.0`, or use `off` to omit it. |
| `--top-p FLOAT` | Set top-p nucleus sampling from `0.0` to `1.0`, or use `off` to omit it. |
| `--reasoning {off,none,minimal,low,medium,high,xhigh,max}` | Set reasoning effort; `off` omits reasoning parameters and disables reasoning output. |
| `--reasoning-mode {standard,pro}` | Select the reasoning mode; the built-in default is `standard`. |
| `--extra-body PARAMETERS` | Add provider-specific parameters as a JSON object or comma-separated `key=value` pairs; boolean and numeric pair values are converted to their corresponding types. |
| `--token-limit LIMIT` | Set a positive maximum estimated input-token count; the built-in default is `65534`. |
| `--token-cost INPUT OUTPUT` | Supply two non-negative costs per million tokens as separate values or as `INPUT:OUTPUT`. Use `--token-cost off` to disable estimates. A model override disables configured costs unless this option is also supplied. |
| `--estimate-only` | Print estimated input tokens without an API request or API key. Supports regular requests, plans, tree mode (the sum of per-file estimates), and the next agent request. With `--plan`, estimates only the plan. Cannot be combined with `--list-models`. |
| `--max-output-tokens LIMIT` | Set a positive maximum output-token count; the built-in default is `65534`. |
| `--llm-timeout SECONDS` | Set a positive timeout for individual API operations, not the total background wait. The base default is `300`; the `patch`, `planpatch`, and `agent` presets use `1800`. Shell command timeouts are configured separately with `--shell-timeout`. |
| `--retry COUNT` | Set the maximum number of attempts for transient API failures and invalid agent responses, not additional retries. Defaults to `3`; `0` or `1` means one attempt. Tree mode applies the limit per file. |
| `--no-line-numbers [BOOL]` | Omit line-number prefixes when enabled. Patch and agent modes always number file context. |
| `--print-reasoning [BOOL]` | Include available reasoning output in `<think>` tags. |
| `--print-default-config` | Print the built-in default configuration as JSON. |
| `--print-current-config` | Print the selected profile document as JSON rather than a merged inheritance view; masks the API key. |
| `--set-config NAME=VALUE...` | Set one or more values in the selected profile; may be repeated. `DEFAULT` restores the built-in default, or removes the override in an inherited profile. |
| `--set-config-from NAME PROFILE` | Copy an effective configuration value from another profile into the selected profile. |
| `--get-config [NAME]` | Print one effective configuration value, or all values when omitted. `^` marks inherited values; API keys are masked. |
| `--get-config-detail [NAME]` | Print effective settings with resolved system prompts in square brackets, or one setting when named. Includes prompt-file resolution and enabled library expansion; `^` marks inherited values. |
| `--log [BOOL]` | Control local logging under `~/.local/state/mince/logs`; defaults to `on`. `--noninteractive` forces logging. Disabling logs does not disable saved session state. |
| `--api-log [BOOL]` | Control API-side request/response storage; defaults to `on`. `--api-log off` sends `store=false`, independently of local logging and saved state. Background requests still use temporary API storage. |
| `--quiet [BOOL]` | Suppress extra output such as statistics and informational messages. |
| `--debug` | Print request and response objects inside debug tags. |
| `--init` | Open the full-screen terminal editor for the selected configuration profile, `config` by default. Requires Python `curses` support and interactive terminal input/output; unavailable with `--noninteractive`. |
| `--init-profile NAME`, `--edit-profile NAME` | Initialize or edit the named configuration profile in the terminal interface; unavailable with `--noninteractive`. |
| `--copy-profile NEW_NAME` | Copy the selected profile document to a new profile. Use `config` as the destination to replace the default configuration with the selected profile's effective settings. |
| `--remove-profile NAME` | Remove a user profile. Removing a built-in preset's override restores its built-in behavior; `config` and internal `mce_*` profiles cannot be removed. |
| `--list-profiles` | List available configuration profiles. |
| `--inherit-profile NEW_NAME` | Create a new profile that inherits the selected profile. |
| `--print-profiles [NAME...]` | Display merged configuration profiles, all or only those named, through the pager; API keys are masked. |
| `--print-profiles-json [NAME...]` | Print merged configuration profiles as a JSON object keyed by name; API keys are masked. |
| `--prompt-list` | List stored prompts and their profile assignments. |
| `--prompt-reset-default [TYPE,...]` | Restore selected built-in prompt-library files, or all when omitted. Types are `system`, `linenum`, `patch`, `plan`, `shell`, and `agent`. |
| `--prompt-edit NAME [TEXT...]` | Edit or create a prompt-library entry; additional text forms its content, otherwise `$EDITOR` is opened. |
| `--prompt-assign NAME TYPE` | Prepend a file-backed prompt reference to the selected profile's prompt type. Types are `system`, `linenum`, `patch`, `plan`, `shell`, and `agent`. |
| `--prompt-assign-text NAME TYPE` | Replace the selected profile's prompt type with the named entry's text content. |
| `--prompt-assign-replace NAME TYPE` | Replace the selected profile's prompt type with only a file-backed reference to the named entry. |
| `--prompt-unassign NAME [TYPE]` | Remove a prompt reference from one selected-profile prompt type, or all types when omitted. |
| `--prompt-remove NAME` | Remove references from profiles and delete a custom library entry. Built-in `mce_*` entries are reset instead of deleted. |
| `--prompt-print [NAME...]` | Print all stored prompts or the named entries. |
| `--prompt-print-json [NAME...]` | Print all stored prompts or the named entries as a JSON object keyed by name. |
| `--agent-profile-edit NAME [TEXT...]` | Edit or create an agent profile's schema content using additional text or `$EDITOR`. |
| `--agent-profile-description NAME [TEXT...]` | Set an agent profile's description and instructions using optional text or `$EDITOR`. |
| `--agent-profile-type NAME [TYPE]` | Set the profile type; omit `TYPE` for `custom`. Supported types are `custom`, `patch`, and `shell`; the latter two use built-in response schemas. |
| `--agent-profile-copy NAME NEW_NAME` | Copy an agent profile to a new name. |
| `--agent-profile-rename NAME NEW_NAME` | Rename an agent profile. |
| `--agent-profile-remove NAME` | Remove an agent profile. |
| `--agent-profile-print-json [NAME...]` | Print stored agent-profile documents as JSON keyed by name; prints all when names are omitted. |
| `--agent-profile-list` | List stored agent profile names and descriptions. |
| `--log-view SESSION` | Display a saved local log session. |
| `--tree-view SESSION` | Display a saved combined Markdown tree report. |
| `--state-print-json [SESSION [TURN] [TYPE...]]` | Print selected saved artifacts as JSON. With no arguments, list artifact types. With a session, turn artifacts default to its latest completed turn; specify `TURN` to inspect another saved turn or checkpoint. Shell output, trace, patch, and agent image artifact types select all matching indexed files; exact indexed filenames are also accepted. |
| `--shell-session-print-json SESSION [TURN]` | Print a saved shell-session response as JSON, optionally for a specific turn. |
| `--remove-expired-data [KEEP_DAYS]` | Delete logs, patches, tree output, and state data older than `KEEP_DAYS`; defaults to `60`. |


Environment variable reference.

| Environment variable | Description |
|----------------------|-------------|
| `OPENAI_API_KEY` | OpenAI-compatible API key; overrides the selected profile's stored key. `--apikey` and `--apikey-from-fd` take precedence over this variable. |
| `EDITOR` | Editor command for `e` prompts, plan editing, patch/shell/agent revisions, and prompt or agent-profile editors; defaults to `vi`. |
| `SHELL` | Executable shell used by `mcec --contain-use-shell` for sandbox testing. |
| `PAGER` | Scroll pager for use with patch review and other modes; recommanded: `less -R`. |

## Command line arguments for `mcec`

`mcec` runs the assistant in a transient systemd user service. It requires Linux, `systemd-run`, and a running systemd user manager that supports the wrapper's sandbox properties.

```text
mcec [CONTAINMENT_OPTIONS...] [--] [MCE_ARGS...]
```
`mcec --contain-help` for containment help, or `mce --help` for assistant help.

| Argument | Description |
|----------|-------------|
| `--contain-write-path PATH`, `-W PATH` | Allow writes to an existing file or directory. May be repeated. |
| `--contain-read-path PATH`, `--contain-read-only-path PATH` | Expose an existing path read-only, including paths otherwise hidden by a private home or private temporary directory. May be repeated. |
| `--contain-bind-read-only SOURCE DESTINATION` | Bind an existing source at a destination and keep it read-only. May be repeated. |
| `--contain-bind-write SOURCE DESTINATION` | Bind an existing source at a writable destination. May be repeated. |
| `--contain-working-directory PATH` | Use an existing directory instead of the current directory. This option's relative path is resolved against the invoking directory. |
| `--contain-home MODE` | Set home visibility to `read-only` (default), `tmpfs`, `inaccessible`, or `off`. Working-directory, runtime, state, and explicit-grant paths are re-exposed as needed. |
| `--contain-state MODE` | Use `persistent` (default), `ephemeral`, or `read-only` state at `~/.local/state/mince`. Ephemeral state is a writable tmpfs without saved configuration or sessions; read-only mode requires an existing state directory. |
| `--contain-private-tmp MODE` | Enable (`on`, default) or disable (`off`) private writable `/tmp` and `/var/tmp`. |
| `--contain-no-private-tmp` | Disable private temporary directories; equivalent to `--contain-private-tmp off`. |
| `--contain-network MODE` | Set networking for the outer service to `host` (default) or `none`. The latter uses a private network namespace and restricts socket creation to `AF_UNIX`; API calls normally require host networking. Separately launched shell services have their own networking settings. |
| `--contain-timeout SECONDS` | Stop the transient service after a positive integer number of seconds. |
| `--contain-trace FILE` | Trace the contained command and its children with `strace`. Relative paths use the contained working directory; the parent directory must exist. Existing trace files are overwritten. Requires `strace`. |
| `--contain-allow-namespaces` | Allow the contained process to create namespaces. Disabled by default because this may weaken filesystem containment. |
| `--contain-use-shell` | Run `$SHELL` instead of the assistant for sandbox testing. `SHELL` must identify an executable; assistant arguments are ignored. |
| `--contain-dry-run` | Print the `systemd-run` command instead of executing the service. Path validation and state-directory setup still occur. |
| `--contain-help` | Show containment help and exit. |
| `--` | Stop wrapper option parsing and pass all remaining arguments to the assistant unchanged. |

`mcec` primarily restricts filesystem writes; it is not complete isolation or a guarantee against data leaks. It does not hide all host files, remove credentials from the environment, or block access to host services through Unix sockets.

With default settings, the outer process has writable private temporary directories and persistent assistant state, plus any explicit write grants. The working directory is not automatically writable. Home-visibility settings can hide paths, but working-directory, runtime, state, and explicitly granted paths are re-exposed as needed.

`--contain-state ephemeral` starts without saved configuration or sessions, so supply credentials and endpoint settings separately. Read-only state prevents operations that need to create or update configuration, sessions, or logs.

`--contain-network` controls the outer service, not the separate shell services. Shell commands can create only Unix sockets by default; `--shell-networking` permits other socket families. Thus `--contain-network none` alone does not restrict the separate shell services.

Use `--contain-dry-run` to inspect the generated command without starting the service. `--contain-use-shell` tests the outer sandbox only.

`--contain-trace FILE` traces the contained assistant or test shell and its children, but not separately launched shell services. Use `--shell-trace` for those commands. Traces may include credentials or file contents; review them before sharing.

## Make targets

The project ships with a **Makefile** that handles both *user* and *system‑wide* installations.
All targets are **idempotent** – running them twice will simply refresh the existing install.

| Target | What it does |
|--------|--------------|
| `make install-user` | Creates a per‑user virtual‑env under `~/.local/share/mince`, installs the Python dependencies, copies the `mince` script, and drops a tiny launcher into `~/.local/bin/mince`. |
| `make uninstall-user` | Removes the user‑local install (launcher, virtual‑env and state directory). |
| `make update-user` | Re‑copies the script, upgrades the virtual‑env’s `pip` and the core packages (`openai`, `tiktoken`). |
| `make install-global` | Performs the same steps as *install‑user* but under `/opt/mince` (code) and `/usr/local/bin/mince` (launcher).  Uses `sudo` when needed. |
| `make uninstall-global` | Deletes the global install and the associated state directory. |
| `make update-global` | Refreshes a global install – identical to *update‑user* but with `sudo`. |
| `make update` | Auto‑detects whether a **user** or **global** install exists and runs the appropriate update target. |
| `make install` | Alias for `install-user` |
| `make shell` | Drops you into a Bash shell with the correct virtual‑env activated (`source …/bin/activate`). Handy for debugging or ad‑hoc runs. |
| `make changelog` | Displays the changelog for the last two weeks or last 20 entries. |
| `make help` | Prints this table and a short description of each target. |


## Tests passed

Last tested: `2026-12-28`

```text
TAP version 13
1..104
ok 1 - prints the built-in configuration offline
ok 2 - migrates legacy configuration into conf without overwriting conflicts
ok 3 - resolves virtual built-in profiles and protects internal profiles
ok 4 - rejects configuration editing without terminal interaction
ok 5 - selects the working directory before loading relative task and context files
ok 6 - schedules startup and per-turn backups and preserves multiple source trees
ok 7 - keeps startup and per-turn backup snapshots distinct within one second
ok 8 - repairs invalid configuration and rejects assignment batches atomically
ok 9 - supports inherited profile overrides
ok 10 - filters tree inputs without an API
ok 11 - processes tree files through a local API
ok 12 - combines shared tree prompts with wildcard, case-insensitive, and compound suffix selection
ok 13 - retries transient tree failures and resumes completed or partially failed results without duplicate work
ok 14 - creates, assigns, and removes prompt-library entries
ok 15 - expands prompt-library references
ok 16 - loads prompt and context files
ok 17 - combines repeated prompts and rereads CLI and configured task files before each turn
ok 18 - preserves original image bytes across task, patch, tree, and resumed requests
ok 19 - lists state artifact types offline
ok 20 - applies patches to multiple files and creates files
ok 21 - inserts patches into empty files
ok 22 - validates patches and preserves line endings
ok 23 - reviews patches interactively without a suffix
ok 24 - handles text and JSON responses from a local API
ok 25 - handles streamed text and buffered reasoning responses
ok 26 - streams text responses to an output file
ok 27 - reconstructs streamed reasoning, replays cached context, and rejects incomplete streams
ok 28 - enables text streaming from configuration
ok 29 - preserves prompt placement and line-number overrides
ok 30 - reports relative file paths without inventing them for external files or stdin
ok 31 - separates system schema instructions from literal schema data
ok 32 - handles custom JSON-schema responses
ok 33 - validates and writes an API patch response
ok 34 - creates API patch files without initial context
ok 35 - records session patch artifacts and reapplies exported JSON
ok 36 - applies deletion and replacement patch ranges
ok 37 - rejects resumed sessions with changed files
ok 38 - executes shell scripts and saves state offline
ok 39 - handles shell follow-up commands and failures
ok 40 - rejects invalid shell follow-ups while preserving accepted output and recording response errors
ok 41 - separates shell execution timeouts from API timeouts
ok 42 - totals shell and agent usage and costs once in stderr and session logs
ok 43 - accepts compound token costs and rejects invalid costs before API requests
ok 44 - traces shell and agent commands into distinct indexed state artifacts
ok 45 - resumes completed shell sessions without an extra request
ok 46 - writes and commits patch changes on a git branch
ok 47 - merges and removes patch branches
ok 48 - rejects invalid patch ranges, content types, endings, and duplicate paths
ok 49 - accepts permissive replacement ranges and string content
ok 50 - applies a saved session patch only once
ok 51 - repairs JSON and controls explicit prompt caching
ok 52 - validates response completion, refusals, and retryable response errors
ok 53 - records failed requests without completing turns and resumes only completed work
ok 54 - selects API keys securely from configuration, environment, and file descriptors
ok 55 - bounds transient API attempts and does not retry permanent failures
ok 56 - disables conflicting task modes for ask requests
ok 57 - ignores standalone patch and shell options in agent mode
ok 58 - revises the last shell command turn after session completion
ok 59 - restricts shell address families and overrides inherited pagers
ok 60 - isolates shell stdin and preserves non-UTF-8 output and exit statuses
ok 61 - refreshes existing agent patch context and loads newly created files without redundant calls
ok 62 - merges touching ranges, removes overlapping patch calls, accepts no-op patches, and ends batches last
ok 63 - bounds loaded file content and expires missing files independently
ok 64 - bounds automatic file refreshes and restores normal retention after file errors
ok 65 - updates persistent agent tasks atomically at capacity
ok 66 - retries invalid agent responses and rejects leading retention and unknown calls
ok 67 - manages agent profiles and replays reasoning across worker delegation
ok 68 - delegates named and default built-in worker profiles without executing their proposals
ok 69 - reviews plans and preserves accepted, rejected, and saved state
ok 70 - navigates patch revisions and applies the selected state turn
ok 71 - resumes indexed and legacy shell output without executing commands again
ok 72 - pins agent file context and extends unpinned context expiry
ok 73 - restores selected agent request-checkpoint history, tasks, file context, and remaining expiry
ok 74 - resumes latest pending agent tool-call suffixes without repeating completed work
ok 75 - restarts explicit agent turns from request checkpoints without retaining discarded results
ok 76 - restores failed agent requests with input reasoning and without double-aging retained context
ok 77 - redacts API keys in configuration output and session logs
ok 78 - writes text and JSON output files without duplicating stdout
ok 79 - estimates tokens and rejects oversized requests before API calls
ok 80 - rejects invalid shell manifests before executing commands
ok 81 - runs agent hooks per turn and omits failed output and stdin
ok 82 - refreshes live file context per turn without overwriting saved snapshots
ok 83 - preserves rejected tool proposals without applying patches or executing commands
ok 84 - revises resumed patches with checksum verification explicitly skipped
ok 85 - honors explicit automatic-agent patch suffixes without modifying source files
ok 86 - rejects task-list overflow atomically and renumbers removal batches
ok 87 - persists encrypted reasoning and replays it when resuming a task
ok 88 - forks resumed session chains at verbatim starting turns and respects inherited cutoffs
ok 89 - distinguishes automatic, reviewed, rejected, and saved agent execution
ok 90 - removes reviewed context by grouped controller IDs before the scheduled turn executes
ok 91 - restores pending context reviews while retaining changed files, newer loads, and newer controller turns
ok 92 - clears stale summary guidance without compacting live context or generating a replacement
ok 93 - uses native summary calls, compacts pinned context, and resumes without immediate redundant reviews
ok 94 - refreshes expired summaries without compacting or double-aging live context
ok 95 - applies scheduled prompt reviews and preserves current, previous, and original prompts across resume
ok 96 - retains deprecated option compatibility with explicit warnings
ok 97 - builds default containment commands and preserves argument boundaries
ok 98 - selects containment state, visibility, network, runtime, and shell modes
ok 99 - resolves, quotes, deduplicates, and orders containment grants and bindings
ok 100 - preserves mapped working directories and exposes explicit grant overrides
ok 101 - forwards nested shell containment grants and respects argument separators
ok 102 - grants requested backup directories and forwards them to nested containment
ok 103 - grants and executes containment tracing without modifying dry-run destinations
ok 104 - rejects invalid containment options and paths before execution
```

## Repository Locations

https://github.com/Southland-Systems/mince

https://codeberg.org/Southland-Systems/mince

## License and Copyright

This project is licensed under the **Apache-2.0 License**

Copyright 2026 Southland Systems, Ontario, Canada

# Local computer control (Phase 2A / 2B)

JARVIS can read and organise files, launch applications, run a fixed set of terminal
commands, and check/start/stop known processes. Every capability is constrained by
configuration, enforced by the same permission gate as every other tool, and treats its
own output as untrusted data.

## The two boundaries

There are two independent checks, and an action has to pass both:

| Boundary | Question | Where | A "no" looks like |
|---|---|---|---|
| **Sandbox / policy** | Is this path / app / program allowed at all? | `fs_sandbox.py`, `applications.py`, `command_policy.py` | a failed tool result the model reads and routes around |
| **Permission gate** | Should this (allowed) action actually happen? | `executor.py` + broker | a confirmation prompt, or a policy denial |

The sandbox/policy decides *what*; the gate decides *whether*. Neither can be talked out
of its answer by the model.

### Per-call risk

Most tools declare one risk level. The command tools span levels: `run_command` is SAFE
for `python --version` and CONFIRM for a program the policy marks consequential. A tool
reports this through `Tool.risk_for(args, context)`, and the executor takes
`max(class risk, risk_for, policy override)` — `risk_for` can only *raise* a call's
risk, never lower it below the class floor, and policy can still raise it further.

## Filesystem sandboxing

Every filesystem tool resolves its path argument through `Sandbox.resolve()` before
doing anything:

1. The text is checked before anything touches the filesystem. A network location
   (`\\host\share\x`, in either slash style, also when tucked behind a folder name as
   `downloads///host/share/x`), a URL, an extended-length or device path (`\\?\`, `\\.\`), an
   NTFS stream name (`x.txt:hidden`) or a control character is **not permitted**. This has
   to come first: `Path.resolve()` on a UNC path opens a network connection (SMB, offering
   the user's Windows credentials) to find out where it points, so the later steps cannot
   be the ones to catch it. A UNC folder the user configured as a root is still reached
   through its label.
2. The path is interpreted. It must start with a **permitted folder label**
   (`downloads/report.pdf`), or be an absolute path that already sits inside one. A bare
   relative path is refused — "relative to what?" has no safe answer.
3. It is resolved with `Path.resolve()`, which collapses `..` segments and follows
   symlinks. The check in step 4 runs against the *real* target, so
   `downloads/../../.ssh/id_rsa` and a symlink pointing at `C:\Windows` both fail.
4. The resolved path must be inside one of the configured roots (case-folded comparison
   on Windows). If it is not, the tool returns a failure and nothing is accessed.
5. For reads, a missing file *outside* the sandbox still reports as "outside the
   sandbox", not "not found" — the model learns nothing about paths it cannot reach.

### Configuring roots

`~/.jarvis/config.toml`:

```toml
[filesystem]
include_project_root = true      # add the JARVIS repo as a root
max_read_bytes = 256000          # read_file truncates past this
max_read_lines = 2000
max_find_results = 200

[filesystem.roots]
documents  = "C:/Users/you/Documents"
downloads  = "C:/Users/you/Downloads"
desktop    = "C:/Users/you/Desktop"
coursework = "D:/School"
```

Defaults (when you configure nothing): `documents`, `downloads`, `desktop` — each only
if it exists on disk — plus `project` (the JARVIS directory). Nothing here is
machine-specific; the defaults are derived from `Path.home()` at load time.

An **empty** `[filesystem.roots]` with `include_project_root = false` disables
filesystem access entirely: the tools stay registered but every call returns
"filesystem access is disabled".

### The tools

| Tool | Risk | Notes |
|---|---|---|
| `list_directory` | SAFE | no path → lists the permitted roots |
| `file_metadata` | SAFE | type, size, mtime; no contents |
| `find_files` | LOW | filename glob, recursive, bounded by `max_find_results` |
| `read_file` | LOW | text only; truncated at the byte/line caps; refuses binary (and points a PDF at `read_pdf`) |
| `read_pdf` | LOW | a PDF's text, a page range at a time; read-only, parsed in a child process; see [Reading PDFs](#reading-pdfs) |
| `ocr_pdf` | LOW | a PDF with **no text layer** (a scan, or text saved as outlines), recognised from page images by Windows OCR, a few pages at a time; local, read-only, contained; only where the OCR support is installed; see [Reading PDFs by OCR](#reading-pdfs-by-ocr) |
| `ingest_document` / `search_document` / `read_document` | LOW | a long PDF read **once** into a task-scoped in-memory index, then searched and read a page at a time; read-only; see [Long documents](#long-documents-search-dont-page) |
| `create_directory` | CONFIRM | `parents=True` |
| `create_file` | CONFIRM | refuses to overwrite |
| `edit_file` | CONFIRM | exact-string replacement in an existing file; refuses an absent or ambiguous match, binary, non-UTF-8, or a file larger than the read cap |
| `rename_file` | CONFIRM | bare new name, same folder |
| `move_file` | CONFIRM | across roots allowed |
| `copy_file` | CONFIRM | files and trees |
| `delete_file` | CONFIRM | **moves to `<root>/.jarvis-trash/`, does not unlink** |

`delete_file` is recoverable by design: the item is timestamped and moved into a trash
folder at the root it came from. Emptying that folder is a manual action.

### Reading PDFs

Coursework arrives as PDF, and `read_file` is text-only on purpose, so `read_pdf` is the one
place a PDF parser runs. It needs no new capability -- it is `READ_FILES`, LOW risk, and a
read-only task contract already allows it -- and it changes nothing:

- **Sandbox first.** The path goes through the same containment as every filesystem tool.
  On top of that a network path (`\\host\share\x.pdf`), a URL, a device path or an NTFS
  stream name is refused *before* the sandbox is asked, because resolving a UNC path can
  itself open a network connection. (The sandbox refuses the same paths for every
  filesystem tool now; this earlier check keeps them out of it entirely and refuses them
  before the permission gate.)
- **Parsed in a child process**, never in JARVIS's own. The child gets a one-variable
  environment (no API keys, no tokens), a neutral working directory and no stdin; JARVIS kills
  it, and anything it started, on a deadline, on a memory ceiling, on runaway output or when the
  call is cancelled -- and re-checks everything it says before using any of it.
- **Text only.** It never renders a page, decodes an image, runs a script or follows a link.
  It does no OCR (that is [`ocr_pdf`](#reading-pdfs-by-ocr), a tool of its own): a scanned or image-only PDF, an encrypted one (JARVIS does not try
  passwords), a damaged one and one over a limit all come back as a **failure that says why**,
  never as an empty success. A document that is *mostly* pictures says so in an extraction
  warning.
- **The text is untrusted content.** The result says so, the agent loop frames it as tool
  output, and any line in it that imitates a frame marker (`--- END TOOL OUTPUT ---`) is made
  inert. It cannot ask for a write: a model that obeys a hostile PDF still meets the same
  task-workspace limit and the same `Allow? [y/N]` prompt as for any other write.

A long document is read a page range at a time: the result says where it stopped and the
`first_page` to continue from.

```toml
[filesystem]
max_pdf_bytes      = 50000000    # bigger files are refused
max_pdf_pages      = 1000        # more pages than this is refused outright, not read in part
pdf_pages_per_call = 25          # pages returned per call
max_pdf_chars      = 30000       # characters returned per call
pdf_timeout_s      = 20.0        # wall-clock ceiling for the parser process
pdf_max_memory_mb  = 1024        # resident-memory ceiling for the parser process
```

`jarvis doctor` has a `pdf reading` row: it starts the reader process exactly as the tool does
and reports the `pypdf` version it can import.

### Reading PDFs by OCR

A print-to-PDF can save its letters as filled outlines, and a scan is a picture: neither has a
text layer, so `read_pdf` reports "no text" (and, where `ocr_pdf` can run, says to use it). `ocr_pdf`
is the tool for those, kept separate from `read_pdf` so a text-layer read can never turn into a
slow guess by accident, and so what a caller gets is labelled by how it was obtained
(`extraction_method: "ocr"`). It is `READ_FILES`, LOW risk, and it changes nothing.

- **Local.** Pages are drawn by `Windows.Data.Pdf` and read by `Windows.Media.Ocr`, the operating
  system's own components, through a pinned Python projection (`pip install -e .[ocr]`, or the
  hash-locked `requirements/ocr-windows.txt`; eight MIT-licensed `winrt-*` wheels, nothing else).
  Nothing is sent anywhere and there is no cloud fallback. It is registered only on Windows with
  those packages installed.
- **Same front door as `read_pdf`.** The sandbox, and the refusal of URLs, network paths, device
  paths and stream names *before* the sandbox is asked.
- **Drawn and recognised in a child process** started suspended, put in a Windows *job object*
  (a cap on how many processes may exist, a job memory limit, a per-process CPU limit,
  kill-on-close) and only then resumed; if the job cannot be built the worker is not run at all.
  On top of that JARVIS's own deadline, memory poll, output cap and cancellation, which kill the
  whole tree. The child gets a three-variable environment (`SYSTEMROOT` and a per-call scratch
  `TEMP`/`TMP`), no stdin, no shell and no network module; it writes nothing but its one line of
  output, and the scratch folder is deleted after the call. A job object does **not** stop a
  compromised worker reading files as the user or opening a socket -- that boundary would need an
  AppContainer, which is not built; what it removes is the ability to become bigger, longer-lived
  or more numerous than the limits say.
- **Bounded on every axis:** file size, page count, pages and characters per call, the pixels of
  any one page and of the whole call, wall-clock, memory. A page that claims to be a poster is
  drawn smaller, or refused, never allocated.
- **A slice at a time.** `start_page`/`end_page`; at most `ocr_pages_per_call` pages and
  `max_ocr_chars` characters per call, and the result names the `start_page` to continue from. A
  58-page brief is not put in front of a model whole: a task keeps only the head of each tool
  result from one step to the next, so the tool returns a compact header (range, warnings, a
  per-page index) first, and the caller reads the parts it needs.
- **Honest about quality.** Windows OCR gives no confidence, so none is invented. Each page carries
  measured signals -- how much of it is ordinary words, whether two resolutions agree, how much of
  its ink is *not* text -- and the result turns them into warnings: a figure is not read; a table
  was rebuilt row by row (column alignment is approximate); two columns were read one after the
  other; a page had to be turned; a page reads like code or noise; a page was drawn smaller. A
  result with no text is a **failure** that says so.
- **The text is untrusted content**, and worse, text a recogniser may have got wrong. It goes
  through the same tool-output and task-facts frames as any other stranger's words, and nothing
  about the tool gives it authority: a hostile page's "ignore your instructions" is text.

```toml
[filesystem]
ocr_enabled           = true
ocr_language          = "en-US"      # a Windows OCR language pack; falls back to the user's languages
ocr_dpi               = 200          # 100-400; lowered per page to stay within the pixel budget
ocr_pages_per_call    = 6
max_ocr_chars         = 10000        # characters returned per call
max_ocr_pixels        = 12000000     # one page
max_ocr_total_pixels  = 48000000     # one call
ocr_timeout_s         = 60.0
ocr_max_memory_mb     = 1024         # a job limit the kernel enforces
```

`jarvis doctor` has an `ocr` row: it asks a child started exactly as the tool starts it which OCR
languages Windows has, and warns (with the fix) when the support is not installed or the
configured language has no pack.

### Long documents: search, don't page

A 58-page unit is ~180,000 characters once recognised. A tool result is bounded, a task carries
only 1,200 characters of any result from one step to the next and makes about a dozen tool calls,
so such a document can neither be paged through (24 `ocr_pdf` calls) nor put in front of a model.
The three document tools read it **once** and retrieve from it:

```
ingest_document -> search_document (queries) -> read_document (pages) -> the step's own conclusion
```

- **`search_document`** takes `query` or up to six `queries` in one call and returns a few bounded
  excerpts per query -- each tagged with its page, its section heading and how the page was read
  (`ocr` or `text_layer`), under a header naming the document (path, id, hash prefix, page count).
  It reads the document into the index on first use, so the model never has to remember to ingest.
  `first_page`/`last_page` narrow it and `cursor` continues a long list; the order is deterministic.
  A search that matches nothing is an *empty finding*, not a failure.
- **`read_document`** returns named pages (or a range) from the index, bounded, with `offset` to
  continue a cut page. **`ingest_document`** reports the document's identity, coverage, warnings and
  an outline of its headings, and continues a read that stopped at its time budget.
- **Retrieval is deterministic lexical ranking** (BM25 over ~450-character passages, plus how many
  of the query's words appear together, exact phrases, and section headings) -- not embeddings, and
  not the memory system. Coursework is never written to SQLite, to a file, or to long-term memory.
- **Task-scoped and in memory only.** Documents are held under the task that read them (`task:<id>`;
  `session:<id>` for a direct call outside a task) and released the moment the task's run returns --
  on completion, failure, cancellation, timeout, a provider error, or a question waiting for you.
  A resumed task simply reads the document again.
- **The file is the identity.** Its SHA-256 is taken before reading and checked after every slice
  and again on every search or read; a file that changed is refused (`changed`), never served from
  the copy, and the next call reads the current file under its new identity.
- **The same boundaries as `read_pdf` and `ocr_pdf`.** The path goes through the sandbox (network
  paths, URLs, device paths and stream names refused first), and all reading is done by the same
  supervised child processes -- the text layer via pypdf, otherwise OCR in a job object. Nothing new
  can reach a file, an address or a process.
- **Bounded, and no global limit is raised.** A result is at most `result_chars` (below the OCR
  tool's own 10,000), an excerpt at most `excerpt_chars`, a read at most `max_read_pages` pages; a
  document at most `max_pages` pages and `max_chars` characters; one call's reading at most
  `ingest_budget_s` seconds (a longer document is continued by the next call).
- **The text is untrusted content.** Every result says so, the agent loop frames it as tool output,
  and nothing in it is evidence or an identifier: the tools' evidence is *which file*, never what it
  said.

```toml
[documents]
enabled                 = true
max_pages               = 400          # a longer document is refused
max_chars               = 2000000      # per document; past it ingestion stops and says so
max_chars_per_scope     = 4000000
max_documents_per_scope = 4
max_scopes              = 8
ttl_s                   = 1800.0       # an untouched scope (a direct call outside a task) expires
ingest_budget_s         = 90.0         # reading done inside one call (58 OCR pages ~ 35-45 s)
ingest_pages_per_slice  = 12
ingest_slice_chars      = 60000        # per worker slice; goes into the index, never to the model
result_chars            = 8000         # the most a search or read returns
excerpt_chars           = 700
default_results         = 5
max_results             = 10
max_queries             = 6
max_read_pages          = 6
```

`jarvis doctor` has a `documents` row reporting the index and its limits.

## Application launching

`open_application` takes exactly one argument: the spoken name of an app. It is looked
up (case-insensitively) in `[applications.allowed]`. If it is not a key there, nothing
runs and the tool reports the available names.

```toml
[applications.allowed]
"vs code" = "code"
chrome    = "C:/Program Files/Google/Chrome/Application/chrome.exe"
notepad   = "notepad"
terminal  = ["wt", "-w", "0"]     # list form: fixed arguments a human wrote
```

- A **bare name** is resolved against `PATH` with `shutil.which`.
- An **absolute path** must point at a real file.
- A **relative path** is refused.
- Arguments the model supplies never reach the process — only the fixed arguments in the
  list form. There is no `command` parameter and no shell (`subprocess.Popen` with an
  argv list), so free text cannot become execution.
- The child is spawned detached and window-less: no console flash, and it outlives
  JARVIS.

Risk is CONFIRM. To stop confirming a specific app, add its name to
`permissions.auto_approve` — the same audited escape hatch every tool uses. `FORBIDDEN`
in `permissions.overrides` disables one outright.

## Terminal and process control (Phase 2B)

Three tools, one config section (`[commands]`), and **no shell, ever**. Every command
is an argv list handed to `subprocess.run` — there is no command line for `;`, `&&`,
`|`, `$(...)` or backticks to be interpreted in. `run_command` cannot be given a
"command string"; it takes a program name and a list of arguments, each checked.

### Why no arbitrary shell

Passing model-generated text to `powershell -Command` or `cmd /c` is exactly the
capability that turns a confused or prompt-injected model into a remote shell. There is
no policy that makes an arbitrary shell string safe to run, so JARVIS does not have one.
Shell interpreters (`cmd`, `powershell`, `pwsh`, `bash`, …) are refused as command
targets even if you add them to the allowlist. If you need a specific shell one-liner,
wrap it in a `.ps1`/script yourself and add *that script* as a program with fixed args.

### `run_command` — allowlisted program + vetted arguments

```toml
[commands]
default_timeout_s = 15
max_timeout_s = 120           # hard ceiling; a call asking for more gets this
max_output_bytes = 200000     # output past this is dropped before the model sees it
max_output_lines = 400

[commands.programs.git]
executable = "git"            # bare name (PATH) or absolute path; never .bat/.cmd
risk = "low"
arg_patterns = [              # every argument must fully match one of these
  "(status|log|diff|show|branch|remote)",
  "--(oneline|stat|staged)",
  "-(s|n|\\d{1,4})",
]

[commands.programs.pytest]
executable = "python"
fixed_args = ["-m", "pytest"] # always prepended; the model cannot change them
allow_any_args = true         # skip the pattern check (control chars still refused)
risk = "confirm"
```

- **The program must be a key here.** An executable the model names that is not in
  `[commands.programs]` does not run.
- **An allowlisted executable does not mean free arguments.** Each argument must fully
  match one of `arg_patterns` (anchored), unless `allow_any_args = true`. Control
  characters (newlines, NULs) are refused unconditionally, always.
- **`python` / `py` resolve to JARVIS's own interpreter**, so a task runs in the
  project's virtual environment rather than whatever is first on PATH.
- **A permanent refusal list** — `shutdown`, `diskpart`, `format`, `bcdedit`,
  `vssadmin`, `reg`, `rundll32`, `certutil`, `netsh`, `del`, `rmdir`, and similar —
  cannot be run even if you add them to the allowlist. This is FORBIDDEN, for
  executables.

Shipped defaults: `git` (read-only subcommands), `python` (`--version` only), `where`,
`whoami`. Everything that writes is opt-in.

### `run_task` — named project commands

```toml
[commands.tasks.tests]
command = ["python", "-m", "pytest", "-q"]   # fully fixed; nothing for the model to inject
risk = "low"
timeout_s = 120
description = "the test suite"
```

`run_task(task="tests")` is the safe path for "run the tests" / "run lint" / "run
doctor". The argument vector is fixed by configuration. Shipped defaults: `tests`,
`lint`, `typecheck`, `doctor`. An optional `cwd` (sandbox-resolved, must exist) runs the
fixed command in another permitted folder — e.g. the tests of an assignment JARVIS just
prepared — without letting the model change the command itself.

### `manage_process` — check / start / stop

```toml
[commands.processes.ollama]
match = ["ollama.exe", "ollama app.exe"]   # image names that count as "ollama"
start = ["ollama", "serve"]                # detached launch (reuses open_application's spawner)
may_stop = true                            # must be explicit before stop will work
```

- `check` (SAFE) — is it running, and which PIDs.
- `start` (CONFIRM) — launches `start` detached and window-less; a no-op if already up.
- `stop` (CONFIRM) — terminates matching processes, but only if `may_stop = true`, and
  **never** a protected system process (`lsass.exe`, `csrss.exe`, `winlogon.exe`, … and
  JARVIS's own interpreter) even if a rule names one.

### Working directory

`run_command`'s `cwd` (and a task's `cwd`) is resolved through the **Phase 2A
filesystem sandbox** — it must be an existing directory inside a permitted root.
Traversal (`project/../..`), unknown locations, and files-not-directories are all
refused. The default is the `project` root.

### Timeouts and output

Every command has a timeout, clamped to `[1, max_timeout_s]`. A request for a huge
timeout gets the ceiling — the model cannot buy a longer run that way. A process still
running at the timeout is killed and reaped by `subprocess.run`; the result carries
`timed_out: true`. Output is written to temp files (no pipe deadlock, no half-gigabyte
into memory) and truncated to `max_output_bytes` / `max_output_lines` before the model
sees it, with a `truncated` flag. Commands run on a worker thread, so a long `pytest`
never freezes the CLI or the desktop UI.

The result the model receives: `exit_code`, `stdout`, `stderr`, `duration_s`,
`timed_out`, `truncated`. A non-zero exit is a *successful tool call reporting a failed
command* — the model needs the output to reason about it. Only an inability to start at
all (unknown program, bad cwd, refused argument) is a tool failure.

### Risk classification

| Situation | Risk | Why |
|---|---|---|
| `python --version`, `where`, `whoami` | SAFE | read-only, no state change a person would notice |
| `git status`, `run_task` for tests/lint/doctor | LOW | read-only or trivially repeatable project inspection |
| a program/task the policy marks `risk = "confirm"`; `manage_process` start/stop | CONFIRM | starts processes, installs, mutates, or stops things |
| `shutdown`, `diskpart`, `format`, shells, arbitrary-shell strings | FORBIDDEN | no acceptable failure mode; refused by the permanent list, not configurable |

Even if the model asserts an action is safe, the executor uses the tool's and policy's
declared risk. The model's opinion is not an input.

## Verifying

`jarvis doctor` reports the filesystem roots, the application allowlist, and the command
policy (program/task/process counts, and any executable that does not resolve).
`jarvis tools` lists every tool with its class risk and gate behaviour — the command
tools show as SAFE (their floor) with a note that the effective risk is per-call.

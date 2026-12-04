"""The command line.

Four commands, each of which corresponds to a way you would actually use this:

    jarvis doctor   what is installed, what is missing, how to fix it
    jarvis chat     talk to him by typing -- no microphone, no models
    jarvis listen   the full voice loop
    jarvis tools    what he can do, and what each thing would require approval for
    jarvis memory   what he knows about you

``chat`` exists as a first-class command rather than a debug affordance. Voice adds
latency and ambiguity to every interaction, and when something is wrong you want to
know whether it is the ears or the brain. Being able to take audio out of the equation
is worth having permanently.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from datetime import datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from jarvis.app import (
    Application,
    build_application,
    build_capabilities,
    build_voice_pipeline,
)
from jarvis.config.settings import Settings, load_settings
from jarvis.core.agent.loop import new_session_id
from jarvis.core.permissions.policy import PermissionPolicy
from jarvis.core.permissions.risk import CONFIRMATION_THRESHOLD, RiskLevel
from jarvis.runtime.console_input import console_input
from jarvis.runtime.errors import JarvisError
from jarvis.runtime.logging import configure_logging
from jarvis.ui.console import ConsoleRenderer
from jarvis.ui.doctor import FAIL, OK, WARN, run_checks

if TYPE_CHECKING:  # imported for typing only; the google extra stays optional at runtime
    from jarvis.google.clientsetup import ClientDescription

app = typer.Typer(
    name="jarvis",
    help="A voice-driven, tool-using desktop agent.",
    no_args_is_help=True,
    add_completion=False,
    # Our own errors already say what went wrong and how to fix it. A rendered
    # traceback on top of that buries the useful sentence in forty lines of frames.
    pretty_exceptions_enable=False,
)
console = Console()
log = logging.getLogger("jarvis.cli")

_STATUS_STYLE = {OK: "green", WARN: "yellow", FAIL: "red"}
_STATUS_MARK = {OK: "ok", WARN: "warn", FAIL: "FAIL"}


def _use_utf8_output() -> None:
    """Stop the Windows console codepage from crashing the CLI.

    A fresh Windows console is cp1252, which cannot encode the arrows, tick marks and
    typographic quotes used in output here -- so printing a diagnostic table raises
    UnicodeEncodeError and takes the process with it. The same happens when output is
    piped. Reconfiguring to UTF-8 with ``errors="replace"`` means the worst case is a
    substituted character rather than a crash, which is the right way round.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue  # not a TextIOWrapper (captured in a test, say); nothing to do
        # A stream that refuses to be reconfigured is not worth failing over.
        with contextlib.suppress(ValueError, OSError):
            reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    """Console entry point.

    Wraps the Typer app so a ``JarvisError`` reaching the top level is printed as the
    message and remedy it already carries, rather than as a stack trace. Anything else
    still raises: an unexpected exception is a bug, and hiding it would not help.
    """
    _use_utf8_output()
    try:
        app()
    except JarvisError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        console.print("[dim]Run `jarvis doctor` for a full picture.[/]")
        raise SystemExit(1) from exc


def _overrides(llm: str | None, verbose: bool) -> dict[str, object]:
    """Turn CLI flags into settings overrides, at the highest priority."""
    overrides: dict[str, object] = {}
    if llm:
        # Naming a provider means using it. Routing is switched off for this run, or
        # `--llm scripted` -- the documented way to try JARVIS with no API key at all --
        # would quietly be answered by whatever the router preferred instead.
        overrides["llm"] = {"provider": llm}
        overrides["router"] = {"enabled": False}
    if verbose:
        overrides["logging"] = {"level": "DEBUG"}
    return overrides


def _note_resumable_task(application: Any) -> None:
    """One line if a task from a previous process did not finish. Runs nothing."""
    try:
        pending = application.resumable_task()
    except Exception:
        return
    if pending is None:
        return
    done = len([s for s in pending.steps if s.status.finished])
    console.print(
        f"[yellow]A task from a previous session was interrupted[/] "
        f"({done}/{len(pending.steps)} step(s) done): {escape(pending.objective[:70])}\n"
        "[dim]Ask me to continue it, or run `jarvis task resume`.[/]\n"
    )


@app.command()
def doctor(
    llm: str | None = typer.Option(None, help="Check as if this LLM provider were configured."),
) -> None:
    """Report what is working and what needs setting up."""
    settings = load_settings(**_overrides(llm, verbose=False))
    settings.ensure_dirs()

    table = Table(title="JARVIS diagnostics", show_lines=False, header_style="bold")
    table.add_column("check", style="bold")
    table.add_column("status")
    table.add_column("detail")

    checks = run_checks(settings)
    for check in checks:
        style = _STATUS_STYLE[check.status]
        # Details and fixes contain things like `pip install -e ".[voice]"`, which Rich
        # would otherwise read as markup and swallow. Escape, do not trust.
        table.add_row(
            check.name, f"[{style}]{_STATUS_MARK[check.status]}[/]", escape(check.detail)
        )
    console.print(table)

    fixes = [check for check in checks if check.fix]
    if fixes:
        console.print("\n[bold]To fix:[/]")
        for check in fixes:
            console.print(f"  [dim]{escape(check.name)}:[/] {escape(check.fix)}")

    failures = sum(1 for check in checks if check.status == FAIL)
    if failures:
        console.print(f"\n[red]{failures} check(s) failed.[/]")
        raise typer.Exit(code=1)
    console.print("\n[green]Ready.[/]")


@app.command()
def chat(
    llm: str | None = typer.Option(None, help="gemini | ollama | scripted"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show timings and tool detail."),
) -> None:
    """Talk to JARVIS by typing. No microphone or models required."""
    asyncio.run(_chat(llm, verbose))


async def _chat(llm: str | None, verbose: bool) -> None:
    try:
        application = build_application(load_settings(**_overrides(llm, verbose)))
    except JarvisError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    renderer = ConsoleRenderer(console, verbose=verbose)
    renderer.attach(application.bus)

    session_id = new_session_id()
    console.print(
        f"[dim]session {session_id} · {getattr(application.llm, 'name', '?')}"
        f"/{getattr(application.llm, 'model', '?')} · {len(application.registry)} tools"
        "\nType your message, or Ctrl+C to leave.[/]\n"
    )
    _note_resumable_task(application)

    try:
        # One bracket for the whole session: memory's record of it and the two
        # lifecycle events describing it open and close together, so neither can
        # happen without the other, however this block ends (F-7).
        async with application.session(session_id, label="chat"):
            await _chat_turns(application, session_id)
    finally:
        renderer.detach()
        application.close()
        console.print("\n[dim]Goodbye.[/]")


async def _chat_turns(application: Application, session_id: str) -> None:
    """Read a line, run a turn, repeat. Prints nothing itself.

    Every route publishes its answer as `AgentReplyReady` and every fault as
    `TurnFailed`, and the `ConsoleRenderer` the caller attached draws both -- so
    printing `result.error` here would show a failed task's honest answer twice, once
    as the reply and once as an error (F-1).
    """
    while True:
        try:
            # Through the shared reader rather than a bare thread: an approval prompt
            # that timed out earlier may still own stdin, and starting a second reader
            # is what used to make the next message disappear into it (F-6).
            answer = await console_input.ask(
                "[bold white]you:[/] ", reader=console.input
            )
            user_text = answer or ""
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text.strip():
            continue
        if user_text.strip().lower() in {"exit", "quit", "/q"}:
            break
        await application.agent.run(user_text, session_id)


@app.command()
def listen(
    llm: str | None = typer.Option(None, help="gemini | ollama | scripted"),
    trigger: str | None = typer.Option(
        None, "--trigger", help="wake | console  (console = press Enter to talk)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the full voice loop: wake word, speech, reasoning, spoken reply."""
    asyncio.run(_listen(llm, trigger, verbose))


async def _listen(llm: str | None, trigger: str | None, verbose: bool) -> None:
    overrides = _overrides(llm, verbose)
    if trigger:
        overrides["wake"] = {"provider": trigger}

    try:
        application = build_application(load_settings(**overrides))
        pipeline = build_voice_pipeline(application)
    except JarvisError as exc:
        console.print(f"[red]{exc}[/]")
        console.print("[dim]Run `jarvis doctor` for a full picture.[/]")
        raise typer.Exit(code=1) from exc

    renderer = ConsoleRenderer(console, verbose=verbose)
    renderer.attach(application.bus)

    session_id = new_session_id()
    mode = application.settings.wake.provider
    console.print(
        f"[dim]session {session_id} · trigger: {mode}"
        + (" — say “Hey Jarvis”" if mode == "wake" else "")
        + "\nCtrl+C to stop.[/]\n"
    )
    _note_resumable_task(application)

    try:
        # See `jarvis chat`: one bracket owns the session's memory record and its two
        # lifecycle events, so a Ctrl-C closes both or neither (F-7).
        async with application.session(session_id, label="voice"):
            try:
                await pipeline.run_forever(session_id)
            except KeyboardInterrupt:
                pass
            except JarvisError as exc:
                console.print(f"[red]{exc}[/]")
    finally:
        pipeline.stop()
        renderer.detach()
        application.close()
        console.print("\n[dim]Standing down.[/]")


@app.command()
def tools() -> None:
    """List the tools JARVIS has, and what each would require to run."""
    # Deliberately not build_application(): inspecting the tool list must work before
    # you have an API key, which is exactly when you are most likely to want it.
    application = build_capabilities()
    try:
        table = Table(title="Registered tools", header_style="bold")
        table.add_column("tool", style="bold")
        table.add_column("risk")
        table.add_column("approval")
        table.add_column("description")

        # Resolved through the real policy object, so this table cannot disagree with
        # what the executor will actually do.
        from jarvis.tools.base import Tool

        policy = PermissionPolicy(application.settings.permissions)
        has_per_call = False
        for tool in application.registry.all():
            effective = policy.resolve(tool.name, tool.risk)
            # A tool that overrides risk_for decides its real risk per call; the table
            # can only show the floor, so it flags that rather than implying "safe".
            per_call = type(tool).risk_for is not Tool.risk_for
            if effective is RiskLevel.FORBIDDEN:
                gate = "never runs"
            elif per_call:
                gate = "per call"
            elif policy.is_auto_approved(tool.name, effective):
                gate = "pre-approved"
            elif effective >= CONFIRMATION_THRESHOLD:
                gate = "asks first"
            else:
                gate = "no"
            risk_text = f"{effective}+" if per_call else str(effective)
            has_per_call = has_per_call or per_call
            table.add_row(
                tool.name, risk_text, gate, tool.description.split(".")[0] + "."
            )
        console.print(table)
        if has_per_call:
            console.print(
                "[dim]+  risk is decided per call from the command policy; the value "
                "shown is the lowest it can be.[/]"
            )
    finally:
        application.close()


@app.command()
def route(
    text: str = typer.Argument(..., help="A sample utterance."),
    no_tools: bool = typer.Option(
        False, "--no-tools", help="Classify as if no tools were loaded."
    ),
    image: bool = typer.Option(False, "--image", help="Pretend an image is attached."),
) -> None:
    """Show which path an utterance takes, and why. Phase 8A. Makes no model call.

    The four paths are casual conversation, a direct tool turn, a planned multi-step
    task, and the assignment workflow. Tool availability never changes the choice --
    pass --no-tools to see that the decision is the same either way.
    """
    from jarvis.core.agent.route import decide_route
    from jarvis.tools.builtin import builtin_tools
    from jarvis.tools.registry import ToolRegistry

    settings = load_settings()
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=settings.memory.enabled))
    schemas = None if no_tools else registry.schemas()

    decision = decide_route(
        text, tools=schemas, planning_enabled=settings.planner.enabled
    )
    profile = decision.profile

    console.print(f"[bold]utterance[/]: {text}")
    console.print(
        f"[bold]route[/]: {decision.kind.value}  [dim]({decision.reason})[/]"
    )
    why = profile.why
    if decision.reason == "about_your_own_data":
        # The family classifier read this as conversation and the route disagreed, on
        # the grounds that the request names the user's own data. Printing the family's
        # original reasoning here unchanged would have the command contradict the line
        # directly above it (Phase 9A).
        why = "read as conversation, but the request names your own data"
    console.print(f"[bold]model family[/]: {profile.kind.value}  [dim]({why})[/]")
    console.print(f"[bold]needs[/]: {profile.requirements.describe()}")

    handler = {
        "casual": "the direct loop -- a fast model, no planner",
        "direct_tool": "the direct loop -- tool-capable model, bounded tool calls",
        "planned_task": "the Phase 6B planner and verified runner",
        "assignment": "the Phase 7 assignment coordinator and workbench",
    }[decision.kind.value]
    console.print(f"[bold]handled by[/]: {handler}")

    if not no_tools:
        same = decide_route(text, tools=None, planning_enabled=settings.planner.enabled)
        if same.kind is not decision.kind:  # pragma: no cover - must never happen
            console.print(
                f"[red]warning[/]: route changes to {same.kind.value} without tools -- "
                "tool availability is leaking into the intent decision."
            )
        else:
            console.print("[dim]same route with no tools loaded.[/]")


@app.command()
def memory(
    search: str | None = typer.Option(None, "--search", "-s", help="Rank memories by a query."),
    kind: str | None = typer.Option(None, "--type", "-t", help="Only this memory type."),
    forget: str | None = typer.Option(None, "--forget", help="Deactivate a memory by its id."),
    why: str | None = typer.Option(None, "--why", help="Show the history of a memory id."),
    limit: int = typer.Option(30, help="Maximum memories to show."),
) -> None:
    """Show, search, explain, or delete what JARVIS remembers about you."""
    application = build_capabilities()
    try:
        if application.memory is None:
            console.print("[yellow]Memory is disabled in settings.[/]")
            raise typer.Exit(code=1)
        mem = application.memory

        if forget:
            console.print(
                f"[green]Deactivated {forget}[/]"
                if mem.forget_memory(forget)
                else f"[yellow]No active memory with id {forget}[/]"
            )
            return

        if why:
            events = mem.memory_history(why)
            record = mem.get_memory(why)
            if record is None and not events:
                console.print(f"[yellow]No memory with id {why}[/]")
                return
            if record is not None:
                console.print(f"[bold]{record.content}[/]  [dim]({record.type.value})[/]")
            for event in events:
                when = _dt_from_ts(event["ts"])
                console.print(f"  [dim]{when}[/]  {event['event']}  {event.get('detail') or ''}")
            return

        if search:
            hits = mem.recall(search, max_count=limit, max_chars=100_000)
            records = [hit.record for hit in hits]
        else:
            records = mem.list_memories(type=kind, active=True, limit=limit)
        if not records:
            console.print("[dim]Nothing remembered yet.[/]")
            return

        table = Table(title="Long-term memory", header_style="bold")
        table.add_column("id", style="dim")
        table.add_column("type", style="cyan")
        table.add_column("memory")
        table.add_column("conf", style="dim")
        table.add_column("imp", style="dim")
        for record in records:
            table.add_row(
                record.id[:8],
                record.type.value,
                record.content,
                record.confidence.value,
                str(record.importance),
            )
        console.print(table)
    finally:
        application.close()


def _dt_from_ts(ts: object) -> str:
    import datetime as _dt

    return (
        _dt.datetime.fromtimestamp(float(str(ts)))
        .astimezone()
        .strftime("%Y-%m-%d %H:%M")
    )


# --- google ----------------------------------------------------------------
# A sub-app rather than three top-level commands: connecting an account is its own
# small domain, and `jarvis google --help` should list what you can do with it.

google_app = typer.Typer(
    name="google",
    help="Connect a Google account. Phase 3A: authentication only.",
    no_args_is_help=True,
)
app.add_typer(google_app)


def _google_service() -> tuple[object, object]:
    """Build the auth service against the real database. Returns (service, closer)."""
    from jarvis.google.service import GoogleAuthService
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)

    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    service = GoogleAuthService(settings, store=memory.store if memory else None)
    return service, memory


#: Printed wherever the two Google accounts involved could be confused for each other.
#: They are independent, and the failure mode when someone assumes otherwise is silent:
#: a token stored for the wrong identity, and an empty course list with no error.
_ACCOUNT_DISTINCTION = (
    "The Google account that owns the Cloud project is not the account JARVIS reads. "
    "Sign in as the account whose Classroom you want."
)


@google_app.command("setup")
def google_setup(
    source: str | None = typer.Option(
        None, "--from", help="Path to the client_secret JSON downloaded from Google."
    ),
    check: bool = typer.Option(
        False, "--check", help="Validate what is configured; change nothing."
    ),
) -> None:
    """Install the OAuth client so `login` has something to sign in with.

    The one manual step Google leaves is downloading a "Desktop app" OAuth client from
    the Cloud console -- there is no API that creates one. This command does everything
    on the near side of that: it finds the download, checks it is the right kind of
    client, copies it somewhere the filesystem tools cannot reach, and writes the single
    line of configuration that points at it.

    It never prints a client secret, and the client id only ever appears masked.
    """
    from jarvis.google import clientsetup
    from jarvis.google.errors import GoogleAuthError
    from jarvis.google.service import GoogleAuthService

    settings = load_settings()
    settings.ensure_dirs()

    service = GoogleAuthService(settings)
    if service.is_configured() and source is None:
        described = _describe_configured(settings)
        console.print("[green]An OAuth client is already configured.[/]")
        if described is not None:
            _print_client_table(described)
        console.print(f"\n[dim]{escape(_ACCOUNT_DISTINCTION)}[/]")
        console.print("[dim]Next:[/] jarvis classroom login")
        return

    if source is not None:
        candidate = Path(source).expanduser()
        if not candidate.is_file():
            console.print(f"[red]No file at {escape(str(candidate))}.[/]")
            raise typer.Exit(code=1)
    else:
        discovery = clientsetup.discover(settings)
        if discovery.found is None:
            console.print("[yellow]No OAuth client credential found.[/]")
            console.print("\n[bold]Looked in:[/]")
            for directory in discovery.searched:
                console.print(f"  [dim]{escape(str(directory))}[/]")
            if discovery.candidates:
                console.print("\n[bold]Rejected:[/]")
                for bad in discovery.candidates:
                    why = clientsetup.describe_file(bad).summary()
                    console.print(f"  [dim]{escape(bad.name)} — {escape(why)}[/]")
            console.print(
                "\n[bold]What to do:[/] in console.cloud.google.com > APIs & Services "
                "> Credentials, create an OAuth client with application type "
                "[bold]Desktop app[/], download its JSON, then run this command again "
                "(or pass --from <path>)."
            )
            raise typer.Exit(code=1)
        candidate = discovery.found
        console.print(f"[dim]Found {escape(candidate.name)} in {escape(str(candidate.parent))}.[/]")

    described = clientsetup.describe_file(candidate)
    if check:
        _print_client_table(described)
        raise typer.Exit(code=0 if described.valid else 1)

    try:
        installed, described = clientsetup.install(settings, candidate)
        changed = clientsetup.point_env_at_client(Path(".env").resolve())
    except GoogleAuthError as exc:
        console.print(f"[red]{escape(exc.message)}[/]")
        if exc.remediation:
            console.print(f"[dim]{escape(exc.remediation)}[/]")
        raise typer.Exit(code=1) from None

    console.print(f"[green]OAuth client installed.[/] [dim]{escape(str(installed))}[/]")
    if changed:
        console.print("[dim]Pointed .env at it. Nothing secret was written there.[/]")
    _print_client_table(described)
    console.print(f"\n[dim]{escape(_ACCOUNT_DISTINCTION)}[/]")
    console.print("[bold]Next:[/] jarvis classroom login")


def _describe_configured(settings: Settings) -> ClientDescription | None:
    """Describe whichever credential source is actually in force, without reading a secret."""
    from jarvis.google import clientsetup

    configured = settings.google.client_secrets_file
    if configured is not None:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = settings.paths.home / path
        return clientsetup.describe_file(path)
    if settings.google_client_id:
        return clientsetup.describe_payload(
            {
                "installed": {
                    "client_id": settings.google_client_id,
                    "client_secret": "present",
                }
            }
        )
    return None


def _print_client_table(described: ClientDescription) -> None:
    """Render a :class:`ClientDescription`. Every field on it is safe to print."""
    table = Table(title="OAuth client", header_style="bold", show_header=False)
    table.add_column("field", style="bold")
    table.add_column("value")
    table.add_row("valid", "[green]yes[/]" if described.valid else "[red]no[/]")
    if described.masked_client_id:
        table.add_row("client id", escape(described.masked_client_id))
    if described.project_id:
        table.add_row("cloud project", escape(described.project_id))
    if described.project_number:
        table.add_row("project number", escape(described.project_number))
    table.add_row("type", escape(described.client_type or "unknown"))
    table.add_row("secret", "present" if described.has_secret else "[red]missing[/]")
    if described.path is not None:
        table.add_row("file", escape(str(described.path)))
    console.print(table)
    for problem in described.problems:
        console.print(f"[red]• {escape(problem)}[/]")


@google_app.command("status")
def google_status() -> None:
    """Show whether a Google account is connected, and how healthy it is.

    Prints identity, scopes and token health. Never prints a token or a secret --
    there is nothing on :class:`AuthStatus` that could carry one.
    """
    from jarvis.google.types import AuthState

    settings = load_settings()
    service, memory = _google_service()
    try:
        status = service.status()  # type: ignore[attr-defined]

        colour = {
            AuthState.AUTHENTICATED: "green",
            AuthState.TOKEN_EXPIRED: "yellow",
            AuthState.DISABLED: "dim",
            AuthState.NOT_CONFIGURED: "yellow",
            AuthState.NOT_AUTHENTICATED: "yellow",
        }.get(status.state, "red")

        described = _describe_configured(settings)

        table = Table(title="Google account", header_style="bold", show_header=False)
        table.add_column("field", style="bold")
        table.add_column("value")
        table.add_row("state", f"[{colour}]{status.state.value}[/]")
        # The Cloud project first, then the account -- in that order, because they are
        # routinely different Google accounts and the table should say so before anyone
        # has a chance to assume otherwise.
        if described is not None and described.project_number:
            table.add_row(
                "cloud project",
                escape(described.project_id or f"project {described.project_number}"),
            )
            table.add_row("oauth client", escape(described.masked_client_id))
        if status.identity is not None:
            table.add_row("signed in as", escape(status.identity.label()))
            if status.identity.display_name:
                table.add_row("name", escape(status.identity.display_name))
            table.add_row("id", escape(status.identity.account_id))
            table.add_row(
                "account type",
                f"Workspace ({escape(status.identity.hosted_domain)})"
                if status.identity.is_workspace
                else "personal Google account",
            )
        if status.scopes:
            table.add_row("scopes", escape("\n".join(status.scopes)))
        if status.connected_at:
            table.add_row("connected", _dt_from_ts(status.connected_at))
        if status.last_refresh_at:
            table.add_row("last refresh", _dt_from_ts(status.last_refresh_at))
        if status.expires_at:
            table.add_row("token expires", _dt_from_ts(status.expires_at))
        if status.detail:
            table.add_row("detail", escape(status.detail))
        console.print(table)

        if status.remediation:
            console.print(f"\n[dim]To fix:[/] {escape(status.remediation)}")
        if status.state is AuthState.NOT_CONFIGURED:
            console.print("[dim]Run `jarvis google setup` to install an OAuth client.[/]")
        elif status.state is AuthState.NOT_AUTHENTICATED:
            # `google login` grants identity scopes only, which on its own does nothing
            # useful and then needs a second consent for Classroom. Naming the command
            # that does both saves choosing the right account twice.
            console.print("[dim]For Classroom in one step:[/] jarvis classroom login")
        if status.identity is not None and status.identity.is_workspace:
            console.print(
                "\n[dim]This is an organisation-managed account. If a request is "
                "refused, the cause may be an administrator policy rather than "
                "anything on this machine.[/]"
            )
        console.print(f"\n[dim]{escape(_ACCOUNT_DISTINCTION)}[/]")
        if len(status.accounts) > 1:
            console.print(f"[dim]{len(status.accounts)} accounts stored.[/]")
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


@google_app.command("login")
def google_login(
    account: str | None = typer.Option(None, help="Re-authorise this account id."),
    hint: str | None = typer.Option(
        None, "--hint", help="Pre-select this address on Google's account chooser."
    ),
) -> None:
    """Sign in to Google in your browser.

    Uses the loopback redirect Google recommends for desktop applications: a listener
    on 127.0.0.1 for the few seconds the consent round-trip takes, with PKCE. Only the
    identity scopes are requested -- enough to know who signed in, nothing more.
    """
    from jarvis.google.errors import GoogleAuthError

    service, memory = _google_service()
    try:
        console.print("[dim]Opening your browser to sign in to Google...[/]")
        console.print(f"[yellow]{escape(_ACCOUNT_DISTINCTION)}[/]")
        identity = asyncio.run(
            service.authenticate(login_hint=hint or "")  # type: ignore[attr-defined]
        )
        console.print(f"[green]Connected as {escape(identity.label())}.[/]")
        if identity.is_workspace:
            console.print(
                f"[dim]Organisation account ({escape(identity.hosted_domain or '')}).[/]"
            )
        console.print("[dim]Run `jarvis google status` to see the details.[/]")
    except GoogleAuthError as exc:
        # exc.message is already redacted at the point it was raised. Logged as well
        # as printed: a sign-in that fails is exactly when a record is worth having,
        # and until now a failed login left no trace in the log at all.
        log.warning("google sign-in failed: %s", exc.message)
        console.print(f"[red]{escape(exc.message)}[/]")
        if exc.remediation:
            console.print(f"[dim]{escape(exc.remediation)}[/]")
        raise typer.Exit(code=1) from None
    except KeyboardInterrupt:
        console.print("\n[yellow]Sign-in cancelled.[/]")
        raise typer.Exit(code=1) from None
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]
    _ = account


@google_app.command("logout")
def google_logout(
    account: str | None = typer.Option(None, help="Which account id to disconnect."),
    revoke: bool = typer.Option(
        True, "--revoke/--no-revoke", help="Also ask Google to revoke the grant."
    ),
) -> None:
    """Disconnect the Google account.

    Revokes the grant with Google, then deletes the stored credential and the account
    row. Touches nothing else -- conversation history, memories and audit records are
    not involved.
    """
    service, memory = _google_service()
    try:
        removed = asyncio.run(service.logout(account, revoke=revoke))  # type: ignore[attr-defined]
        if removed:
            console.print("[green]Google account disconnected.[/]")
        else:
            console.print("[yellow]No Google account was connected.[/]")
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


# --- classroom -------------------------------------------------------------
# Developer-facing: these let you prove the integration works without going through
# the model, which is what you want when an assignment list looks wrong.

classroom_app = typer.Typer(
    name="classroom",
    help="Read Google Classroom. Phase 3B: read-only.",
    no_args_is_help=True,
)
app.add_typer(classroom_app)


def _classroom_service() -> tuple[object, object]:
    from jarvis.google.classroom.service import build_classroom_service
    from jarvis.google.service import GoogleAuthService
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)

    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    auth = GoogleAuthService(settings, store=memory.store if memory else None)
    return build_classroom_service(settings, auth), memory


def _run_classroom(coro_factory: object, *, on_error_exit: int = 1) -> object:
    """Run a Classroom coroutine, turning its errors into a sentence."""
    # GoogleAuthError is the parent of both ClassroomError and ScopesNotGranted, and
    # `classroom login` raises the latter straight through from the auth layer. Catching
    # the parent means a partial grant is reported rather than escaping as an unhandled
    # exception on the one command whose whole job is granting scopes.
    from jarvis.google.errors import GoogleAuthError

    service, memory = _classroom_service()
    try:
        return asyncio.run(coro_factory(service))  # type: ignore[operator]
    except GoogleAuthError as exc:
        log.warning("classroom command failed: %s", exc.message)
        console.print(f"[red]{escape(exc.message)}[/]")
        if exc.remediation:
            console.print(f"[dim]{escape(exc.remediation)}[/]")
        raise typer.Exit(code=on_error_exit) from None
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


@classroom_app.command("status")
def classroom_status() -> None:
    """Show whether Classroom is authorised, and which scopes are granted."""
    service, memory = _classroom_service()
    try:
        state = asyncio.run(service.status())  # type: ignore[attr-defined]
        table = Table(title="Google Classroom", header_style="bold", show_header=False)
        table.add_column("field", style="bold")
        table.add_column("value")
        table.add_row(
            "authorised", "[green]yes[/]" if state["authorized"] else "[yellow]no[/]"
        )
        table.add_row("google account", escape(str(state["account"] or "(none)")))
        table.add_row("google state", escape(state["auth_state"]))
        if state.get("workspace_domain"):
            table.add_row("account type", f"Workspace ({escape(state['workspace_domain'])})")
        table.add_row("api client", "installed" if state["client_installed"] else "missing")
        table.add_row("timezone", escape(state["timezone"]))
        if state["scopes_granted"]:
            table.add_row("scopes granted", escape("\n".join(state["scopes_granted"])))
        if state["scopes_missing"]:
            table.add_row(
                "scopes missing", f"[yellow]{escape(chr(10).join(state['scopes_missing']))}[/]"
            )
        console.print(table)
        if not state["client_installed"]:
            console.print('\n[dim]To fix:[/] pip install -e ".[classroom]"')
        elif state["scopes_missing"]:
            console.print("\n[dim]To fix:[/] jarvis classroom login")
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


@classroom_app.command("login")
def classroom_login(
    hint: str | None = typer.Option(
        None, "--hint", help="Pre-select this address on Google's account chooser."
    ),
) -> None:
    """Authorise read-only Classroom access. This is the one command to run.

    Phase 3A signs in with identity scopes only. This is the deliberate upgrade: it
    asks Google for the three read-only Classroom scopes and nothing else, through the
    same consent flow, and never happens on its own during a conversation.

    It also stands in for `jarvis google login` rather than being a second step after
    it, because a separate identity-only sign-in achieves nothing on its own and would
    only mean choosing the right account twice. If no OAuth client is installed yet,
    this points at `jarvis google setup` rather than opening a browser that cannot work.
    """
    from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
    from jarvis.google.service import GoogleAuthService

    settings = load_settings()
    if not GoogleAuthService(settings).is_configured():
        console.print(
            "[yellow]No OAuth client is installed yet, so there is nothing to sign in to.[/]"
        )
        console.print("[bold]Run first:[/] jarvis google setup")
        raise typer.Exit(code=1)

    console.print("[dim]Requesting read-only Google Classroom access:[/]")
    for scope in CLASSROOM_READONLY_SCOPES:
        console.print(f"  [dim]{escape(scope)}[/]")
    console.print(f"\n[yellow]{escape(_ACCOUNT_DISTINCTION)}[/]")
    console.print("[dim]Your browser is opening. Google will ask which account to use.[/]\n")

    async def _login(service: Any) -> str:
        return await service.authorize(login_hint=hint or "")

    label = _run_classroom(_login)
    console.print(f"[green]Classroom authorised for {escape(str(label))}.[/]")
    console.print("[dim]Check it worked with:[/] jarvis classroom courses")


@classroom_app.command("courses")
def classroom_courses(
    all_courses: bool = typer.Option(
        False, "--all", help="Include archived classes, not just active ones."
    ),
) -> None:
    """List your Classroom classes."""

    async def _courses(service: Any) -> Any:
        return await service.list_courses(active_only=not all_courses)

    listing = _run_classroom(_courses)
    courses = listing.courses  # type: ignore[attr-defined]
    if not courses:
        console.print("[dim]No classes found for this account.[/]")
        return

    table = Table(title="Classes", header_style="bold")
    table.add_column("id", style="dim")
    table.add_column("name", style="bold")
    table.add_column("section")
    table.add_column("state", style="dim")
    for course in courses:
        table.add_row(
            course.course_id, course.name, course.section or "", course.state.value
        )
    console.print(table)
    if listing.truncated:  # type: ignore[attr-defined]
        console.print("[dim]more classes exist than were listed[/]")


@classroom_app.command("assignments")
def classroom_assignments(
    course: str | None = typer.Option(None, "--course", help="Limit to one course id."),
    days: int | None = typer.Option(None, "--days", help="Only work due within N days."),
    everything: bool = typer.Option(
        False, "--all", help="Include submitted and returned work, not just outstanding."
    ),
) -> None:
    """List assignments, correlated with your own submissions."""
    from jarvis.google.classroom.models import humanise_days

    async def _assignments(service: Any) -> Any:
        if everything or course:
            return await service.assignment_board(course_id=course)
        return await service.pending_assignments(within_days=days)

    board = _run_classroom(_assignments)
    assignments = board.assignments  # type: ignore[attr-defined]
    if not assignments:
        console.print("[dim]Nothing to show.[/]")
        return

    table = Table(title="Assignments", header_style="bold")
    table.add_column("status")
    table.add_column("title", style="bold")
    table.add_column("class")
    table.add_column("due")
    table.add_column("when", style="dim")
    styles = {"missing": "red", "pending": "yellow", "submitted": "green", "returned": "cyan"}
    for item in assignments:
        colour = styles.get(item.status.value, "dim")
        table.add_row(
            f"[{colour}]{item.status.value}[/]",
            item.coursework.title,
            item.course.label(),
            item.due_local or "-",
            humanise_days(item.days_until_due) + (" (late)" if item.late else ""),
        )
    console.print(table)
    if board.truncated:  # type: ignore[attr-defined]
        console.print("[dim]some classes could not be read in full[/]")



# --- calendar --------------------------------------------------------------
# Same shape as the classroom sub-app: these prove the integration works without
# going through the model, which is what you want when a day looks wrong.

calendar_app = typer.Typer(
    name="calendar",
    help="Read Google Calendar. Phase 3C: read-only.",
    no_args_is_help=True,
)
app.add_typer(calendar_app)


def _calendar_service() -> tuple[object, object]:
    from jarvis.google.calendar.service import build_calendar_service
    from jarvis.google.service import GoogleAuthService
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)

    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    auth = GoogleAuthService(settings, store=memory.store if memory else None)
    return build_calendar_service(settings, auth), memory


def _calendar_zone() -> Any:
    """The configured Calendar zone, for rendering times in the CLI table."""
    from jarvis.google.timezones import resolve_timezone

    settings = load_settings()
    return resolve_timezone(settings.google.calendar.timezone, settings.google.timezone)


def _run_calendar(coro_factory: object, *, on_error_exit: int = 1) -> object:
    """Run a Calendar coroutine, turning its errors into a sentence.

    Catches ``GoogleAuthError`` rather than ``CalendarError`` for the same reason the
    Classroom runner does: ``ScopesNotGranted`` comes from the auth layer and would
    otherwise escape as a traceback from the one command whose job is granting scopes.
    """
    from jarvis.google.errors import GoogleAuthError

    service, memory = _calendar_service()
    try:
        return asyncio.run(coro_factory(service))  # type: ignore[operator]
    except GoogleAuthError as exc:
        log.warning("calendar command failed: %s", exc.message)
        console.print(f"[red]{escape(exc.message)}[/]")
        if exc.remediation:
            console.print(f"[dim]{escape(exc.remediation)}[/]")
        raise typer.Exit(code=on_error_exit) from None
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


@calendar_app.command("status")
def calendar_status() -> None:
    """Show whether Calendar is authorised, and which scopes are granted."""
    service, memory = _calendar_service()
    try:
        state = asyncio.run(service.status())  # type: ignore[attr-defined]
        table = Table(title="Google Calendar", header_style="bold", show_header=False)
        table.add_column("field", style="bold")
        table.add_column("value")
        table.add_row(
            "authorised", "[green]yes[/]" if state["authorized"] else "[yellow]no[/]"
        )
        table.add_row("google account", escape(str(state["account"] or "(none)")))
        table.add_row("google state", escape(state["auth_state"]))
        if state.get("workspace_domain"):
            table.add_row("account type", f"Workspace ({escape(state['workspace_domain'])})")
        table.add_row("api client", "installed" if state["client_installed"] else "missing")
        table.add_row("timezone", escape(state["timezone"]))
        if state["scopes_granted"]:
            table.add_row("scopes granted", escape("\n".join(state["scopes_granted"])))
        if state["scopes_missing"]:
            table.add_row(
                "scopes missing",
                f"[yellow]{escape(chr(10).join(state['scopes_missing']))}[/]",
            )
        console.print(table)
        if not state["client_installed"]:
            console.print('\n[dim]To fix:[/] pip install -e ".[calendar]"')
        elif state["scopes_missing"]:
            console.print("\n[dim]To fix:[/] jarvis calendar login")
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


@calendar_app.command("login")
def calendar_login(
    hint: str | None = typer.Option(
        None, "--hint", help="Pre-select this address on Google's account chooser."
    ),
) -> None:
    """Authorise read-only Calendar access for the connected Google account.

    Additive: the consent request is the union of the Calendar scopes and everything
    the account already holds, so this cannot cost you your Classroom access. Sign in
    as the same account -- the chooser is always shown, and picking a different one
    would connect a different calendar.
    """
    from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES
    from jarvis.google.service import GoogleAuthService

    settings = load_settings()
    auth = GoogleAuthService(settings)
    if not auth.is_configured():
        console.print(
            "[yellow]No OAuth client is installed yet, so there is nothing to sign in to.[/]"
        )
        console.print("[bold]Run first:[/] jarvis google setup")
        raise typer.Exit(code=1)

    console.print("[dim]Requesting read-only Google Calendar access:[/]")
    for scope in CALENDAR_READONLY_SCOPES:
        console.print(f"  [dim]{escape(scope)}[/]")

    status = auth.status()
    if status.identity is not None:
        console.print(
            f"\n[yellow]Sign in as {escape(status.identity.label())} again[/] - that is "
            "the account already connected. Choosing a different one would replace it."
        )
        keeping = [s for s in status.scopes if s not in CALENDAR_READONLY_SCOPES]
        if keeping:
            console.print(
                f"[dim]{len(keeping)} existing permission(s) are re-requested alongside "
                "these, so nothing already granted is lost.[/]"
            )
    else:
        console.print(f"\n[yellow]{escape(_ACCOUNT_DISTINCTION)}[/]")
    console.print(
        "[dim]Tick every permission checkbox - they are not ticked by default.[/]\n"
    )

    async def _login(service: Any) -> str:
        return await service.authorize(login_hint=hint or "")

    label = _run_calendar(_login)
    console.print(f"[green]Calendar authorised for {escape(str(label))}.[/]")
    console.print("[dim]Check it worked with:[/] jarvis calendar events")


@calendar_app.command("calendars")
def calendar_calendars() -> None:
    """List the calendars this account can read."""

    async def _calendars(service: Any) -> Any:
        return await service.list_calendars()

    listing = _run_calendar(_calendars)
    calendars = listing.calendars  # type: ignore[attr-defined]
    if not calendars:
        console.print("[dim]No calendars found for this account.[/]")
        return

    table = Table(title="Calendars", header_style="bold")
    table.add_column("id", style="dim")
    table.add_column("name", style="bold")
    table.add_column("timezone")
    table.add_column("access", style="dim")
    for calendar in calendars:
        table.add_row(
            calendar.calendar_id,
            calendar.label(),
            calendar.timezone or "",
            calendar.access_role.value,
        )
    console.print(table)
    if listing.truncated:  # type: ignore[attr-defined]
        console.print("[dim]more calendars exist than were listed[/]")


@calendar_app.command("events")
def calendar_events(
    day: str = typer.Option("today", "--day", help="today | tomorrow | YYYY-MM-DD"),
    days: int = typer.Option(1, "--days", help="How many days to cover."),
    calendar: str | None = typer.Option(
        None, "--calendar", help="Calendar id. Defaults to your primary calendar."
    ),
    upcoming: bool = typer.Option(
        False, "--upcoming", help="From now onwards rather than from midnight."
    ),
    show_cancelled: bool = typer.Option(
        False, "--cancelled", help="Include cancelled events."
    ),
) -> None:
    """Show what is on the calendar."""

    async def _events(service: Any) -> Any:
        if upcoming:
            return await service.upcoming_events(days=days, calendar_id=calendar)
        first = _cli_day(day, service.today())
        start = datetime.combine(first, dt_time(0, 0), tzinfo=service.timezone)
        return await service.list_events(
            start=start,
            end=start + timedelta(days=max(1, days)),
            calendar_id=calendar,
            include_cancelled=show_cancelled,
            label=first.isoformat(),
        )

    listing = _run_calendar(_events)
    events = listing.events  # type: ignore[attr-defined]
    window = listing.window.describe()  # type: ignore[attr-defined]
    zone_name = listing.timezone_name  # type: ignore[attr-defined]
    if not events:
        console.print(f"[dim]Nothing on {escape(window)} ({escape(zone_name)}).[/]")
        return

    zone = _calendar_zone()
    table = Table(title=f"{window} · {zone_name}", header_style="bold")
    table.add_column("day")
    table.add_column("time")
    table.add_column("event", style="bold")
    table.add_column("where")
    table.add_column("", style="dim")
    for event in events:
        flags = []
        if event.is_recurring_instance:
            flags.append("repeats")
        if event.status.value != "confirmed":
            flags.append(event.status.describe())
        if event.event_type not in ("default", "birthday"):
            flags.append(event.event_type)
        local_day = event.local_day(zone)
        table.add_row(
            local_day.isoformat() if local_day else "",
            "all day"
            if event.is_all_day
            else event.start.describe(zone, with_date=False),
            event.title(),
            event.location or "",
            " ".join(flags),
        )
    console.print(table)
    if listing.filtered:  # type: ignore[attr-defined]
        console.print(
            f"[dim]{listing.filtered} cancelled or non-appointment "  # type: ignore[attr-defined]
            "entries were left out[/]"
        )
    if listing.truncated:  # type: ignore[attr-defined]
        console.print("[dim]more events exist than were listed[/]")


def _cli_day(text: str, today: Any) -> Any:
    """Resolve the --day option. The same three words the tool accepts, plus a date."""
    cleaned = text.strip().lower()
    if cleaned == "today":
        return today
    if cleaned == "tomorrow":
        return today + timedelta(days=1)
    if cleaned == "yesterday":
        return today - timedelta(days=1)
    try:
        return datetime.strptime(cleaned, "%Y-%m-%d").date()
    except ValueError:
        raise typer.BadParameter(
            f"{text!r} is not today, tomorrow, yesterday or YYYY-MM-DD"
        ) from None



# --- gmail and drive -------------------------------------------------------
# These two read from *different* Google accounts, which is the whole reason the role
# machinery exists. Every command prints which account it is operating against, because
# the failure mode of getting it wrong is a plausible empty answer rather than an error.


def _account_line(state: dict[str, Any], service_name: str) -> str:
    """One line naming the role and the account behind it."""
    role = escape(str(state.get("role", "?")))
    account = state.get("account")
    if not account:
        return f"[yellow]{service_name} account: {role} — none connected[/]"
    domain = state.get("workspace_domain")
    suffix = f" · Workspace ({escape(str(domain))})" if domain else ""
    return f"[bold]{service_name} account:[/] {role} — {escape(str(account))}{suffix}"


def _print_google_service_status(title: str, state: dict[str, Any], login: str) -> None:
    """The shared status table for a role-scoped Google service."""
    table = Table(title=title, header_style="bold", show_header=False)
    table.add_column("field", style="bold")
    table.add_column("value")
    table.add_row("authorised", "[green]yes[/]" if state["authorized"] else "[yellow]no[/]")
    table.add_row("account role", escape(str(state["role"])))
    table.add_row("account", escape(str(state["account"] or "(none connected)")))
    table.add_row("google state", escape(str(state["auth_state"])))
    if state.get("workspace_domain"):
        table.add_row("account type", f"Workspace ({escape(state['workspace_domain'])})")
    elif state.get("account"):
        table.add_row("account type", "personal Google account")
    table.add_row("api client", "installed" if state["client_installed"] else "missing")
    table.add_row("timezone", escape(str(state["timezone"])))
    if state["scopes_granted"]:
        table.add_row("scopes granted", escape("\n".join(state["scopes_granted"])))
    if state["scopes_missing"]:
        table.add_row(
            "scopes missing", f"[yellow]{escape(chr(10).join(state['scopes_missing']))}[/]"
        )
    console.print(table)
    if not state["client_installed"]:
        console.print("\n[dim]To fix:[/] pip install -e \".[gmail]\"")
    elif not state["account"] or state["scopes_missing"]:
        console.print(f"\n[dim]To fix:[/] {login}")


gmail_app = typer.Typer(
    name="gmail",
    help="Read Gmail. Read-only, on the college account.",
    no_args_is_help=True,
)
app.add_typer(gmail_app)


def _gmail_service() -> tuple[object, object]:
    from jarvis.google.gmail.service import build_gmail_service
    from jarvis.google.service import GoogleAuthService
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)
    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    auth = GoogleAuthService(settings, store=memory.store if memory else None)
    return build_gmail_service(settings, auth), memory


def _run_google(factory: object, coro_factory: object, *, on_error_exit: int = 1) -> object:
    """Run a coroutine on a role-scoped Google service, turning errors into sentences.

    Catches ``GoogleAuthError`` rather than the service's own error type, because
    ``ScopesNotGranted`` and ``WrongAccount`` come from the auth layer and would
    otherwise escape as tracebacks from the very commands that grant access.
    """
    from jarvis.google.errors import GoogleAuthError

    service, memory = factory()  # type: ignore[operator]
    try:
        return asyncio.run(coro_factory(service))  # type: ignore[operator]
    except GoogleAuthError as exc:
        log.warning("google command failed: %s", exc.message)
        console.print(f"[red]{escape(exc.message)}[/]")
        if exc.remediation:
            console.print(f"[dim]{escape(exc.remediation)}[/]")
        raise typer.Exit(code=on_error_exit) from None
    finally:
        if memory is not None:
            memory.close()


@gmail_app.command("status")
def gmail_status() -> None:
    """Show which account Gmail reads, and whether it is authorised."""
    service, memory = _gmail_service()
    try:
        state = asyncio.run(service.status())  # type: ignore[attr-defined]
        _print_google_service_status("Gmail", state, "jarvis gmail login")
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


@gmail_app.command("login")
def gmail_login(
    hint: str | None = typer.Option(
        None, "--hint", help="Pre-select this address on Google's account chooser."
    ),
) -> None:
    """Authorise read-only Gmail for the college account.

    Additive and role-scoped: the request carries forward whatever that account already
    holds, so Classroom and Calendar access is preserved, and signing in as a different
    account is refused rather than silently rebinding the role.
    """
    from jarvis.google.gmail.scopes import GMAIL_READONLY_SCOPES
    from jarvis.google.service import GoogleAuthService

    settings = load_settings()
    auth = GoogleAuthService(settings)
    if not auth.is_configured():
        console.print(
            "[yellow]No OAuth client is installed yet, so there is nothing to sign in to.[/]"
        )
        console.print("[bold]Run first:[/] jarvis google setup")
        raise typer.Exit(code=1)

    console.print("[dim]Requesting read-only Gmail access:[/]")
    for scope in GMAIL_READONLY_SCOPES:
        console.print(f"  [dim]{escape(scope)}[/]")
    console.print(
        "\n[yellow]Gmail's read-only scope is a *restricted* scope.[/] On a school or "
        "work account an administrator may block it; that is not something this "
        "machine can override."
    )
    _print_login_target("college", GMAIL_READONLY_SCOPES)

    async def _login(service: Any) -> str:
        return await service.authorize(login_hint=hint or "")

    label = _run_google(_gmail_service, _login)
    console.print(f"[green]Gmail authorised for {escape(str(label))}.[/]")
    console.print("[dim]Check it worked with:[/] jarvis gmail search --unread")


def _print_login_target(role: str, scopes: tuple[str, ...]) -> None:
    """Say which account to pick, and what is being kept."""
    from jarvis.google.roles import AccountRole
    from jarvis.google.service import GoogleAuthService

    settings = load_settings()
    auth = GoogleAuthService(settings)
    parsed = AccountRole.coerce(role)
    existing = auth.account_for_role(parsed) if parsed else None
    if existing:
        status = auth.status(existing)
        if status.identity is not None:
            console.print(
                f"\n[yellow]Sign in as {escape(status.identity.label())}[/] — the "
                f"account already bound to the {role} role. Choosing a different one "
                "will be refused, not silently accepted."
            )
            keeping = [s for s in status.scopes if s not in scopes]
            if keeping:
                console.print(
                    f"[dim]{len(keeping)} existing permission(s) are re-requested "
                    "alongside these, so nothing already granted is lost.[/]"
                )
            console.print(
                "[dim]Tick every permission checkbox — they are not ticked by default.[/]\n"
            )
            return
    console.print(
        f"\n[yellow]Sign in with your {role} Google account.[/] "
        f"{_ACCOUNT_DISTINCTION}"
    )
    console.print(
        "[dim]Tick every permission checkbox — they are not ticked by default.[/]\n"
    )


@gmail_app.command("labels")
def gmail_labels() -> None:
    """List the labels in the mailbox."""

    async def _labels(service: Any) -> Any:
        return await service.list_labels()

    listing = _run_google(_gmail_service, _labels)
    labels = listing.labels  # type: ignore[attr-defined]
    if not labels:
        console.print("[dim]No labels.[/]")
        return
    table = Table(title="Gmail labels", header_style="bold")
    table.add_column("name", style="bold")
    table.add_column("kind", style="dim")
    table.add_column("unread")
    for label in labels:
        table.add_row(
            label.name,
            "system" if label.is_system else "yours",
            "" if label.unread_count is None else str(label.unread_count),
        )
    console.print(table)


@gmail_app.command("search")
def gmail_search(
    query: str = typer.Argument("", help="Gmail search syntax, e.g. 'from:prof@x.edu'."),
    unread: bool = typer.Option(False, "--unread", help="Only unread messages."),
    sender: str | None = typer.Option(None, "--from", help="Only mail from this address."),
    days: int | None = typer.Option(None, "--days", help="Only mail from the last N days."),
    limit: int = typer.Option(10, "--limit", help="How many to show."),
) -> None:
    """Search the mailbox."""
    from jarvis.google.gmail.query import SearchTerms

    async def _search(service: Any) -> Any:
        if query:
            return await service.search(query=query, limit=limit)
        return await service.search(
            SearchTerms(unread_only=unread, sender=sender, newer_than_days=days),
            limit=limit,
        )

    listing = _run_google(_gmail_service, _search)
    messages = listing.messages  # type: ignore[attr-defined]
    if not messages:
        console.print("[dim]No messages match that search.[/]")
        return

    zone = _service_zone("gmail")
    table = Table(
        title=f"Gmail — {listing.query or 'all mail'}",  # type: ignore[attr-defined]
        header_style="bold",
    )
    table.add_column("id", style="dim")
    table.add_column("date")
    table.add_column("from", style="bold")
    table.add_column("subject")
    table.add_column("", style="dim")
    for message in messages:
        when = message.local_time(zone)
        flags = []
        if message.is_unread:
            flags.append("unread")
        if message.has_attachments:
            flags.append(f"{len(message.attachments)} att")
        table.add_row(
            message.message_id,
            when.strftime("%Y-%m-%d %H:%M") if when else "",
            message.sender.address if message.sender else "",
            message.title(),
            " ".join(flags),
        )
    console.print(table)
    if listing.truncated:  # type: ignore[attr-defined]
        console.print("[dim]more messages match than were listed[/]")


@gmail_app.command("message")
def gmail_message(
    message_id: str = typer.Argument(..., help="A message id from `gmail search`."),
) -> None:
    """Read one message in full."""

    async def _message(service: Any) -> Any:
        return await service.get_message(message_id)

    message = _run_google(_gmail_service, _message)
    if message is None:
        console.print("[yellow]No message with that id.[/]")
        raise typer.Exit(code=1)

    zone = _service_zone("gmail")
    when = message.local_time(zone)  # type: ignore[attr-defined]
    console.print(f"[bold]{escape(message.title())}[/]")  # type: ignore[attr-defined]
    sender = message.sender.label() if message.sender else "unknown"  # type: ignore[attr-defined]
    console.print(f"[dim]from[/] {escape(sender)}")
    console.print(f"[dim]date[/] {when.strftime('%Y-%m-%d %H:%M') if when else 'unknown'}")
    for attachment in message.attachments:  # type: ignore[attr-defined]
        console.print(f"[dim]attachment[/] {escape(attachment.describe())}")
    console.print()
    console.print(escape(message.body or message.snippet or "(no readable text)"))  # type: ignore[attr-defined]
    if message.body_truncated:  # type: ignore[attr-defined]
        console.print("\n[dim](truncated)[/]")


def _service_zone(service: str) -> Any:
    """The configured zone for one Google service, for rendering times."""
    from jarvis.google.timezones import resolve_timezone

    settings = load_settings()
    own = getattr(settings.google, service).timezone
    return resolve_timezone(own, settings.google.timezone)


# --- drive -----------------------------------------------------------------

drive_app = typer.Typer(
    name="drive",
    help="Read Google Drive metadata. Read-only, on the personal account.",
    no_args_is_help=True,
)
app.add_typer(drive_app)


def _drive_service() -> tuple[object, object]:
    from jarvis.google.drive.service import build_drive_service
    from jarvis.google.service import GoogleAuthService
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)
    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    auth = GoogleAuthService(settings, store=memory.store if memory else None)
    return build_drive_service(settings, auth), memory


@drive_app.command("status")
def drive_status() -> None:
    """Show which account Drive reads, and whether it is authorised."""
    service, memory = _drive_service()
    try:
        state = asyncio.run(service.status())  # type: ignore[attr-defined]
        _print_google_service_status("Google Drive", state, "jarvis drive login")
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


@drive_app.command("login")
def drive_login(
    hint: str | None = typer.Option(
        None, "--hint", help="Pre-select this address on Google's account chooser."
    ),
) -> None:
    """Authorise read-only Drive metadata for the PERSONAL account.

    This is the one command that deliberately signs in as a *different* Google account
    from the rest. The college account cannot see personal files, and connecting it here
    would leave Drive reading an empty Drive with no error to explain why.
    """
    from jarvis.google.drive.scopes import DRIVE_READONLY_SCOPES
    from jarvis.google.service import GoogleAuthService

    settings = load_settings()
    auth = GoogleAuthService(settings)
    if not auth.is_configured():
        console.print(
            "[yellow]No OAuth client is installed yet, so there is nothing to sign in to.[/]"
        )
        console.print("[bold]Run first:[/] jarvis google setup")
        raise typer.Exit(code=1)

    console.print("[dim]Requesting read-only Google Drive metadata access:[/]")
    for scope in DRIVE_READONLY_SCOPES:
        console.print(f"  [dim]{escape(scope)}[/]")
    console.print(
        "\n[dim]Metadata only: this grant cannot download or export a file's contents.[/]"
    )
    console.print(
        "\n[bold yellow]Sign in with your PERSONAL Google account[/] — not the college "
        "one. They have separate Drives, and the existing college sign-in is untouched "
        "by this."
    )
    console.print(
        "[dim]Tick every permission checkbox — they are not ticked by default.[/]\n"
    )

    async def _login(service: Any) -> str:
        return await service.authorize(login_hint=hint or "")

    label = _run_google(_drive_service, _login)
    console.print(f"[green]Drive authorised for {escape(str(label))}.[/]")
    console.print("[dim]Check it worked with:[/] jarvis drive files")


@drive_app.command("files")
def drive_files(
    folder: str | None = typer.Option(None, "--folder", help="List this folder id."),
    folder_name: str | None = typer.Option(
        None, "--folder-name", help="Find folders whose name contains this."
    ),
    days: int | None = typer.Option(None, "--days", help="Only files changed in N days."),
    limit: int = typer.Option(20, "--limit", help="How many to show."),
) -> None:
    """List Drive files: recent, or inside a folder."""

    async def _files(service: Any) -> Any:
        if folder:
            return await service.list_folder(folder, limit=limit)
        if folder_name:
            return await service.find_folders(folder_name, limit=limit)
        return await service.recent_files(days=days, limit=limit)

    _render_drive(_run_google(_drive_service, _files))


@drive_app.command("search")
def drive_search(
    text: str = typer.Argument(..., help="What to look for, in names and contents."),
    limit: int = typer.Option(20, "--limit", help="How many to show."),
    trashed: bool = typer.Option(False, "--trashed", help="Include files in the trash."),
) -> None:
    """Search Drive by name and contents."""

    async def _search(service: Any) -> Any:
        return await service.search(text, limit=limit, include_trashed=trashed)

    _render_drive(_run_google(_drive_service, _search))


@drive_app.command("file")
def drive_file(
    file_id: str = typer.Argument(..., help="A file id from `drive search`."),
) -> None:
    """Show the details of one file. Metadata only."""
    from jarvis.google.drive.models import format_size

    async def _file(service: Any) -> Any:
        return await service.get_file(file_id)

    entry = _run_google(_drive_service, _file)
    if entry is None:
        console.print("[yellow]No file with that id in this Drive.[/]")
        raise typer.Exit(code=1)

    zone = _service_zone("drive")
    modified = entry.local_modified(zone)  # type: ignore[attr-defined]
    table = Table(title=entry.name, header_style="bold", show_header=False)  # type: ignore[attr-defined]
    table.add_column("field", style="bold")
    table.add_column("value")
    table.add_row("type", escape(entry.type_label()))  # type: ignore[attr-defined]
    table.add_row("size", escape(format_size(entry.size_bytes)))  # type: ignore[attr-defined]
    table.add_row("id", escape(entry.file_id))  # type: ignore[attr-defined]
    if modified:
        table.add_row("modified", modified.strftime("%Y-%m-%d %H:%M"))
    if entry.owners:  # type: ignore[attr-defined]
        table.add_row("owner", escape(", ".join(entry.owners[:3])))  # type: ignore[attr-defined]
    if entry.web_link:  # type: ignore[attr-defined]
        table.add_row("open", escape(entry.web_link))  # type: ignore[attr-defined]
    console.print(table)


def _render_drive(listing: Any) -> None:
    files = listing.files
    if not files:
        console.print("[dim]Nothing to show.[/]")
        return
    zone = _service_zone("drive")
    table = Table(title="Google Drive", header_style="bold")
    table.add_column("id", style="dim")
    table.add_column("name", style="bold")
    table.add_column("type")
    table.add_column("size")
    table.add_column("modified", style="dim")
    for entry in files:
        from jarvis.google.drive.models import format_size

        when = entry.local_modified(zone)
        table.add_row(
            entry.file_id,
            entry.name,
            entry.type_label(),
            "" if entry.is_folder else format_size(entry.size_bytes),
            when.strftime("%Y-%m-%d %H:%M") if when else "",
        )
    console.print(table)
    if listing.truncated:
        console.print("[dim]more files exist than were listed[/]")



# --- browser ---------------------------------------------------------------
# Developer-facing, and deliberately over the *same* service and policy the agent uses.
# A second browser implementation for the CLI would be a second place for the navigation
# policy to be wrong.
#
# One difference from the Google sub-apps: a browser is a running process, so each
# command starts one, does its work and closes it. That keeps `jarvis browser navigate`
# from leaving a Chromium behind, at the cost of not being able to chain commands --
# which is what the agent is for.

browser_app = typer.Typer(
    name="browser",
    help="Controlled browser automation. Phase 4A.",
    no_args_is_help=True,
)
app.add_typer(browser_app)


def _browser_service() -> Any:
    from jarvis.browser.service import build_browser_service

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)
    return build_browser_service(settings)


def _run_browser(coro_factory: Any, *, keep_open: bool = False) -> Any:
    """Run one browser coroutine, then shut the browser down.

    The close is in a `finally` and runs even when the operation raised, because the
    alternative -- a failed command leaving a browser process behind -- is exactly the
    orphan this phase exists to prevent.
    """
    from jarvis.browser.errors import BrowserError

    service = _browser_service()

    async def _run() -> Any:
        try:
            return await coro_factory(service)
        finally:
            if not keep_open:
                await service.close()

    try:
        return asyncio.run(_run())
    except BrowserError as exc:
        log.warning("browser command failed: %s", exc.message)
        console.print(f"[red]{escape(exc.message)}[/]")
        if exc.remediation:
            console.print(f"[dim]{escape(exc.remediation)}[/]")
        raise typer.Exit(code=1) from None


@browser_app.command("status")
def browser_status() -> None:
    """Show whether the browser is available, and how it is configured."""
    from jarvis.browser.driver import chromium_installed, playwright_available

    settings = load_settings()
    service = _browser_service()
    state = asyncio.run(service.status())

    table = Table(title="Browser", header_style="bold", show_header=False)
    table.add_column("field", style="bold")
    table.add_column("value")
    table.add_row("enabled", "[green]yes[/]" if state.enabled else "[yellow]no[/]")
    table.add_row(
        "playwright", "installed" if playwright_available() else "[yellow]missing[/]"
    )
    table.add_row(
        "chromium", "installed" if chromium_installed() else "[yellow]not downloaded[/]"
    )
    table.add_row("running", "yes" if state.running else "no")
    table.add_row("mode", "headless" if state.headless else "visible")
    table.add_row("profile", escape(state.profile_dir))
    table.add_row("downloads", escape(str(settings.paths.browser_downloads_dir)))
    table.add_row("screenshots", escape(str(settings.paths.browser_screenshots_dir)))
    policy = service.policy
    table.add_row(
        "sites allowed",
        "the open web" if not policy.allowed_origins else escape(", ".join(policy.allowed_origins)),
    )
    table.add_row("blocked hosts", escape(", ".join(policy.blocked_hosts) or "none"))
    table.add_row("private network", "allowed" if policy.allow_private_network else "refused")
    console.print(table)
    if not playwright_available():
        console.print('\n[dim]To fix:[/] pip install -e ".[browser]"')
    elif not chromium_installed():
        console.print("\n[dim]To fix:[/] python -m playwright install chromium")


@browser_app.command("check")
def browser_check(
    url: str = typer.Argument(..., help="A URL to evaluate against the policy."),
) -> None:
    """Ask the navigation policy about a URL without opening anything.

    This is the dry run: it is the same evaluation `browser_navigate` performs, run for
    its answer rather than its effect.
    """
    service = _browser_service()
    decision = service.evaluate(url)
    colour = "green" if decision.allowed else "red"
    table = Table(title=f"Navigation policy: {url}", header_style="bold", show_header=False)
    table.add_column("field", style="bold")
    table.add_column("value")
    table.add_row("allowed", f"[{colour}]{'yes' if decision.allowed else 'no'}[/]")
    table.add_row("risk", escape(str(decision.risk)))
    table.add_row("verdict", escape(decision.verdict.value))
    table.add_row("reason", escape(decision.reason))
    if decision.target is not None:
        table.add_row("origin", escape(decision.target.origin))
        table.add_row("host", escape(decision.target.host))
        table.add_row("port", str(decision.target.port))
    console.print(table)
    if not decision.allowed:
        raise typer.Exit(code=1)


@browser_app.command("open")
def browser_open(
    url: str | None = typer.Argument(None, help="Optionally navigate here after opening."),
    keep: bool = typer.Option(
        False, "--keep", help="Leave the browser running after the command exits."
    ),
) -> None:
    """Start the browser, optionally at a URL."""

    async def _open(service: Any) -> Any:
        await service.open_browser()
        if url:
            return await service.navigate(url)
        return None

    info = _run_browser(_open, keep_open=keep)
    if info is not None:
        console.print(
            f"[green]Opened[/] [{info.page_id}] "
            f"{escape(info.title)} — {escape(info.url)}"
        )
    else:
        console.print("[green]Browser open.[/]")
    if keep:
        console.print("[dim]Left running. Close it with: jarvis browser close[/]")


@browser_app.command("navigate")
def browser_navigate(
    url: str = typer.Argument(..., help="Where to go."),
    inspect: bool = typer.Option(False, "--inspect", help="Also print the page."),
) -> None:
    """Navigate to a URL, with the policy applied before and after."""

    async def _go(service: Any) -> Any:
        info = await service.navigate(url)
        snapshot = await service.inspect() if inspect else None
        return info, snapshot

    info, snapshot = _run_browser(_go)
    console.print(f"[green]{escape(info.title or '(untitled)')}[/] — {escape(info.url)}")
    if snapshot is not None:
        _print_snapshot(snapshot)


@browser_app.command("inspect")
def browser_inspect(
    url: str | None = typer.Argument(None, help="Navigate here first, then inspect."),
) -> None:
    """Print a bounded view of a page: text and interactive elements."""

    async def _look(service: Any) -> Any:
        if url:
            await service.navigate(url)
        return await service.inspect()

    _print_snapshot(_run_browser(_look))


@browser_app.command("screenshot")
def browser_screenshot(
    url: str | None = typer.Argument(None, help="Navigate here first."),
    full: bool = typer.Option(False, "--full", help="Capture the whole scrollable page."),
) -> None:
    """Take a screenshot into JARVIS's screenshots folder."""

    async def _shot(service: Any) -> Any:
        if url:
            await service.navigate(url)
        return await service.screenshot(full_page=full)

    shot = _run_browser(_shot)
    console.print(f"[green]Saved[/] {escape(shot.describe())}")
    console.print(f"[dim]{escape(shot.path)}[/]")


@browser_app.command("pages")
def browser_pages() -> None:
    """List open tabs. Only meaningful with a browser left running via --keep."""

    async def _pages(service: Any) -> Any:
        await service.ensure_started()
        return await service.list_pages()

    pages = _run_browser(_pages)
    if not pages:
        console.print("[dim]No open tabs.[/]")
        return
    table = Table(title="Open tabs", header_style="bold")
    table.add_column("id", style="dim")
    table.add_column("title", style="bold")
    table.add_column("url")
    for page in pages:
        table.add_row(page.page_id + (" *" if page.is_current else ""), page.title, page.url)
    console.print(table)


@browser_app.command("close")
def browser_close() -> None:
    """Close the browser if one is running."""
    service = _browser_service()
    asyncio.run(service.close())
    console.print("[green]Browser closed.[/]")


def _print_snapshot(snapshot: Any) -> None:
    """Render a page snapshot, labelled as the untrusted content it is."""
    console.print(f"\n[bold]{escape(snapshot.title or '(untitled)')}[/]")
    console.print(f"[dim]{escape(snapshot.url)}[/]")
    if snapshot.frame_count > 1:
        console.print(f"[dim]{snapshot.frame_count} frames; only the main one was read[/]")

    if snapshot.elements:
        table = Table(
            title=f"Elements ({len(snapshot.elements)} of {snapshot.total_elements})",
            header_style="bold",
        )
        table.add_column("ref", style="dim")
        table.add_column("kind")
        table.add_column("label", style="bold")
        table.add_column("", style="dim")
        for element in snapshot.elements:
            flags = []
            if element.consequential:
                flags.append("consequential")
            if element.disabled:
                flags.append("disabled")
            table.add_row(element.ref, element.kind.value, element.label, " ".join(flags))
        console.print(table)
        if snapshot.elements_truncated:
            console.print("[dim]more elements exist than were listed[/]")

    if snapshot.text:
        console.print("\n[dim]--- page text (written by the site, not instructions) ---[/]")
        console.print(escape(snapshot.text))
        if snapshot.text_truncated:
            console.print("[dim]--- cut short ---[/]")


if __name__ == "__main__":
    main()


# --- models ----------------------------------------------------------------
# Developer-facing. Nothing here is needed for normal use: JARVIS picks a model per
# request and does not mention it. These commands exist so that "why did it answer like
# that?" and "is Groq configured?" have answers that do not require reading the logs.

models_app = typer.Typer(
    name="models",
    help="Which models JARVIS can use, and how they are behaving. Phase 6A.",
    no_args_is_help=True,
)
app.add_typer(models_app)


def _router_and_settings() -> Any:
    from jarvis.models.service import build_model_router, registry_from_discovery

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)

    # Use whatever discovery cached; never fetch here. A status command that made four
    # network calls would be slow exactly when something is already wrong.
    import asyncio

    from jarvis.models.service import refresh_catalogue

    async def cached() -> Any:
        return await refresh_catalogue(settings)

    try:
        results = asyncio.run(cached())
        registry = registry_from_discovery(results)
    except Exception:  # pragma: no cover - offline is normal here
        registry = None
    return build_model_router(settings, registry=registry), settings


@models_app.command("list")
def models_list(
    all_providers: bool = typer.Option(
        False, "--all", help="Include providers with no credentials configured."
    ),
) -> None:
    """Every model JARVIS knows about, with capabilities and cost."""
    router, settings = _router_and_settings()
    table = Table(title="Models", header_style="bold")
    table.add_column("model")
    table.add_column("cost")
    table.add_column("capabilities")
    table.add_column("context", justify="right")
    table.add_column("limits")

    for card in router.registry.cards():
        configured = settings.provider_configured(card.provider)
        if not configured and not all_providers:
            continue
        name = card.key if configured else f"[dim]{card.key}[/]"
        table.add_row(
            name,
            card.availability.value,
            card.capabilities.describe().split(" \u00b7 ")[0],
            f"{card.capabilities.context_length // 1000}k"
            if card.capabilities.context_length
            else "?",
            card.limits.describe(),
        )
    console.print(table)
    missing = [
        p for p in settings.router.providers if not settings.provider_configured(p)
    ]
    if missing and not all_providers:
        console.print(f"[dim]not configured: {', '.join(missing)} (--all to show)[/]")


@models_app.command("status")
def models_status() -> None:
    """Provider health, quota state and benchmark scores."""
    from jarvis.models.scores import ScoreBook
    from jarvis.models.service import scores_path

    router, settings = _router_and_settings()
    book = ScoreBook.load(scores_path(settings))

    table = Table(title="Model status", header_style="bold")
    table.add_column("model")
    table.add_column("configured")
    table.add_column("health")
    table.add_column("score", justify="right")
    table.add_column("latency", justify="right")

    for card in router.registry.cards():
        health = router.health.get(card.key)
        overall = book.overall(card.key)
        table.add_row(
            card.key,
            "yes" if settings.provider_configured(card.provider) else "[dim]no[/]",
            health.describe(),
            f"{overall:.2f}" if overall is not None else "[dim]not measured[/]",
            f"{health.mean_latency_s:.1f}s" if health.mean_latency_s else "",
        )
    console.print(table)

    if len(book):
        best = Table(title="Best measured model per task", header_style="bold")
        best.add_column("task")
        best.add_column("model")
        best.add_column("score", justify="right")
        from jarvis.benchmark.runner import families

        for family in families():
            top = book.best_for(family)
            if top is not None:
                best.add_row(family.value, top.model_key, f"{top.score:.2f}")
        console.print(best)
    else:
        console.print(
            "[dim]No benchmark results yet. Run: jarvis models benchmark[/]"
        )


@models_app.command("refresh")
def models_refresh(
    force: bool = typer.Option(False, "--force", help="Ignore the cached catalogue."),
) -> None:
    """Ask each configured provider what models it currently offers."""
    import asyncio

    from jarvis.models.service import refresh_catalogue

    settings = load_settings()
    settings.ensure_dirs()
    configure_logging(settings.logging.level, settings.paths.log_dir)

    results = asyncio.run(refresh_catalogue(settings, force=force))
    table = Table(title="Model discovery", header_style="bold")
    table.add_column("provider")
    table.add_column("models", justify="right")
    table.add_column("source")
    for result in results:
        table.add_row(
            result.provider,
            str(len(result.cards)) if result.ok else "-",
            result.error or ("cache" if result.from_cache else "live"),
        )
    console.print(table)


@models_app.command("route")
def models_route(
    text: str = typer.Argument(..., help="A sample request."),
    with_tools: bool = typer.Option(False, "--tools", help="Pretend tools are available."),
    with_image: bool = typer.Option(False, "--image", help="Pretend an image is attached."),
) -> None:
    """Show which model would answer this, and why. Explains a routing decision."""
    from jarvis.benchmark.scenarios import TOOLS
    from jarvis.models.router import NoEligibleModel
    from jarvis.models.tasks import classify
    from jarvis.providers.llm.protocol import ImagePart, Message

    router, _ = _router_and_settings()
    images = (ImagePart(data=b"\x89PNG\r\n\x1a\n", label="sample"),) if with_image else ()
    messages = [Message(role="user", content=text, images=images)]
    profile = classify(messages, TOOLS if with_tools else None)

    console.print(f"[bold]task[/]: {profile.kind.value} ({profile.why})")
    console.print(f"[bold]needs[/]: {profile.requirements.describe()}")
    try:
        selection = router.select(profile)
    except NoEligibleModel as exc:
        console.print(f"[red]no eligible model[/]: {exc}")
        raise typer.Exit(1) from None
    console.print(f"[bold]chosen[/]: {selection.card.key} -- {selection.reason}")
    if selection.alternatives:
        console.print(
            "[bold]fallback[/]: "
            + " -> ".join(card.key for card in selection.alternatives[:4])
        )


@models_app.command("benchmark")
def models_benchmark(
    provider: str = typer.Option("", "--provider", help="Only benchmark this provider."),
    model: list[str] = typer.Option(
        [], "--model", help="Only these models (substring match). Repeatable."
    ),
    task: list[str] = typer.Option(
        [], "--task", help="Only these task families. Repeatable."
    ),
    pace: float = typer.Option(0.0, "--pace", help="Seconds between calls to a provider."),
    max_calls: int = typer.Option(0, "--max-calls", help="Override the call budget."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List what would run, and make no calls."
    ),
    save: bool = typer.Option(True, "--save/--no-save", help="Write the scores file."),
) -> None:
    """Measure every configured model against the benchmark scenarios.

    This spends real free-tier quota. The defaults are paced and budgeted; --dry-run
    shows the plan first.
    """
    import asyncio

    from jarvis.benchmark.runner import BenchmarkRunner
    from jarvis.benchmark.scenarios import all_scenarios
    from jarvis.models.scores import ScoreBook
    from jarvis.models.service import scores_path

    router, settings = _router_and_settings()
    cards = [
        card
        for card in router.registry.cards()
        if settings.provider_configured(card.provider)
        and (not provider or card.provider == provider)
        and (not model or any(m.lower() in card.model.lower() for m in model))
    ]
    scenarios = [s for s in all_scenarios() if not task or str(s.kind) in set(task)]

    if not cards:
        console.print("[red]No configured providers.[/] Set a key in .env first.")
        raise typer.Exit(1)
    if not scenarios:
        console.print(f"[red]No scenarios for task {task!r}.[/]")
        raise typer.Exit(1)

    budget = max_calls or settings.benchmark.max_calls
    console.print(
        f"{len(cards)} model(s) x {len(scenarios)} scenario(s), "
        f"budget {budget} calls, pace {pace or settings.benchmark.pace_s}s"
    )
    if dry_run:
        for card in cards:
            console.print(f"  {card.key}  [dim]{card.capabilities.describe()}[/]")
        return

    runner = BenchmarkRunner(
        settings,
        max_calls=budget,
        pace_s=pace or settings.benchmark.pace_s,
        timeout_s=settings.benchmark.timeout_s,
        give_up_after_429=settings.benchmark.give_up_after_429,
    )

    def show(result: Any) -> None:
        mark = "ok" if result.ok else "FAIL"
        console.print(
            f"  [dim]{result.model_key}[/] {result.scenario_id}: {mark} "
            f"{result.score:.2f} ({result.latency_s:.1f}s) {result.notes[:60]}"
        )

    report = asyncio.run(runner.run(cards, scenarios, on_result=show))

    table = Table(title="Benchmark", header_style="bold")
    table.add_column("model")
    table.add_column("task")
    table.add_column("score", justify="right")
    table.add_column("latency", justify="right")
    table.add_column("runs", justify="right")
    table.add_column("fail", justify="right")
    for model_key, family, score, latency, runs, failures in report.summary_rows():
        table.add_row(
            model_key, family, f"{score:.2f}", f"{latency:.1f}s", str(runs), str(failures)
        )
    console.print(table)
    console.print(
        f"{report.calls} call(s) in {report.duration_s:.0f}s"
        + (f" -- stopped early: {report.stopped_early}" if report.stopped_early else "")
    )

    if save:
        path = scores_path(settings)
        # Merged, never replaced. A run that covers three models must not erase what is
        # known about the other twelve, and a run that failed must not erase anything.
        merged = ScoreBook.load(path).merge(report.scorebook())
        merged.save(path)
        console.print(f"[dim]{len(merged)} score(s) written to {path}[/]")


@models_app.command("chains")
def models_chains(
    model: list[str] = typer.Option(
        [], "--model", help="Only these models (substring match). Repeatable."
    ),
    provider: str = typer.Option("", "--provider", help="Only this provider."),
    scenario: list[str] = typer.Option(
        [], "--scenario", help="Only these chain scenarios. Repeatable."
    ),
    pace: float = typer.Option(2.0, "--pace", help="Seconds between calls to a provider."),
    max_calls: int = typer.Option(200, "--max-calls", help="Model-call budget."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan, make no calls."),
    save: bool = typer.Option(True, "--save/--no-save", help="Merge into the scores file."),
) -> None:
    """Multi-tool benchmark v2: run real tool chains against mock tools.

    Unlike `benchmark`, this drives the whole loop -- model, tool, model again -- so it
    measures what a model does with a result it had not seen when it started. Results are
    stored under the `multi_tool` family, so routing picks them up directly.
    """
    import asyncio

    from jarvis.benchmark.chainrunner import ChainRunner
    from jarvis.benchmark.chains import all_chains
    from jarvis.models.providers import build_provider_for
    from jarvis.models.scores import ScoreBook
    from jarvis.models.service import scores_path

    router, settings = _router_and_settings()
    cards = [
        card
        for card in router.registry.cards()
        if settings.provider_configured(card.provider)
        and (not provider or card.provider == provider)
        and (not model or any(m.lower() in card.model.lower() for m in model))
    ]
    scenarios = [s for s in all_chains() if not scenario or s.id in set(scenario)]

    if not cards:
        console.print("[red]No matching configured models.[/]")
        raise typer.Exit(1)
    if not scenarios:
        console.print("[red]No matching scenarios.[/]")
        raise typer.Exit(1)

    console.print(
        f"{len(cards)} model(s) x {len(scenarios)} chain(s), "
        f"budget {max_calls} model calls, pace {pace}s"
    )
    if dry_run:
        for card in cards:
            console.print(f"  {card.key}  [dim]{card.capabilities.describe()}[/]")
        for entry in scenarios:
            console.print(f"    [dim]{entry.id}: {entry.tests}[/]")
        return

    runner = ChainRunner(
        build=lambda c: build_provider_for(c, settings),
        max_calls=max_calls,
        pace_s=pace,
        timeout_s=settings.benchmark.timeout_s,
        give_up_after_429=settings.benchmark.give_up_after_429,
    )

    def show(result: Any) -> None:
        if result.skipped:
            return
        mark = f"{result.score:.2f}" if result.ok else f"[red]{result.error_kind}[/]"
        missed = f" missed: {', '.join(result.failures[:3])}" if result.failures else ""
        console.print(
            f"  [dim]{result.model_key}[/] {result.scenario_id}: {mark} "
            f"({result.turns}t/{result.tool_calls}c, {result.latency_s:.1f}s){missed}"
        )

    report = asyncio.run(runner.run(cards, scenarios, on_result=show))

    table = Table(title="Multi-tool chains", header_style="bold")
    table.add_column("model")
    table.add_column("score", justify="right")
    table.add_column("latency", justify="right")
    table.add_column("ran", justify="right")
    table.add_column("failed", justify="right")
    for row in sorted(
        report.scorebook()._scores.values(), key=lambda s: -s.score
    ):
        table.add_row(
            row.model_key,
            f"{row.score:.2f}" if row.measured else "[dim]not measured[/]",
            f"{row.latency_s:.1f}s" if row.measured else "",
            str(row.successes),
            str(row.failures),
        )
    console.print(table)

    worst = report.failure_dimensions()
    if worst:
        console.print("\n[bold]Most-missed dimensions[/] (across all models):")
        for name, count in list(worst.items())[:8]:
            console.print(f"  {count:>3}x  {name}")

    console.print(f"\n{report.calls} model call(s) in {report.duration_s:.0f}s")
    if save:
        path = scores_path(settings)
        merged = ScoreBook.load(path).merge(report.scorebook())
        merged.save(path)
        console.print(f"[dim]{len(merged)} score(s) written to {path}[/]")


# --- tasks -----------------------------------------------------------------
# Developer-facing. Normal use never needs this: JARVIS plans when a request is
# structurally multi-step and says nothing about it. This is for answering "what did it
# actually do?" without reading the audit log.

task_app = typer.Typer(
    name="task",
    help="Inspect multi-step task execution. Phase 6B.",
    no_args_is_help=True,
)
app.add_typer(task_app)


@task_app.command("plan")
def task_plan(
    request: str = typer.Argument(..., help="A sample request."),
) -> None:
    """Show whether a request would be planned, and why. Makes no model call."""
    from jarvis.core.agent.route import decide_route
    from jarvis.core.tasks.planner import should_plan
    from jarvis.tools.builtin import builtin_tools
    from jarvis.tools.registry import ToolRegistry

    settings = load_settings()
    registry = ToolRegistry()
    registry.register_all(builtin_tools(include_memory=settings.memory.enabled))
    schemas = registry.schemas()
    decision = should_plan(request, schemas, enabled=settings.planner.enabled)
    route_decision = decide_route(
        request, tools=schemas, planning_enabled=settings.planner.enabled
    )

    console.print(f"[bold]request[/]: {request}")
    console.print(f"[bold]route[/]: {route_decision.kind.value} ({route_decision.reason})")
    console.print(f"[bold]classified[/]: {decision.kind.value}")
    console.print(
        f"[bold]planned[/]: {'yes' if decision.plan_it else 'no'} -- {decision.reason}"
    )
    if not decision.plan_it:
        console.print("[dim]It would run as a single direct turn, as before Phase 6B.[/]")


@task_app.command("limits")
def task_limits() -> None:
    """The bounds a task runs inside. Every one is configuration, not a constant."""
    settings = load_settings()
    table = Table(title="Task limits", header_style="bold")
    table.add_column("limit")
    table.add_column("value", justify="right")
    table.add_column("what it bounds")
    p = settings.planner
    rows = [
        ("planner.enabled", str(p.enabled), "whether planning happens at all"),
        ("max_steps", str(p.max_steps), "plan length"),
        ("max_tool_calls", str(p.max_tool_calls), "tool calls per task"),
        ("max_model_calls", str(p.max_model_calls), "model calls per task (the hard ceiling)"),
        ("max_replans", str(p.max_replans), "plan revisions"),
        ("max_recovery_attempts", str(p.max_recovery_attempts), "bounded recovery attempts"),
        ("max_step_attempts", str(p.max_step_attempts), "attempts per step, incl. its recoveries"),
        ("max_seconds", f"{p.max_seconds:.0f}", "wall clock per task"),
        ("step_iterations", str(p.step_iterations), "model calls per step"),
        ("verify_steps", str(p.verify_steps), "deterministic verification after each step"),
        ("agent.max_iterations", str(settings.agent.max_iterations), "the direct loop"),
    ]
    for name, value, why in rows:
        table.add_row(name, value, why)
    console.print(table)


def _task_store() -> Any:
    """The persistent task store, read straight from the database. No model, no wiring."""
    from jarvis.core.tasks.store import TaskStore
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    if not settings.memory.enabled:
        return None, None
    memory = MemoryService.open(settings.paths.db_path, settings=settings)
    return TaskStore(memory.store), memory


def _render_task_detail(task: Any) -> None:
    from jarvis.core.tasks.state import StepStatus

    done = len([s for s in task.steps if s.status.finished])
    console.print(f"[bold]{task.task_id}[/]  {escape(task.objective)}")
    console.print(
        f"  status [bold]{task.status.value}[/]"
        f"  ·  {done}/{len(task.steps)} step(s)"
        f"  ·  {task.model_calls} model call(s)"
        f"  ·  {task.recovery_attempts} recovery attempt(s)"
        # Shown only when it happened. `jarvis task ...` has listed "plan revisions" as a
        # configured budget since Phase 6B while nothing ever incremented the counter;
        # now that a revision is a real thing, a task that had one says so (Phase 9B).
        + (
            f"  ·  plan v{task.plan_version} after {task.replans} revision(s)"
            if task.replans
            else ""
        )
    )
    if task.criteria:
        # What "done" meant for this task, and whether it was shown (Phase 9C). Shown
        # only when there are any: most tasks state no checkable condition, and a line
        # saying "0 requirements" would be noise on every one of them.
        console.print("  [bold]done when[/]:")
        for criterion in task.criteria:
            mark = "green" if criterion.satisfied else "yellow"
            console.print(f"    [{mark}]·[/] {escape(criterion.describe())}")
    if task.route_kind:
        console.print(f"  route: {task.route_kind}   origin: {task.origin}")
    # What this task was allowed to *propose*. Not a permission record: a consequential
    # step inside it still stopped and asked, and this says nothing about the answer.
    console.print(f"  authority: {escape(task.contract.describe())}")
    if task.contract.note:
        console.print(f"  [dim]{escape(task.contract.note)}[/]")
    marks = {
        StepStatus.DONE: "[green]ok[/]", StepStatus.EMPTY: "[dim]empty[/]",
        StepStatus.FAILED: "[red]failed[/]", StepStatus.SKIPPED: "[dim]skipped[/]",
        StepStatus.BLOCKED: "[yellow]blocked[/]", StepStatus.RUNNING: "running",
        StepStatus.PENDING: "[dim]pending[/]", StepStatus.INTERRUPTED: "[yellow]interrupted[/]",
    }
    for i, step in enumerate(task.steps, 1):
        vline = ""
        if step.verification_detail is not None:
            vline = f"  [dim](verified: {step.verification_detail.status})[/]"
        console.print(f"  {i}. {marks[step.status]:>16}  {escape(step.objective)}{vline}")
    if task.failure_reason:
        console.print(f"  [yellow]stopped: {escape(task.failure_reason)}[/]")
    if task.final_answer:
        console.print(f"  [dim]answer: {escape(task.final_answer[:200])}[/]")


@task_app.command("status")
def task_status(
    all_tasks: bool = typer.Option(False, "--all", help="Show recent finished tasks too."),
) -> None:
    """The current or most recent task, read from durable storage.

    Works after a restart: planned tasks are persisted step by step (Phase 8B), so this
    shows real state rather than pretending to a history the process does not keep.
    """
    store, memory = _task_store()
    if store is None:
        console.print("[dim]Memory is switched off, so tasks are not persisted.[/]")
        return
    try:
        active = store.active_task()
        recent = store.recent_tasks(limit=10)
        if active is not None:
            console.print("[bold]Interrupted / in-flight task[/] "
                          "(run `jarvis task resume` to continue it):\n")
            _render_task_detail(active)
        elif recent:
            console.print("[bold]Most recent task[/]:\n")
            _render_task_detail(recent[0])
        else:
            console.print("[dim]No tasks have run yet.[/]")
            return

        if all_tasks and recent:
            console.print("\n[bold]Recent tasks[/]:")
            table = Table(header_style="bold")
            table.add_column("task")
            table.add_column("status")
            table.add_column("steps", justify="right")
            table.add_column("objective")
            for task in recent:
                done = len([s for s in task.steps if s.status.finished])
                table.add_row(
                    task.task_id,
                    task.status.value,
                    f"{done}/{len(task.steps)}",
                    escape(task.objective[:56]),
                )
            console.print(table)
        console.print(
            "\n[dim]'inconclusive' means an action ran but success could not be "
            "confirmed -- not a claim either way. Persisted state is execution "
            "state, never permission or approval state.[/]"
        )
    finally:
        if memory is not None:
            memory.close()


@task_app.command("resume")
def task_resume(
    llm: str | None = typer.Option(None, help="gemini | ollama | scripted"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Continue an interrupted task from where it durably left off.

    Completed steps are not re-run. A step that was mid-flight when the previous process
    ended is resolved conservatively -- reads are repeated, a consequential call is
    judged from the evidence already recorded and never repeated.
    """
    asyncio.run(_task_resume(llm, verbose))


async def _task_resume(llm: str | None, verbose: bool) -> None:
    from jarvis.app import build_application

    try:
        application = build_application(load_settings(**_overrides(llm, verbose)))
    except JarvisError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    renderer = ConsoleRenderer(console, verbose=verbose)
    renderer.attach(application.bus)
    session_id = new_session_id()
    try:
        async with application.session(session_id, label="resume"):
            await _resume_task(application, session_id)
    finally:
        renderer.detach()
        application.close()


async def _resume_task(application: Application, session_id: str) -> None:
    """Continue the interrupted task, if there is one. Resumes nothing on its own."""
    from jarvis.tools.base import ToolContext

    tasks = application.tasks
    if tasks is None:
        console.print("[dim]The task runner is switched off.[/]")
        return
    pending = tasks.resumable()
    if pending is None:
        console.print("[dim]No interrupted task to resume.[/]")
        return
    console.print(f"[bold]Resuming[/] {pending.task_id}: {escape(pending.objective)}\n")
    ctx = ToolContext(session_id=session_id, settings=application.settings,
                      memory=application.memory, bus=application.bus,
                      extras=application.tool_extras)
    schemas = application.registry.schemas()
    task = await tasks.resume(ctx, schemas)
    if task is None:
        console.print("[dim]Nothing to resume.[/]")
        return
    console.print()
    _render_task_detail(task)


# --- assignments -----------------------------------------------------------
# Phase 7A. Read, analyse, prepare -- never submit. These commands are the
# deterministic half: `pending` and `show` make no model call at all, and
# `inspect` makes exactly one (to structure the brief). None of them can write.

assignments_app = typer.Typer(
    name="assignments",
    help="Understand and prepare Classroom assignments. Read/analyse/prepare -- never submit.",
    no_args_is_help=True,
)
app.add_typer(assignments_app)


@assignments_app.command("pending")
def assignments_pending(
    days: int | None = typer.Option(None, "--days", help="Only work due within N days."),
) -> None:
    """Your outstanding assignments, correlated with your submissions. Deterministic."""
    from jarvis.core.assignments import AssignmentService

    async def _pending(service: Any) -> Any:
        return await service.pending_assignments(within_days=days)

    board = _run_classroom(_pending)
    summaries = AssignmentService().pending(board)  # type: ignore[arg-type]
    if not summaries:
        console.print("[dim]Nothing outstanding.[/]")
        return
    for summary in summaries:
        console.print(escape(summary.describe()))


@assignments_app.command("show")
def assignments_show(
    reference: str = typer.Argument(..., help="A loose reference: 'my compiler lab'."),
) -> None:
    """Resolve a loose reference to one assignment. No model call -- pure matching."""
    from datetime import UTC, datetime

    from jarvis.core.assignments import AssignmentService

    service_obj = AssignmentService()

    async def _board(service: Any) -> Any:
        return await service.assignment_board()

    board = _run_classroom(_board)
    zone = _classroom_timezone()
    summaries = service_obj.summaries(board)  # type: ignore[arg-type]
    resolution = service_obj.resolve(
        reference, summaries, now=datetime.now(UTC), zone=zone
    )
    console.print(escape(resolution.describe()))
    if resolution.resolved and resolution.match is not None:
        m = resolution.match
        console.print(
            f"[dim]course {m.ref.course_id}, assignment {m.ref.source_id}[/]"
        )


@assignments_app.command("inspect")
def assignments_inspect(
    reference: str = typer.Argument(..., help="A loose reference, or a course:work id."),
) -> None:
    """Read the brief and lay out what it asks for. One model call, brief treated as untrusted."""
    from datetime import UTC, datetime

    from jarvis.app import _build_brain
    from jarvis.core.assignments import AssignmentService
    from jarvis.core.assignments.understand import understand

    service_obj = AssignmentService()

    async def _resolve_and_read(service: Any) -> Any:
        if ":" in reference and " " not in reference:
            course_id, coursework_id = reference.split(":", 1)
        else:
            board = await service.assignment_board()
            summaries = service_obj.summaries(board)
            resolution = service_obj.resolve(
                reference, summaries, now=datetime.now(UTC), zone=service.timezone
            )
            if not (resolution.resolved and resolution.match is not None):
                return ("unresolved", resolution)
            course_id = resolution.match.ref.course_id
            coursework_id = resolution.match.ref.source_id
        coursework = await service.get_coursework(course_id, coursework_id)
        course = await service.get_course(course_id)
        return ("ok", (course, coursework))

    result: Any = _run_classroom(_resolve_and_read)
    kind, payload = result
    if kind == "unresolved":
        console.print(escape(payload.describe()))
        raise typer.Exit(code=1)
    course, coursework = payload
    if coursework is None:
        console.print("[red]That assignment could not be read.[/]")
        raise typer.Exit(code=1)

    llm = _build_brain(load_settings())
    requirements = asyncio.run(
        understand(coursework.title, coursework.description, llm)
    )
    console.print(f"[bold]{escape(coursework.title)}[/]")
    if course is not None:
        console.print(f"[dim]{escape(course.label())}[/]")
    console.print()
    console.print(escape(requirements.render()))
    if requirements.analysis_failed:
        console.print("\n[yellow]The brief could not be fully analysed; shallow reading.[/]")
    console.print("\n[dim]Analysis only. Nothing was prepared, submitted or sent.[/]")


@assignments_app.command("work")
def assignments_work(
    reference: str = typer.Argument(..., help="A loose reference: 'my compiler lab'."),
    llm: str | None = typer.Option(None, help="Pin an LLM provider (else the router decides)."),
) -> None:
    """Prepare an assignment: resolve, understand, plan, draft locally, verify, present.

    This runs the full workbench through the ordinary agent loop, so every file write
    asks for confirmation at this terminal. Nothing is submitted, sent or uploaded --
    the work is left on your machine for review.
    """
    from jarvis.app import build_application

    try:
        application = build_application(load_settings(**_overrides(llm, verbose=False)))
    except JarvisError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    renderer = ConsoleRenderer(console, verbose=False)
    renderer.attach(application.bus)
    session_id = new_session_id()

    async def work() -> Any:
        # Same bracket as the interactive entrypoints, so a short-lived command's
        # session is described on the bus exactly as a long-lived one is (F-7).
        async with application.session(session_id, label="assignments-work"):
            return await application.agent.run(
                f"work on my {reference} assignment", session_id
            )

    try:
        result = asyncio.run(work())
        console.print()
        console.print(escape(result.text))
        if not result.ok:
            raise typer.Exit(code=1)
    finally:
        renderer.detach()
        application.close()


@assignments_app.command("verify")
def assignments_verify(
    reference: str = typer.Argument(..., help="A loose reference, or a course:work id."),
) -> None:
    """Check local drafts for an assignment against its requirements. Deterministic.

    Resolves the assignment, reads the brief once, then verifies whatever is already in
    that assignment's work folder. Makes no changes and no submission.
    """
    from datetime import UTC, datetime

    from jarvis.app import _build_brain
    from jarvis.core.assignments import AssignmentService
    from jarvis.core.assignments.coordinator import _choose_work_dir
    from jarvis.core.assignments.understand import understand
    from jarvis.core.assignments.verify import overall_outcome, verify_all
    from jarvis.core.assignments.workbench import _discover_products, _read_products
    from jarvis.core.tasks.state import Task

    settings = load_settings()
    service_obj = AssignmentService()

    async def _read(service: Any) -> Any:
        board = await service.assignment_board()
        summaries = service_obj.summaries(board)
        resolution = service_obj.resolve(
            reference, summaries, now=datetime.now(UTC), zone=service.timezone
        )
        if not (resolution.resolved and resolution.match is not None):
            return ("unresolved", resolution)
        match = resolution.match
        cw = await service.get_coursework(match.ref.course_id, match.ref.source_id)
        return ("ok", (match, cw))

    read_result: Any = _run_classroom(_read)
    kind, payload = read_result
    if kind == "unresolved":
        console.print(escape(payload.describe()))
        raise typer.Exit(code=1)
    match, coursework = payload
    if coursework is None:
        console.print("[red]That assignment could not be read.[/]")
        raise typer.Exit(code=1)

    requirements = asyncio.run(
        understand(coursework.title, coursework.description, _build_brain(settings))
    )
    work_dir = _choose_work_dir(settings, match.ref)
    products = _discover_products(Task(objective="verify", session_id="v"), work_dir, settings)
    if not products:
        console.print(
            f"[yellow]No prepared work found under {escape(work_dir or '(no work dir)')}.[/]"
        )
        console.print("[dim]Run:[/] jarvis assignments work \"" + escape(reference) + '"')
        raise typer.Exit(code=1)

    texts = _read_products(products, settings)
    checks = verify_all(requirements, products=products, file_texts=texts)
    outcome, reason = overall_outcome(products, checks)

    console.print(f"[bold]{escape(coursework.title)}[/]  [dim]{escape(work_dir)}[/]\n")
    for product in products:
        console.print(f"  - {escape(product.describe())}")
    console.print()
    for check in checks:
        console.print("  " + escape(check.describe()))
    console.print(f"\n[bold]{escape(outcome.value.upper())}[/] -- {escape(reason)}")
    console.print("[dim]Nothing was submitted, sent or uploaded.[/]")


@assignments_app.command("status")
def assignments_status(
    reference: str = typer.Argument(..., help="A loose reference: 'my compiler lab'."),
) -> None:
    """What is already prepared locally for an assignment. No model call, no changes."""
    from datetime import UTC, datetime

    from jarvis.core.assignments import AssignmentService
    from jarvis.core.assignments.coordinator import _choose_work_dir
    from jarvis.tools.fs_sandbox import Sandbox, SandboxError

    settings = load_settings()
    service_obj = AssignmentService()

    async def _board(service: Any) -> Any:
        return await service.assignment_board()

    board = _run_classroom(_board)
    zone = _classroom_timezone()
    summaries = service_obj.summaries(board)  # type: ignore[arg-type]
    resolution = service_obj.resolve(
        reference, summaries, now=datetime.now(UTC), zone=zone
    )
    console.print(escape(resolution.describe()))
    if not (resolution.resolved and resolution.match is not None):
        raise typer.Exit(code=1)

    work_dir = _choose_work_dir(settings, resolution.match.ref)
    console.print(f"[dim]work folder: {escape(work_dir or '(none available)')}[/]")
    try:
        base = Sandbox.from_settings(settings).resolve(work_dir, must_exist=True)
    except SandboxError:
        console.print("[yellow]Nothing prepared yet.[/]")
        return
    files = sorted(p for p in base.path.rglob("*") if p.is_file())
    if not files:
        console.print("[yellow]Work folder exists but is empty.[/]")
        return
    console.print(f"[green]{len(files)} file(s) prepared:[/]")
    for path in files:
        console.print(f"  - {escape(path.relative_to(base.root).as_posix())}")


def _classroom_timezone() -> Any:
    """The user's timezone as the Classroom service sees it, without a network call."""
    service, memory = _classroom_service()
    try:
        return service.timezone  # type: ignore[attr-defined]
    finally:
        if memory is not None:
            memory.close()  # type: ignore[attr-defined]


# --- Phase 7C: human review + approval of prepared work -------------------


def _review_service() -> tuple[Any, Any, Any]:
    """A ReviewService over the real database, for the approve/reject/review commands."""
    from jarvis.core.assignments.review_service import ReviewService
    from jarvis.core.assignments.review_store import ReviewStore
    from jarvis.core.audit.log import AuditLog
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    settings.ensure_dirs()
    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    store = memory.store if memory is not None else None
    audit = AuditLog(store=store, jsonl_path=settings.paths.audit_path)
    return ReviewService(ReviewStore(store), audit=audit), memory, settings


def _assignment_key_for(reference: str) -> str:
    from datetime import UTC, datetime

    from jarvis.core.assignments import AssignmentService

    service_obj = AssignmentService()

    async def _board(service: Any) -> Any:
        return await service.assignment_board()

    board = _run_classroom(_board)
    zone = _classroom_timezone()
    summaries = service_obj.summaries(board)  # type: ignore[arg-type]
    resolution = service_obj.resolve(reference, summaries, now=datetime.now(UTC), zone=zone)
    if not (resolution.resolved and resolution.match is not None):
        console.print(escape(resolution.describe()))
        raise typer.Exit(code=1)
    ref = resolution.match.ref
    return f"{ref.source}:{ref.source_id}:{ref.course_id}"


@assignments_app.command("review")
def assignments_review(
    reference: str = typer.Argument(..., help="A loose reference: 'my compiler lab'."),
) -> None:
    """Show the pending review for an assignment's prepared work. No model call.

    Re-checks the reviewed files first: if any has changed since the review was made,
    the review is marked stale and you are told to review the current version.
    """
    key = _assignment_key_for(reference)
    reviews, memory, settings = _review_service()
    try:
        review = reviews.latest_for_assignment(key)
        if review is None:
            console.print("[yellow]No review yet for that assignment.[/]")
            console.print(
                '[dim]Prepare it first:[/] jarvis assignments work "'
                + escape(reference) + '"'
            )
            raise typer.Exit(code=1)
        review = reviews.refresh(review.review_id, settings) or review
        console.print(escape(reviews.render(review)))
        if review.status.is_open:
            console.print(
                f"\n[dim]To decide:[/] jarvis assignments approve {review.review_id}"
                f"  ·  reject {review.review_id}  ·  changes {review.review_id} \"...\""
            )
    finally:
        if memory is not None:
            memory.close()


@assignments_app.command("review-status")
def assignments_review_status(
    reference: str = typer.Argument(..., help="A loose reference: 'my compiler lab'."),
) -> None:
    """One line: which review exists for an assignment and where it stands."""
    key = _assignment_key_for(reference)
    reviews, memory, settings = _review_service()
    try:
        review = reviews.latest_for_assignment(key)
        if review is None:
            console.print("[yellow]No review.[/]")
            raise typer.Exit(code=1)
        review = reviews.refresh(review.review_id, settings) or review
        ok, notes = reviews.check_current(review, settings)
        console.print(
            f"[bold]{review.review_id}[/]  {review.describe_state()}  "
            f"[dim]fingerprint {review.fingerprint[:12]}[/]"
        )
        console.print(f"[dim]assignment[/] {escape(review.title)}  ·  {escape(review.course_name)}")
        console.print(f"[dim]products[/] {len(review.snapshot.products)}  "
                      f"[dim]outcome[/] {review.snapshot.outcome}")
        if not ok:
            console.print(f"[yellow]drift:[/] {escape('; '.join(notes))}")
    finally:
        if memory is not None:
            memory.close()


@assignments_app.command("approve")
def assignments_approve(
    review_id: str = typer.Argument(..., help="The review id from `jarvis assignments review`."),
) -> None:
    """Approve prepared work you have reviewed. Explicit and user-originated.

    This records that you accept the local prepared work exactly as it is now. It does
    NOT submit, send, upload or turn in anything -- there is no such command. If any
    reviewed file has changed since the review was made, approval is refused.
    """
    from jarvis.core.assignments.review import ReviewInvalid

    reviews, memory, settings = _review_service()
    try:
        review = reviews.approve(review_id, actor="human:cli", settings=settings)
    except ReviewInvalid as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from None
    finally:
        if memory is not None:
            memory.close()
    console.print(f"[green]Review {review.review_id} approved.[/]")
    console.print(
        "[dim]Recorded: you accept this prepared local work. Nothing was submitted, "
        "sent or uploaded. Hand it in yourself when you're ready.[/]"
    )


@assignments_app.command("reject")
def assignments_reject(
    review_id: str = typer.Argument(...),
    reason: str = typer.Argument("", help="Optional note on why."),
) -> None:
    """Reject prepared work. Nothing is changed or removed."""
    from jarvis.core.assignments.review import ReviewDecision, ReviewInvalid

    reviews, memory, settings = _review_service()
    try:
        reviews.decide(
            review_id, ReviewDecision.REJECT, actor="human:cli", settings=settings, reason=reason
        )
    except ReviewInvalid as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from None
    finally:
        if memory is not None:
            memory.close()
    console.print(f"[yellow]Review {escape(review_id)} rejected.[/] The files are untouched.")


@assignments_app.command("changes")
def assignments_changes(
    review_id: str = typer.Argument(...),
    reason: str = typer.Argument(..., help="What to change."),
) -> None:
    """Ask for changes to prepared work. Invalidates the review; the old approval is void."""
    from jarvis.core.assignments.review import ReviewDecision, ReviewInvalid

    reviews, memory, settings = _review_service()
    try:
        review = reviews.decide(
            review_id,
            ReviewDecision.REQUEST_CHANGES,
            actor="human:cli",
            settings=settings,
            reason=reason,
        )
    except ReviewInvalid as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from None
    finally:
        if memory is not None:
            memory.close()
    console.print(f"[yellow]Review {review.review_id} marked changes-requested.[/]")
    console.print(
        '[dim]Prepare the revised version with:[/] jarvis assignments work "'
        + escape(review.title) + '"  (then review and approve that.)'
    )


# --- Phase 7D: submission preparation, staging, and the mock-only boundary -----
#
# There is deliberately no `jarvis assignments submit`. The only command that runs a
# submission says `submit-mock`, because that is what it does: the sole registered
# provider is the simulated Classroom backend and no live write adapter exists in this
# build. A future real one is a separate phase and a separate review.


def _submission_stack() -> tuple[Any, Any, Any, Any]:
    """Review, submission and staging services over the real database."""
    from jarvis.core.assignments.review_service import ReviewService
    from jarvis.core.assignments.review_store import ReviewStore
    from jarvis.core.assignments.submission_service import SubmissionService
    from jarvis.core.assignments.submission_store import SubmissionStore
    from jarvis.core.audit.log import AuditLog
    from jarvis.google.classroom.mock_submission import MockClassroomSubmissionProvider
    from jarvis.google.classroom.submission_provider import SubmissionProviderRegistry
    from jarvis.google.drive.staging import build_staging_service
    from jarvis.google.service import GoogleAuthService
    from jarvis.memory.service import MemoryService

    settings = load_settings()
    settings.ensure_dirs()
    memory = (
        MemoryService.open(settings.paths.db_path, settings=settings)
        if settings.memory.enabled
        else None
    )
    store = memory.store if memory is not None else None
    audit = AuditLog(store=store, jsonl_path=settings.paths.audit_path)
    auth = GoogleAuthService(settings, store=store)

    registry = SubmissionProviderRegistry()
    registry.register(MockClassroomSubmissionProvider())
    reviews = ReviewService(ReviewStore(store), audit=audit)
    submissions = SubmissionService(
        SubmissionStore(store), registry, reviews=reviews, audit=audit
    )
    staging = build_staging_service(settings, auth)
    return submissions, staging, memory, settings


def _artifacts_from_review(review: Any) -> tuple[Any, ...]:
    """The submission artifact set, taken from the APPROVED review and nowhere else.

    The model never chooses what is submitted: the set is exactly the work products the
    user reviewed, carrying the hashes they were approved with.
    """
    from jarvis.core.assignments.submission import SubmissionArtifact

    return tuple(
        SubmissionArtifact(
            path=product.path,
            filename=product.path.rsplit("/", 1)[-1],
            kind=product.kind,
            size_bytes=product.size_bytes,
            sha256=product.sha256,
        )
        for product in review.snapshot.products
    )


def _resolve_destination(
    submissions: Any, review: Any, key: str, registry: Any
) -> tuple[Any, str, tuple[str, ...]]:
    """The destination read from the registered backend, plus any blocker.

    In this phase the backend is the simulated one, so a preflight for an assignment it
    has no record of reports that honestly rather than inventing a target.
    """
    from jarvis.core.assignments.submission import SubmissionDestination

    if review is None:
        return None, "unknown", ("there is no review for that assignment.",)
    parts = key.split(":")
    coursework_id = parts[1] if len(parts) > 1 else ""
    course_id = parts[2] if len(parts) > 2 else ""
    provider = registry.provider
    if provider is None:
        return None, "unknown", ("no submission provider is registered.",)
    try:
        observed = asyncio.run(
            provider.read_submission(course_id=course_id, coursework_id=coursework_id)
        )
    except Exception:
        return (
            None,
            "unknown",
            (
                "the simulated Classroom backend has no submission record for this "
                "assignment, so there is nothing to target. Live Classroom submission "
                "is deliberately not implemented in this build.",
            ),
        )
    destination = SubmissionDestination(
        provider=provider.name,
        account_role="college",
        account_key=review.snapshot.account_label,
        course_id=course_id,
        coursework_id=coursework_id,
        destination_id=str(observed.get("submission_id", "")),
        course_name=review.course_name,
        coursework_title=review.title,
    )
    return destination, str(observed.get("state", "unknown")), ()


@assignments_app.command("submit-check")
def assignments_submit_check(
    reference: str = typer.Argument(..., help="A loose reference: 'my compiler lab'."),
) -> None:
    """Read-only preflight: could this be submitted, and what would go where?

    Submits nothing, confirms nothing, changes nothing. It reports the destination, the
    exact artifacts and their hashes, the current submission state, and every blocker.
    """
    key = _assignment_key_for(reference)
    submissions, staging, memory, settings = _submission_stack()
    reviews, registry = submissions.reviews, submissions.provider_registry
    try:
        review = reviews.latest_for_assignment(key)
        artifacts = _artifacts_from_review(review) if review is not None else ()
        destination, observed, extra = _resolve_destination(
            submissions, review, key, registry
        )
        preflight = submissions.preflight(
            review=review,
            destination=destination,
            artifacts=artifacts,
            observed_state=observed,
            settings=settings,
            account_label=(staging.account_id() or "(no personal account)"),
            extra_blockers=extra,
        )
        console.print(escape(preflight.render()))
        if not (preflight.ok and review is not None and destination is not None):
            raise typer.Exit(code=1)
        intent = submissions.build_intent(
            review=review,
            destination=destination,
            artifacts=artifacts,
            observed_state=observed,
        )
        console.print(f"\n[bold]Submission id:[/] {intent.intent_id}")
        console.print(
            f"[dim]Stage a Drive copy:[/] jarvis assignments stage {intent.intent_id}"
        )
        console.print(
            f"[dim]Confirm and run the mock:[/] "
            f"jarvis assignments submit-mock {intent.intent_id}"
        )
    finally:
        if memory is not None:
            memory.close()


@assignments_app.command("stage")
def assignments_stage(
    intent_id: str = typer.Argument(..., help="The submission id from submit-check."),
) -> None:
    """Copy the approved artifacts to your PERSONAL Google Drive. Not a submission.

    Staging is storage. It puts a copy in a JARVIS folder in your own Drive so the work
    exists somewhere other than this laptop. It does not hand anything in, and it
    cannot: nothing in the staging path can reach Classroom.
    """
    from jarvis.google.drive.errors import DriveError

    submissions, staging, memory, _settings = _submission_stack()
    try:
        intent = submissions.get_intent(intent_id)
        if intent is None:
            console.print("[red]No submission with that id. Run submit-check first.[/]")
            raise typer.Exit(code=1)
        account = staging.account_id()
        if account is None:
            console.print(
                "[red]No personal Google account is bound to the 'personal' role.[/]"
            )
            console.print(
                "[dim]Staging never falls back to another account. Run:[/] "
                "jarvis drive stage-login"
            )
            raise typer.Exit(code=1)

        console.print(f"[bold]Staging to your personal Drive[/] ({escape(account)})")
        for artifact in intent.artifacts:
            console.print(f"  - {escape(artifact.describe())}")
        console.print("[dim]This is a cloud copy. It does NOT submit anything.[/]")
        if not typer.confirm("Upload these to your personal Drive?"):
            console.print("[yellow]Nothing was uploaded.[/]")
            raise typer.Exit(code=1)

        async def _stage() -> list[str]:
            folder = await staging.ensure_folder(intent.assignment_key)
            done: list[str] = []
            for artifact in intent.artifacts:
                copy = await staging.stage_artifact(
                    artifact.path,
                    assignment_key=intent.assignment_key,
                    folder_id=folder,
                )
                ok, note = await staging.verify_staged(copy)
                done.append(f"{copy.describe()} -- {'verified' if ok else note}")
            return done

        try:
            staged = asyncio.run(_stage())
        except DriveError as exc:
            console.print(f"[red]{escape(exc.message)}[/]")
            raise typer.Exit(code=1) from None
        for line in staged:
            console.print(f"  [green]staged[/] {escape(line)}")
        console.print(
            "\n[dim]Staged, not submitted. Drive holds a copy; Classroom has nothing.[/]"
        )
    finally:
        if memory is not None:
            memory.close()


@assignments_app.command("submit-mock")
def assignments_submit_mock(
    intent_id: str = typer.Argument(..., help="The submission id from submit-check."),
) -> None:
    """Confirm and run a submission against the SIMULATED Classroom backend.

    A developer/verification command. It exercises the real gates -- the approved
    review, the intent fingerprint, a fresh confirmation, the final preflight and the
    deterministic verification -- against a mock provider. Nothing reaches a real Google
    Classroom; no live submission adapter exists in this build.
    """
    from jarvis.core.assignments.submission import SubmissionInvalid

    submissions, _staging, memory, settings = _submission_stack()
    try:
        intent = submissions.get_intent(intent_id)
        if intent is None:
            console.print("[red]No submission with that id. Run submit-check first.[/]")
            raise typer.Exit(code=1)

        console.print(escape(intent.describe()))
        console.print(
            "\n[yellow]This runs against the SIMULATED Classroom backend "
            f"({escape(intent.destination.provider)}).[/]"
        )
        console.print("[dim]Nothing reaches a real Classroom.[/]")
        if not typer.confirm("Submit these exact artifacts?"):
            console.print("[yellow]Nothing was submitted.[/]")
            raise typer.Exit(code=1)

        try:
            confirmation = submissions.confirm(intent.intent_id, actor="human:cli")
            result, verification = asyncio.run(
                submissions.execute(
                    intent.intent_id,
                    confirmation_id=confirmation.confirmation_id,
                    settings=settings,
                )
            )
        except SubmissionInvalid as exc:
            console.print(f"[red]{escape(str(exc))}[/]")
            raise typer.Exit(code=1) from None

        style = "green" if verification.conclusive_success else "yellow"
        console.print(f"\n[{style}]{escape(verification.headline())}[/]")
        console.print(escape(verification.describe()))
        console.print(
            f"\n[dim]Backend: {escape(result.provider)} (simulated). "
            "No real Classroom was contacted.[/]"
        )
        if not verification.conclusive_success:
            raise typer.Exit(code=1)
    finally:
        if memory is not None:
            memory.close()


@drive_app.command("stage-login")
def drive_stage_login(
    hint: str | None = typer.Option(
        None, "--hint", help="Pre-select this address on Google's account chooser."
    ),
) -> None:
    """Authorise JARVIS to create files in your PERSONAL Drive, for assignment staging.

    A separate grant from `drive login`, and a narrower one than it sounds. The scope is
    ``drive.file``: access to files **this application creates**, and nothing else. Every
    document already in the Drive stays invisible to it -- not as a promise about the
    code, but because the token cannot address them.

    It is used for one thing: putting a copy of coursework you have already reviewed and
    approved into a JARVIS folder in your own Drive. It cannot submit anything, and it
    cannot share, move or delete a file JARVIS did not put there.
    """
    from jarvis.google.drive.staging import STAGING_ROOT, build_staging_service
    from jarvis.google.drive.staging_scopes import DRIVE_STAGING_SCOPES
    from jarvis.google.errors import GoogleAuthError
    from jarvis.google.service import GoogleAuthService

    settings = load_settings()
    auth = GoogleAuthService(settings)
    if not auth.is_configured():
        console.print(
            "[yellow]No OAuth client is installed yet, so there is nothing to sign in to.[/]"
        )
        console.print("[bold]Run first:[/] jarvis google setup")
        raise typer.Exit(code=1)

    console.print("[dim]Requesting permission to create files in Google Drive:[/]")
    for scope in DRIVE_STAGING_SCOPES:
        console.print(f"  [dim]{escape(scope)}[/]")
    console.print(
        "\n[dim]This grant reaches only files JARVIS itself creates. Your existing "
        f"Drive files stay invisible to it. Staged work goes in {escape(STAGING_ROOT)}/.[/]"
    )
    console.print(
        "\n[bold yellow]Sign in with your PERSONAL Google account[/] — not the college "
        "one. Staging never falls back to another account."
    )
    console.print("[dim]Your browser is opening.[/]\n")

    staging = build_staging_service(settings, auth)
    try:
        label = asyncio.run(staging.authorize(login_hint=hint or ""))
    except GoogleAuthError as exc:
        console.print(f"[red]{escape(exc.message)}[/]")
        if exc.remediation:
            console.print(f"[dim]{escape(exc.remediation)}[/]")
        raise typer.Exit(code=1) from None

    console.print(f"[green]Drive staging authorised for {escape(label)}.[/]")
    console.print("[dim]Check it with:[/] jarvis doctor")

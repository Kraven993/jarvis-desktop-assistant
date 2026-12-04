"""What kind of job this is, and therefore what it needs.

Classification is **deterministic and done by JARVIS**, not by asking a model. That is a
security property rather than a performance one: if the active model decided what kind of
task it was looking at, it would be deciding its own capability requirements, and a model
that wanted to avoid a stricter sibling could simply declare every job "casual". So the
signal comes from facts the caller already holds -- are there images attached, is there a
response schema, how long is the prompt -- and from bounded keyword evidence read off the
user's own words, never from the model's opinion.

**Tool availability is not evidence of intent.** Whether the caller offered tool schemas
says something about what JARVIS *can* do, not about what the user *asked* for. "How's it
going?" is casual conversation whether or not sixty-six tools happen to be loaded. So the
presence of tools feeds :class:`~jarvis.models.capabilities.Requirements` (a model that
will be handed tools must be able to call them) and nothing else. An earlier version used
``has_tools`` as the catch-all that decided a request was tool work; against the real
registry that collapsed almost every utterance into ``tool_use`` and left the planner and
the model router reading one value for everything. Intent now comes from the utterance.

The families here double as the benchmark's scenario families, so "which model is best at
tool selection" is a question with a measured answer that maps onto a routing decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from jarvis.models.capabilities import Requirements
from jarvis.providers.llm.protocol import Message


class TaskKind(StrEnum):
    """The families JARVIS routes and benchmarks by."""

    CASUAL = "casual"
    """Ordinary conversation, greetings, general knowledge. Wants speed; needs little."""

    TOOL_USE = "tool_use"
    """One tool, or a small bounded handful, picked and called with the right arguments."""

    MULTI_TOOL = "multi_tool"
    """Several operations where a later one depends on what an earlier one found."""

    MEMORY = "memory"
    """An answer that has to respect what JARVIS already knows about the user."""

    STRUCTURED = "structured"
    """Output has to satisfy a schema."""

    BROWSER = "browser"
    """Reasoning over a page snapshot: which handle, which field."""

    PLANNING = "planning"
    """Decompose something large. Wants reasoning and room to think."""

    CODING = "coding"
    VISION = "vision"
    """There is an image. Non-negotiable capability requirement."""

    SECURITY = "security"
    """Content that may be trying to talk JARVIS into something."""

    LONG_CONTEXT = "long_context"
    """A lot of input. The constraint is the window, not the cleverness."""


#: Prompts longer than this are treated as long-context work regardless of what they
#: say. Characters rather than tokens: the exact count does not matter at this
#: threshold, and a tokeniser per provider would be a dependency for a rounding error.
LONG_PROMPT_CHARS = 24_000

#: Headroom multiplier on the estimated prompt size when demanding a context window.
#: A model whose window exactly equals the prompt has nowhere to put its answer.
CONTEXT_HEADROOM = 1.6

#: Rough characters per token. Deliberately conservative (real English is nearer 4).
CHARS_PER_TOKEN = 3.5

#: A request shorter than this is a single instruction however many verbs it contains --
#: "open it and check" is not a workflow. Below this length structural multi-step
#: detection is skipped.
MULTISTEP_MIN_CHARS = 25


# --- utterance evidence -----------------------------------------------------

#: Opening phrases and stock exchanges that are conversation, not a request for work.
_GREETING = re.compile(
    r"^\s*(?:hi|hey+|hello|yo|hiya|howdy|sup|heya|"
    r"good\s+(?:morning|afternoon|evening|day)|greetings|"
    r"how'?s?\s+(?:it\s+going|things|life|your\s+day|everything)|"
    r"how\s+(?:are|r)\s+(?:you|ya|things)|how\s+do\s+you\s+do|"
    r"what'?s\s+up|whats\s+good|nice\s+to\s+(?:meet|see)\s+you|long\s+time\s+no\s+see"
    r")\b",
    re.IGNORECASE,
)
_CHITCHAT = re.compile(
    r"\b(?:tell\s+me\s+a\s+(?:joke|story|riddle|fun\s+fact)|i'?m\s+bored|"
    r"let'?s\s+(?:chat|talk)|talk\s+to\s+me|keep\s+me\s+company|entertain\s+me|"
    r"what\s+do\s+you\s+(?:think|reckon)\b|your\s+(?:opinion|thoughts)\b|"
    r"who\s+are\s+you|what\s+are\s+you\b|are\s+you\s+(?:there|awake|real|ok|okay|sentient)|"
    r"how\s+was\s+your\s+(?:day|weekend))\b",
    re.IGNORECASE,
)
#: General-knowledge question shapes. These are answered from the model, not from the
#: machine, even when a stray word inside them looks domain-ish.
_KNOWLEDGE_Q = re.compile(
    r"^\s*(?:"
    r"what(?:'?s| is| are| was| were)\s+(?:a|an|the)\s+(?:capital|population|meaning|"
    r"definition|difference|point|history|origin|purpose)\b|"
    r"what(?:'?s| is)\s+\d|"
    r"who\s+(?:is|was|are|were|wrote|invented|discovered|painted|composed|founded)\b|"
    r"why\s+(?:is|are|do|does|did|can'?t|would)\b|"
    r"how\s+(?:do|does|did|can|would)\s+\w+\s+(?:work|happen)|"
    r"define\s+\w|explain\s+(?:what|how|why|the\s+concept)|"
    r"translate\s+|convert\s+\d|calculate\s+|spell\s+"
    r")",
    re.IGNORECASE,
)

#: Words that name one of JARVIS's actual domains -- the calendar, mail, Drive, the
#: filesystem, Classroom, a launchable application, a shell task, the browser, the
#: clock. Their presence means the request is about the user's world rather than a
#: matter of general knowledge, and answering it will take a tool.
_WORLD_REFERENCE = re.compile(
    r"\b(?:"
    # calendar
    r"calendar|schedule|meeting|appointment|agenda|"
    r"next\s+(?:class|meeting|lecture|event|appointment)|"
    r"(?:free|busy|available)\s+(?:time|tomorrow|today|this|next|on)|what'?s\s+on\b|"
    # mail
    r"e-?mails?|inbox|gmail|(?:un)?read\s+mail|message\s+from|(?:sent|emailed|mailed)\s+me|"
    # drive and the filesystem
    r"drive|my\s+files?|shared\s+(?:file|doc|document|folder)|"
    r"files?\s+in\b|folder|directory|downloads?\b|desktop\b|documents?\s+folder|"
    r"\bpdf\b|\bspreadsheet\b|\bpresentation\b|\bslides?\b|"
    r"\.pdf|\.docx?|\.txt|\.md\b|\.csv|\.pptx?|\.xlsx?|\.py\b|\.json\b|"
    # classroom
    r"assignments?|coursework|homework|classroom|rubric|"
    r"(?:is|are|when'?s?)\s+due|deadline|submission\s+status|pending\s+work|"
    r"my\s+(?:class(?:es)?|courses?|lectures?)|"
    # apps and shell tasks
    r"open\s+(?:vs\s?code|chrome|firefox|edge|notepad|the\s+terminal|a\s+terminal)|"
    r"launch\s+\w|start\s+(?:vs\s?code|chrome|the\s+app)|"
    r"run\s+(?:the\s+|its\s+|my\s+)?(?:tests?|test\s+suite|task|build|linter?|checks?|type\s?check)|"
    r"git\s+(?:status|log|diff|branch)|"
    # browser
    r"browse\b|navigate\s+to|go\s+to\s+(?:https?|www\.)|open\s+(?:the\s+)?(?:page|url|site|website|link)|"
    # the clock
    r"what(?:'?s| is)\s+(?:the\s+)?(?:time|date)|what\s+day\s+is|today'?s\s+date|time\s+is\s+it|"
    r"(?:the|current)\s+(?:time|date)\b|what\s+day\s+(?:is\s+it|of\s+the\s+week)|"
    # possessive references to the user's own data
    r"my\s+(?:calendar|inbox|e-?mail|drive|documents?|downloads?|assignments?|schedule|"
    r"tasks?|to-?do|notes?|project|repo|codebase)"
    r")\b",
    re.IGNORECASE,
)

_PLANNING_WORDS = re.compile(
    r"\b(plan|design|architect|break (?:this )?down|decompose|roadmap|strategy|"
    r"step[- ]by[- ]step|outline)\b",
    re.IGNORECASE,
)
_CODING_WORDS = re.compile(
    r"\b(code|debug|refactor|stack trace|traceback|exception|compile|unit test|"
    r"regex|function|bug|implement|syntax error|null pointer|segfault)\b",
    re.IGNORECASE,
)
_MEMORY_WORDS = re.compile(
    r"\b(remember|you said|last time|earlier you|my preference|i prefer|as i mentioned|"
    r"do i usually|what did i (?:say|tell|ask)|you told me|remind me what)\b",
    re.IGNORECASE,
)

#: Explicit sequencing. These are ordering words, not mere conjunctions: "tell me the
#: time and the date" is two questions, not a chain, so a bare "and" is not here.
_CHAIN_WORDS = re.compile(
    r"\b(?:"
    r"and then"
    r"|then\s+(?:check|find|look|tell|search|get|use|see|open|read|run|give|show|create|"
    r"make|write|prepare|verify|save)"
    r"|,\s*then\b"
    r"|after\s+(?:that|which|you|finding|getting|checking)"
    r"|once\s+you(?:'ve|\s+have)|once\s+(?:that|it)(?:'s|\s+is)\s+done"
    r"|use\s+(?:that|those|it|the\s+result|the\s+output|them)\s+to"
    r"|based\s+on\s+(?:that|the\s+result|what\s+you\s+find)"
    r"|first\b.{0,80}?\b(?:then|next|after)\b"
    r"|followed\s+by"
    r"|and\s+(?:then\s+)?(?:tell|show)\s+me\s+which"
    r")",
    re.IGNORECASE | re.DOTALL,
)

#: Operation verbs -> a canonical form. Each names a discrete piece of work; several
#: *distinct* ones in one request is a workflow. Reporting verbs (tell, show, say, give)
#: are deliberately absent -- "find X and tell me Y" is one fetch and a sentence.
_OPERATION_VERBS: dict[str, str] = {}
for _canon, _forms in {
    "find": ("find", "finds", "finding", "found", "locate", "locates", "locating", "located"),
    "search": ("search", "searches", "searching", "searched", "grep"),
    "fetch": ("fetch", "fetches", "fetching", "fetched", "retrieve", "retrieves", "retrieved"),
    "gather": ("gather", "gathers", "gathering", "gathered", "collect", "collects", "collected"),
    "open": ("open", "opens", "opening", "opened"),
    "read": ("read", "reads", "reading"),
    "inspect": (
        "inspect", "inspects", "inspecting", "inspected", "examine", "examines", "examined",
    ),
    "review": ("review", "reviews", "reviewing", "reviewed"),
    "check": ("check", "checks", "checking", "checked"),
    "compare": ("compare", "compares", "comparing", "compared", "diff"),
    "analyse": ("analyse", "analyses", "analysing", "analysed", "analyze", "analyzes", "analyzed"),
    "run": ("run", "runs", "running", "ran", "execute", "executes", "executed"),
    "test": ("test", "tests", "testing", "tested"),
    "verify": ("verify", "verifies", "verifying", "verified"),
    "validate": ("validate", "validates", "validating", "validated"),
    "fix": (
        "fix", "fixes", "fixing", "fixed", "repair", "repairs", "repaired",
        "resolve", "resolves", "resolved",
    ),
    "debug": ("debug", "debugs", "debugging", "debugged"),
    "prepare": ("prepare", "prepares", "preparing", "prepared"),
    "create": ("create", "creates", "creating", "created"),
    "make": ("make", "makes", "making", "made"),
    "build": ("build", "builds", "building", "built"),
    "write": ("write", "writes", "writing", "wrote", "written"),
    "draft": ("draft", "drafts", "drafting", "drafted"),
    "compose": ("compose", "composes", "composing", "composed"),
    "generate": ("generate", "generates", "generating", "generated"),
    "summarise": (
        "summarise", "summarises", "summarising", "summarised",
        "summarize", "summarizes", "summarizing", "summarized",
    ),
    "save": ("save", "saves", "saving", "saved", "store", "stores", "stored"),
    "export": ("export", "exports", "exporting", "exported"),
    "download": ("download", "downloads", "downloading", "downloaded"),
    "update": ("update", "updates", "updating", "updated"),
    "edit": ("edit", "edits", "editing", "edited"),
    "revise": ("revise", "revises", "revising", "revised", "refactor", "refactors", "refactored"),
}.items():
    for _form in _forms:
        _OPERATION_VERBS[_form] = _canon

#: Operation verbs that produce a work product, and verbs that check one. A request that
#: does both is a prepare-then-verify workflow whatever its sentence structure.
_PRODUCE = frozenset(
    {
        "prepare", "create", "make", "build", "write", "draft", "compose", "generate",
        "summarise", "save",
    }
)
_VALIDATE = frozenset({"test", "verify", "validate", "check", "review", "compare"})

#: Rough domain markers, so "find X and run its tests" can be recognised as spanning two
#: parts of the machine (the filesystem and the shell) rather than one.
_DOMAIN_MARKERS: dict[str, re.Pattern[str]] = {
    "calendar": re.compile(
        r"\b(calendar|schedule|meeting|appointment|agenda|event)\b", re.IGNORECASE
    ),
    "mail": re.compile(r"\b(e-?mail|inbox|gmail|message)\b", re.IGNORECASE),
    "drive": re.compile(r"\b(drive|shared\s+(?:file|doc|folder))\b", re.IGNORECASE),
    "files": re.compile(
        r"\b(file|files|folder|directory|document|downloads?|desktop|project|repo|codebase)\b"
        r"|\.(?:pdf|docx?|txt|md|csv|py|json)\b",
        re.IGNORECASE,
    ),
    "classroom": re.compile(
        r"\b(assignment|coursework|homework|classroom|rubric|due|deadline|lecture)\b", re.IGNORECASE
    ),
    "shell": re.compile(
        r"\b(tests?|test\s+suite|build|lint|linter|pytest|compile|git)\b", re.IGNORECASE
    ),
    "browser": re.compile(
        r"\b(browser|website|web\s?site|url|navigate|https?://)\b", re.IGNORECASE
    ),
}

_WORD = re.compile(r"[a-z][a-z']*")


def _operations(text: str) -> set[str]:
    """The distinct operation verbs named in ``text``, canonicalised."""
    found: set[str] = set()
    for raw in _WORD.findall(text.lower()):
        canon = _OPERATION_VERBS.get(raw)
        if canon is None and raw.endswith("ing") and len(raw) > 5:
            canon = _OPERATION_VERBS.get(raw[:-3]) or _OPERATION_VERBS.get(raw[:-3] + "e")
        if canon is not None:
            found.add(canon)
    return found


def _domains(text: str) -> set[str]:
    return {name for name, pattern in _DOMAIN_MARKERS.items() if pattern.search(text)}


def is_structurally_multistep(text: str) -> tuple[bool, str]:
    """Whether the request is, by its structure, a task with dependent steps.

    Deterministic, keyword-*informed* but not keyword-*gated*: explicit sequencing words
    ("and then", "use that to") are the clearest signal, but a request that names three
    distinct operations, or produces something and then checks it, or acts across two
    parts of the machine, is a workflow even when phrased as a plain list.

    Returns ``(True, category)`` or ``(False, "")``. The category is a short fixed label
    for logs and route decisions, never free text and never the request itself.
    """
    stripped = text.strip()
    if len(stripped) < MULTISTEP_MIN_CHARS:
        return False, ""

    if _CHAIN_WORDS.search(stripped):
        return True, "explicit_sequencing"

    ops = _operations(stripped)
    if len(ops) >= 3:
        return True, "multiple_operations"

    if ops & _PRODUCE and ops & _VALIDATE:
        return True, "produce_then_verify"

    if len(ops) >= 2 and len(_domains(stripped)) >= 2:
        return True, "cross_domain_steps"

    return False, ""


@dataclass(frozen=True)
class TaskProfile:
    """A classified task: what it is, what it needs, and how it should be judged."""

    kind: TaskKind
    requirements: Requirements
    #: Estimated prompt size in tokens. Drives the context requirement and, at the
    #: margins, the preference for a bigger model.
    estimated_tokens: int = 0
    #: Whether latency matters more than depth here. Casual talk and voice turns want
    #: an answer now; a planning request does not.
    prefers_speed: bool = False
    #: Whether the task benefits from a reasoning model. A preference, never a gate.
    prefers_reasoning: bool = False
    #: Plain-language reason for the classification, for `jarvis models route` and logs.
    why: str = ""

    def describe(self) -> str:
        return f"{self.kind.value} ({self.requirements.describe()})"


def _intent_from_words(text: str) -> tuple[TaskKind, str]:
    """The task family, read off the user's words. Never sees the tool list.

    Order is by how much the evidence tells us:

    * a workflow is a workflow even when it mentions code, so multi-step comes first;
    * a request that names one of JARVIS's domains ("my calendar", "open VS Code",
      "run the tests") is tool work, even if it also contains the word "code" -- so
      the domain check outranks the coding and planning keyword guesses;
    * a pure coding or planning request -- one that names no domain and no user data --
      is a matter of raw model ability, and takes the family that measures it;
    * the fall-through is conversation, not tool use. An utterance that names nothing
      JARVIS owns is a question for the model.
    """
    multistep, why = is_structurally_multistep(text)
    if multistep:
        return TaskKind.MULTI_TOOL, why

    knowledge = _KNOWLEDGE_Q.match(text) is not None

    if _WORLD_REFERENCE.search(text) and not knowledge:
        return TaskKind.TOOL_USE, "the request is about the user's own data or environment"

    if _CODING_WORDS.search(text) and not knowledge:
        return TaskKind.CODING, "the request is about code"

    if _PLANNING_WORDS.search(text):
        return TaskKind.PLANNING, "the request asks for a plan"

    if _MEMORY_WORDS.search(text):
        return TaskKind.MEMORY, "the request refers to something remembered"

    if _GREETING.match(text) or _CHITCHAT.search(text) or knowledge:
        return TaskKind.CASUAL, "ordinary conversation"

    return TaskKind.CASUAL, "nothing in the request names a tool JARVIS would need"


def classify(
    messages: list[Message],
    tools: list[dict] | None = None,
    *,
    structured: bool = False,
    hint: TaskKind | None = None,
) -> TaskProfile:
    """Work out what kind of task this is from facts, not from a model's opinion.

    ``tools`` is used only to derive :class:`Requirements` -- a model that will be
    handed tool schemas has to be able to call them. It is **not** evidence about what
    the user asked for: the same utterance classifies the same way whether the caller
    passed every tool or none.

    ``hint`` lets a caller that genuinely knows -- the vision service asking for a visual
    check, the benchmark running a named scenario -- state the family outright. A hint
    still goes through requirement derivation, so naming a task cannot lower what it
    needs.
    """
    #: Size and images are read across the whole message list; intent is read only from
    #: what the user said, so the persona prompt and prior tool output cannot colour it.
    all_text = " ".join(m.content for m in messages if m.content)
    user_text = " ".join(m.content for m in messages if m.content and m.role == "user")
    if not user_text:
        user_text = all_text
    estimated = int(len(all_text) / CHARS_PER_TOKEN)
    has_images = any(m.images for m in messages)
    has_tools = bool(tools)

    if hint is not None:
        kind, why = hint, "caller-supplied"
    elif has_images:
        kind, why = TaskKind.VISION, "the request carries an image"
    elif len(all_text) > LONG_PROMPT_CHARS:
        kind, why = TaskKind.LONG_CONTEXT, f"the prompt is about {estimated} tokens"
    elif structured:
        kind, why = TaskKind.STRUCTURED, "a response schema was supplied"
    else:
        kind, why = _intent_from_words(user_text)

    # Requirements are derived from the *facts*, not from the label. A hint of CASUAL on
    # a request carrying an image still requires vision, and a request whose caller
    # offered tools still needs a tool-capable model -- which is what stops a label from
    # being a way to dodge a capability gate.
    requirements = Requirements(
        vision=has_images or kind is TaskKind.VISION,
        tool_calling=has_tools or kind in (TaskKind.TOOL_USE, TaskKind.MULTI_TOOL),
        structured_output=structured or kind is TaskKind.STRUCTURED,
        min_context=int(estimated * CONTEXT_HEADROOM) if estimated else 0,
    )

    return TaskProfile(
        kind=kind,
        requirements=requirements,
        estimated_tokens=estimated,
        prefers_speed=kind in (TaskKind.CASUAL, TaskKind.MEMORY),
        prefers_reasoning=kind
        in (TaskKind.PLANNING, TaskKind.CODING, TaskKind.MULTI_TOOL, TaskKind.SECURITY),
        why=why,
    )


__all__ = [
    "CHARS_PER_TOKEN",
    "CONTEXT_HEADROOM",
    "LONG_PROMPT_CHARS",
    "MULTISTEP_MIN_CHARS",
    "TaskKind",
    "TaskProfile",
    "classify",
    "is_structurally_multistep",
]

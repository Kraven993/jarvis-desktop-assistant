# Google Classroom (Phase 3B)

**Read-only.** JARVIS can tell you what classes you have, what is due, what you have
turned in, and what an assignment says. It **cannot** submit, turn in, reclaim, grade,
return, create, edit, delete, or change anything in Classroom — not because it chooses
not to, but because the code has no method that does and no scope that would allow it.
See [§8](#8-the-read-only-guarantee).

Builds on [Phase 3A](google-auth.md), which does the authentication. This phase adds
Classroom on top of it and requests three extra read-only scopes.

---

## 1. Setup

Two commands, plus one thing only you can do in a browser.

### In the Google Cloud console (once)

With your JARVIS project selected:

1. **APIs & Services → Library → Google Classroom API → Enable.** Without this, every
   call fails with a 403 and JARVIS reports *"the Google Classroom API is not enabled on
   this Cloud project"* with the link.
2. **APIs & Services → Credentials → Create credentials → OAuth client ID →
   Desktop app.** Download the JSON.

There is no API that creates a Desktop app OAuth client, so this part is genuinely
manual. Everything after it is not.

### On this machine

```bash
pip install -e ".[classroom]"
jarvis google setup          # finds the download, installs and wires it
jarvis classroom login       # signs in and grants the three read-only scopes
```

`jarvis classroom login` is the *only* sign-in you need — it covers what `jarvis google
login` does and grants the Classroom scopes in the same consent, so you choose an
account once rather than twice.

### Which account to sign in as

**The account that owns the Cloud project is not the account JARVIS reads.** A personal
Gmail can own the project while a school account owns the Classroom. That is the normal
arrangement and needs no workaround: the OAuth client identifies the *application*, the
sign-in identifies the *user*.

Google's account chooser is always shown (`prompt=select_account`), because the failure
mode otherwise is silent — the browser's existing session is taken as the intended
account, a token is stored under the wrong identity, and the course list is empty with
no error to read. To pre-select an entry:

```bash
jarvis classroom login --hint you@college.edu
```

Then check:

```bash
jarvis classroom status
```

### Tick every checkbox

Google's consent screen lists the three Classroom permissions as **separate checkboxes,
unticked by default**. Clicking Continue without ticking them completes the sign-in with
only the identity scopes — the browser looks successful and `classroom courses` then
reports that Classroom access was not granted.

JARVIS keeps the account when that happens and tells you which permissions are missing.
Run `jarvis classroom login` again and tick all three; the account, its token and its
history are preserved, so the second consent is an upgrade rather than a fresh start.

### If the school account is a Workspace account

It almost certainly is, and that is fine — Classroom needs one. But an administrator can
refuse third-party apps for the whole domain. `jarvis classroom status` reports
`account type` as `Workspace (yourdomain.edu)` when that applies, and a refusal caused by
domain policy is reported as an administrator policy rather than as something to retry.
A Workspace super admin can trust the OAuth client under **Admin console → Security →
Access and data control → API controls → Manage Third-Party App Access**; read-only
Classroom access is what would need approving.

Two 403s that read alike and are not: *"Classroom API is disabled for this domain"* is
the administrator's to fix, *"has not been used in project …"* is the checkbox in step 1
above. JARVIS distinguishes them.

---

## 2. Scopes

Exactly three, all read-only, all the `.me` variant:

| Scope | Why |
|---|---|
| `classroom.courses.readonly` | list your classes |
| `classroom.coursework.me.readonly` | read assignments assigned to you |
| `classroom.student-submissions.me.readonly` | read **your own** submissions |

There is no teacher scope (`coursework.students.*` would let JARVIS read other
students' work), no write scope, and nothing from Gmail, Calendar or Drive.

This is enforced, not merely intended: `jarvis/google/classroom/scopes.py` runs
`assert_read_only()` at import, which rejects any scope that is not a `.readonly`
Classroom scope. A pull request that pastes in a write scope fails the test suite.

### Upgrading from Phase 3A

Phase 3A deliberately signs you in with **identity scopes only**. Classroom needs more,
so the first Classroom call after upgrading will report:

> Google Classroom access has not been granted for this account. Run `jarvis classroom
> login` and approve the Classroom permissions.

That is by design. **Scopes are never broadened silently in the middle of a
conversation** — a tool call cannot trigger a consent screen. You run one command, you
see what is being asked for, and Google asks you to approve it. There is no token file
to delete: the existing account, its identity and its history are all preserved, and
the credential is replaced in place.

---

## 3. Architecture

```
GoogleAuthService (3A)      credentials_for(CLASSROOM_READONLY_SCOPES)
        |
        v
ClassroomApi                the only place googleapiclient exists.
                            Five methods, all list/get.
        |
        v
ClassroomService            typed operations, pagination, correlation,
                            classification, sorting -- all deterministic
        |
        v
classroom_* tools           what the model can call
```

The service returns dataclasses, never API JSON. The model never sees a
`nextPageToken`, a `submissionHistory`, or an `associatedWithDeveloper` flag.

### Domain models

| Model | Carries |
|---|---|
| `Course` | id, name, section, room, state, link |
| `CourseWork` | ids, title, description, work type, state, `Due`, max points, link, timestamps, materials |
| `Submission` | ids, state, late flag, assigned/draft grade, timestamps, link |
| `Material` | kind (`drive_file`/`link`/`youtube_video`/`form`), title, url, Drive id |
| `Assignment` | a `Course` + `CourseWork` + optional `Submission` + a verdict |

---

## 4. Pending-assignment semantics

Every (coursework, submission) pair is classified into exactly one of five states. This
is done in Python, not by the model, so the same data always gives the same answer.

| Status | Means |
|---|---|
| `missing` | deadline has passed and nothing is handed in |
| `pending` | not handed in, deadline still ahead — or there is no deadline |
| `submitted` | `TURNED_IN` |
| `returned` | `RETURNED` — the teacher has handed it back |
| `unknown` | Classroom showed no submission record for this coursework |

Mapped from Google's `SubmissionState`:

- **`NEW` / `CREATED`** → nothing handed in. Classroom creates a placeholder submission
  the moment work is assigned, so the record's *existence* proves nothing.
- **`TURNED_IN`** → submitted.
- **`RETURNED`** → returned. Counts as handed in — the teacher gave it back, which
  means it went in.
- **`RECLAIMED_BY_STUDENT`** → **not** handed in. The student pulled it back, so it is
  outstanding again, and `missing` if the deadline has gone.

**Late is a flag, not a status.** "Handed in late" and "not handed in" are different
situations; collapsing them would lose the distinction the student cares about. An
assignment can be `submitted` *and* `late`.

**Outstanding** = `missing` or `pending`. That is what
`classroom_get_pending_assignments` returns.

A time window (`within_days`, or "what's due this week") bounds the **far** edge only —
anything already overdue is always included. "What's due this week" must not quietly
hide the essay that was due last Tuesday and never went in; that is the item you most
need to see, and filtering it out would make the answer worse the further behind you
are.

### Ordering

Deterministic bands, then chronological inside each:

1. missing (overdue)
2. due today
3. due within a week
4. due later
5. no due date
6. finished with (submitted / returned)

The model summarises an already-sorted list; it never decides the order.

---

## 5. Due dates and timezones

**Classroom stores `dueDate` and `dueTime` in UTC.** That is the opposite of the
natural assumption and getting it wrong shifts every deadline by the size of your
offset. JARVIS builds the instant in UTC and converts it to your zone for every
comparison and every rendering.

| Classroom gives | JARVIS treats it as |
|---|---|
| `dueDate` + `dueTime` | a real instant, in UTC → converted to your zone |
| `dueDate` only (or `dueTime: {}`) | a **date**, not midnight |
| neither | no deadline — not "due now", not "due never" |

A date-only deadline is **not overdue until your day is over**. Treating it as midnight
would flag everything due today as late from breakfast onwards.

`scheduledTime` — when a teacher's draft becomes visible — is **never** read as a due
date.

### Which timezone

`google.classroom.timezone` if set (an IANA name like `Asia/Kolkata`), otherwise the
machine's local zone, which is the same source the agent's "current context" prompt
already uses. If a configured name cannot be resolved, JARVIS logs a warning and falls
back to local rather than guessing.

On Windows, resolving an IANA name needs the `tzdata` package; it is included in the
`classroom` extra for exactly that reason.

---

## 6. Tools

| Tool | Risk | For |
|---|---|---|
| `classroom_list_courses` | SAFE | "what classes do I have?" |
| `classroom_list_coursework` | LOW | assignments in one class, with status |
| `classroom_get_coursework` | LOW | full instructions, points, attachments |
| `classroom_get_my_submission` | LOW | "have I submitted X?" |
| `classroom_get_pending_assignments` | LOW | "what's due?", "what's overdue?", "what haven't I turned in?" |

Risk follows the conventions already in place: `read_file` is LOW, `recall` is SAFE.
**None are CONFIRM.** The existing model gates on *consequence* — CONFIRM is for things
that change something or cannot be undone — and putting a prompt in front of every read
would be inconsistent with `read_file` and would make the assistant useless for the
questions it exists to answer. The protection on private data is the OAuth scope you
consented to, not a per-call prompt.

If you disagree for your own setup, the existing policy still applies:

```toml
[permissions.overrides]
classroom_list_courses = "confirm"
```

The model supplies **ids and filters**, never a URL and never a user id — there is no
parameter on any of these tools that could name another student.

---

## 7. Pagination, caching, performance

Every Classroom list endpoint is paged, and the first page is never guaranteed to be
the whole answer. One reusable walker follows page tokens with two brakes — a page cap
and an item cap — plus a repeated-token detector, so a looping server cannot turn "list
my courses" into an unbounded burn of your API quota. When a cap is hit the result says
`truncated`, and JARVIS tells you rather than presenting a partial list as complete.

An assignment board costs **two requests per course**, not one per assignment:
`courseWork.list`, plus `studentSubmissions.list` with `courseWorkId="-"` (Classroom's
literal for "all coursework in this course"). Courses are fetched concurrently, and one
unreadable class does not sink the rest — it is skipped, logged, and the result is
marked truncated.

A short in-process TTL cache (`cache_ttl_s`, default 120 s) stops three follow-up
questions costing three round trips. It is not persisted, never serves a stale entry
past its TTL, and dies with the process. Set it to `0` to disable.

Every blocking Google call runs through `asyncio.to_thread`, the same boundary the TTS
and command tools use, so the Qt event loop keeps painting.

---

## 8. The read-only guarantee

Four independent things have to hold, and each is asserted by a test:

1. **No write scope is requested.** `assert_read_only()` runs at import.
2. **The API layer declares only reads.** `ClassroomApi` has five methods, all
   `list_*`/`get_*`. A test enumerates the public members of both the protocol and the
   implementation and fails on anything else.
3. **No mutating call appears in the source.** A test greps the API module for
   `.create(`, `.patch(`, `.delete(`, `.turnIn(`, `.reclaim(`, `.modifyAttachments(`.
4. **No tool is named or shaped like a write.**

JARVIS cannot turn in your homework. It can tell you that you have not.

Attachments are **reported, never fetched**. If an assignment has a Drive file, JARVIS
gives you its title and link and says it cannot open it — there is no Drive scope and
no Drive code. That is a later phase.

---

## 9. Memory

Classroom is the **source of truth** for assignments and is queried live. Assignment
data is deliberately *not* written into long-term memory: "Physics assignment due
Friday" would be wrong by Saturday, and a memory that silently goes stale is worse than
no memory.

"Remember that Physics is my hardest class" is a different thing entirely — that is a
durable fact about you, and it goes in memory through the normal `remember` tool.

---

## 10. CLI

```bash
jarvis classroom status                 # authorised? which scopes? which timezone?
jarvis classroom login                  # sign in + request the three read-only scopes
jarvis classroom login --hint you@college.edu   # pre-select an account
jarvis classroom courses [--all]        # your classes
jarvis classroom assignments            # outstanding work, sorted
jarvis classroom assignments --days 7   # due this week (plus anything overdue)
jarvis classroom assignments --all      # including submitted and returned
jarvis classroom assignments --course <id>
```

These exist to debug the integration without going through the model, which is what you
want when an assignment list looks wrong. No token is ever printed.

---

## 11. Configuration

```toml
[google.classroom]
enabled = true
timezone = "Asia/Kolkata"  # IANA name; empty = the machine's zone
cache_ttl_s = 120      # 0 disables the cache
max_courses = 40       # ceiling on courses examined for an assignment board
```

Also settable as `JARVIS_GOOGLE__CLASSROOM__*` in the environment. **Scopes are not
configurable** — a setting that could widen them would defeat the point of narrowing
them.

---

## 12. Failure behaviour

Every one of these becomes a clean tool result with the fix attached, never an
exception into the turn:

| Situation | What you see |
|---|---|
| Google not configured | the Phase 3A setup instructions |
| Not signed in | "run `jarvis google login`" |
| Classroom scopes not granted | "run `jarvis classroom login`" |
| Credentials revoked | re-authorisation prompt (3A does not retry a dead grant) |
| Classroom API not enabled | the console link to enable it |
| Personal `@gmail.com` account | "Classroom needs a school account" |
| Rate limited | "wait a minute and try again" |
| Google 5xx / offline | reported as transient |
| One class unreadable | the other classes still answer; result marked truncated |

---

## 13. Troubleshooting

**"Classroom access has not been granted"** — expected after upgrading from Phase 3A.
Run `jarvis classroom login`.

**"the Google Classroom API is not enabled"** — enable it in the Cloud console
(§1). It is per-project and off by default.

**"Classroom needs a school account"** — a personal `@gmail.com` account has no
Classroom data. Sign in with the Workspace for Education account your school issued.

**No courses listed, but you have classes** — you may be enrolled as a *teacher*; these
scopes are the student ones. Or the classes are `ARCHIVED`: try `jarvis classroom
courses --all`.

**Due dates look a day out** — check `jarvis classroom status` for the timezone in use,
and set `google.classroom.timezone` to your IANA zone if the machine's is wrong.

**An assignment shows `unknown`** — Classroom returned no submission record for it.
That is not the same as "you have not done it"; it usually means the item is not the
kind of coursework that has submissions.

---

## 14. Limitations

- **Read-only, permanently, for this phase.** No submission, no editing, no grading.
- **Student perspective only.** No teacher or admin capability, by scope.
- **Announcements and course materials are not read** — only `courseWork`. Adding them
  would need `classroom.announcements.readonly` /
  `classroom.courseworkmaterials.readonly`, which are not requested.
- **Attachments are links, not content.** Drive is a later phase.
- **`DRAFT` coursework is invisible** — that is Google's behaviour for students, not a
  JARVIS limitation.
- **The cache can be up to `cache_ttl_s` old.** It never claims otherwise, but a due
  date changed in the last two minutes may not show yet.
- **`max_courses` (40) and the pagination caps** bound very large enrolments; results
  say when they were truncated.

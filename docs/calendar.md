# Google Calendar (Phase 3C)

**Read-only.** JARVIS can answer "what do I have tomorrow?", "anything at 3pm?" and
"when's my next class?" — and can do nothing else. No write scope is requested, the API
layer declares four methods and all four are reads, and there is no tool that creates,
moves, deletes or responds to anything.

The whole integration is optional. `jarvis doctor` reports an unauthorised Calendar as
something you *may* want to set up, never as a failure.

---

## 1. Setup

Calendar reuses the Google account you already connected — there is no second sign-in
system and no second account.

### In the Google Cloud console (once)

**APIs & Services → Library → Google Calendar API → Enable.** Without this, every call
fails with a 403 and JARVIS reports *"the Google Calendar API is not enabled on this
Cloud project"* with the link.

You do **not** need a new OAuth client. The one `jarvis google setup` installed already
covers this.

### On this machine

```bash
pip install -e ".[calendar]"
```

```bash
jarvis calendar login
```

Sign in **as the same account** — the one already connected. The account chooser always
appears, and picking a different one would connect a different calendar. Then:

```bash
jarvis calendar status
```

### Authorising Calendar cannot cost you Classroom

A Google token holds **one** scope set. Consenting to Calendar alone would hand back a
credential *without* the Classroom scopes — you would authorise something new and lose
something old, with no error at any point.

So the request is **additive**: `GoogleAuthService.authenticate` unions the Calendar
scopes with everything the account already holds, and the consent screen shows you the
full set you will be holding afterwards. Google's own state is replaced by that union,
so nothing is lost.

**Tick every checkbox.** Google lists each non-identity permission separately and leaves
them unticked. Miss one and JARVIS keeps the account, names the scope you skipped, and
tells you to run the command again — see [google-auth.md](google-auth.md) for why that
recovery exists.

---

## 2. Scopes

Two, both read-only, both verified against Google's current Calendar authorization
guide:

| Scope | What it is for |
|---|---|
| `calendar.events.readonly` | `events.list`, `events.get` |
| `calendar.calendarlist.readonly` | `calendarList.list`, `calendarList.get` |

**Not `calendar.readonly`.** It would cover both in one line, but Google describes it as
"see and download *any* calendar you can access" — the whole product, settings and ACLs
included. The two above are strictly narrower and are exactly what the four API methods
need. Google's own guidance is to use `calendar.events.readonly` when an app only
displays events.

**Not `calendar.calendars.readonly` either.** A `CalendarList` entry already carries the
id, name, description, timezone, primary flag and access role — the whole of the
`Calendar` model — so "get a calendar" is served from the user's own subscription list
and a third scope is never requested.

Both are **sensitive** scopes in Google's classification, not restricted (the tier Gmail
and broad Drive sit in). Sensitive means a *published* app needs OAuth verification; an
app in Testing works for accounts listed as test users, which is how this one runs.

`assert_read_only()` runs at import and refuses anything else — including
`calendar.events` (Google names the mutating variant by dropping the suffix) and
`calendar.acls.readonly`. It is an allow-list, not a pattern match, so the set is closed.

---

## 3. Architecture

```
GoogleAuthService (3A)  →  CalendarApi  →  CalendarService  →  calendar_* tools  →  LLM
   credentials, scopes     googleapiclient   windows, filtering,   what the model
   refresh, identity       lives only here   ordering, bounds       can call
```

`jarvis/google/calendar/api.py` is the only module that imports `googleapiclient`.
Everything above it works in dataclasses; no dict from Google reaches the service, the
tools, or the model.

---

## 4. Time, which is where the sharp edges are

Three of Google's conventions produce a *wrong answer* rather than an error if you get
them wrong. Each is handled once, at the boundary.

**`end.date` on an all-day event is exclusive.** A one-day event on 8 September has
`start.date = 2026-09-08` and `end.date = 2026-09-09`. Stored verbatim, every all-day
event looks a day longer than it is. `EventTime.from_api(..., is_end=True)` converts it
to an inclusive last day, and nothing above that has to remember.

**An all-day event has no time.** It is never turned into midnight. Inventing one would
make "do I have anything at 3pm?" answer no for a day-long conference, and would sort a
holiday as though it happened before the 08:00 lecture. All-day events are a separate
representation and sort *before* timed ones on the same day, which is how a calendar UI
shows them.

**`dateTime` carries its own offset.** Which *local day* an instant lands on is the
reader's question, not the event's. `18:30 UTC` is `00:00` the next day in Kolkata.

The zone comes from `google.calendar.timezone`, then `google.timezone`, then the
machine, then UTC with a warning — see `jarvis/google/timezones.py`. DST is respected
because ranges are built with `datetime.combine(day, midnight, tzinfo=zone)` rather than
by adding 24 hours, so a spring-forward day is one calendar day of 23 real hours.

> A Python trap worth knowing: subtracting two aware datetimes that share the same
> `tzinfo` object is *wall-clock* arithmetic, so a DST day still measures 24 hours
> unless both sides are converted to UTC first. `TimeRange.days` converts.

---

## 5. What is filtered out, and why

| Dropped | Reason |
|---|---|
| Cancelled events | Google's guidance: a cancelled instance "should no longer be presented to the user". Reading out a meeting that was called off is worse than silence. |
| `workingLocation` entries | Google writes these to record where you are working. They are metadata, not appointments — "you have 3 things tomorrow" should not be counting two of them. |
| Unparseable events | One malformed row costs that row, not the answer. |

Nothing is dropped silently: every listing reports how many entries it left out, so
"nothing tomorrow" is distinguishable from "nothing I showed you". Cancelled events can
be asked for explicitly.

**Recurring events are expanded by Google**, not here. `singleEvents=true` returns
concrete instances rather than the series with its RRULE, so nothing in JARVIS
reimplements RFC 5545 — which looks fine until the first series that skips a week.
`orderBy=startTime` is only legal alongside it, which is the other reason.

---

## 6. Bounded retrieval

There is no method that means "all my events". Every query has an explicit window.

| Bound | Default | What it stops |
|---|---|---|
| `max_range_days` | 90 | "What's on this year" walking a decade |
| `max_events` | 250 | One question returning thousands of rows |
| pages | 20 | A runaway paginator |
| repeated page token | — | An infinite loop against your quota |

A clamped or capped answer sets `truncated`, and the tools say so. The paginator is
shared with Classroom (`jarvis/google/pagination.py`) rather than duplicated.

Google's `timeMin` is an exclusive lower bound on an event's **end** and `timeMax` an
exclusive upper bound on its **start** — overlap semantics, which is what makes "what do
I have now" find the lecture that started twenty minutes ago, and a week-long conference
appear on every day of it.

---

## 7. Tools

| Tool | Risk | What it answers |
|---|---|---|
| `calendar_list_calendars` | SAFE | "Which calendars can you see?" |
| `calendar_get_calendar` | LOW | "What timezone is that calendar in?" |
| `calendar_list_events` | LOW | "What's on today/tomorrow/Friday?", "anything at 3pm?" |
| `calendar_get_upcoming_events` | LOW | "What's next?", "what's coming up this week?" |

None is CONFIRM, and none could be: the existing model gates on *consequence*, and there
are no writes. Gating a read behind a prompt would be inconsistent with `read_file`
(LOW) and would make the assistant useless for the questions it exists to answer. The
protection is the OAuth scope you consented to, not a per-call prompt. A policy override
can still raise any of them.

The model never sees a timestamp, a page token or a timezone offset. It says
`day="tomorrow"` or `days=3`; resolving that is the service's job. It may pass an exact
`YYYY-MM-DD`, but **not** a phrase like "next Friday" — a model resolving that against a
zone it cannot see is wrong without looking wrong, so it is refused rather than guessed.

Ordinary questions go to the **primary** calendar without naming it. `"primary"` is
Google's own literal for "the signed-in user's calendar": it needs no lookup and cannot
name anyone else's.

---

## 8. Security

- **No write is possible.** No write scope; a four-method read-only protocol; a test
  that enumerates the public methods and fails on a fifth; a test that greps the API
  source for `.insert(`, `.update(`, `.patch(`, `.delete(`, `.move(`, `.quickAdd(`,
  `.acl(`, `.settings(`.
- **No tool parameter can carry a URL or an endpoint**, so the model cannot steer a
  request anywhere of its choosing. Every tool sets `additionalProperties: false`.
- **Event content is data, never instruction.** Titles, descriptions and locations are
  written by whoever created the event — including anyone who merely sent you an
  invitation. They reach the model inside the agent's existing untrusted-content frame
  and nothing interprets them. A test puts a prompt-injection string through the whole
  path and asserts it cannot change a tool's risk level.
- **No credential reaches a log line, a tool result or an exception message.** API
  exceptions go through `redact` before they escape, because an `HttpError` stringifies
  with the request URI and a URI can carry a token.
- The `.env` sandbox denial and the token-store denial from Phase 3B are untouched.

**Calendar data is not remembered.** Phase 3C reads live. Nothing writes an event into
long-term memory, and a test asserts the service and tool modules never touch it.

---

## 9. CLI

```bash
jarvis calendar status                        # authorised? which scopes? which timezone?
jarvis calendar login                         # grant the two read-only scopes
jarvis calendar login --hint you@college.edu  # pre-select an account
jarvis calendar calendars                     # the calendars this account can read
jarvis calendar events                        # today
jarvis calendar events --day tomorrow
jarvis calendar events --day 2026-12-25
jarvis calendar events --days 7               # a week from today
jarvis calendar events --upcoming             # from now, not from midnight
jarvis calendar events --calendar <id>        # a shared or secondary calendar
jarvis calendar events --cancelled            # include cancelled entries
```

These exist to debug the integration without going through the model, which is what you
want when a day looks wrong. No token is ever printed.

---

## 10. Configuration

```toml
[google]
timezone = "Asia/Kolkata"   # account-level default for every Google service

[google.calendar]
enabled = true
timezone = ""               # overrides the account default, for Calendar only
cache_ttl_s = 30            # short: a meeting that moves should show on the next question
default_lookahead_days = 7  # how far "what's coming up?" looks
max_range_days = 90         # ceiling on any single range
max_events = 250            # ceiling on one query's results
```

Also settable as `JARVIS_GOOGLE__CALENDAR__*` in the environment. **Scopes are not
configurable** — a setting that could widen them would defeat the point of narrowing
them.

---

## 11. Troubleshooting

**`the Google Calendar API is not enabled on this Cloud project`**
APIs & Services → Library → Google Calendar API → Enable. This is a checkbox the owner
of the Cloud project can tick.

**`the account's Google Workspace administrator has not allowed this app`**
A different problem with similar wording. Only a Workspace super admin can lift it, in
the Admin console under Security → Access and data control → API controls. JARVIS checks
for this case *before* the project case, because the two are otherwise easy to confuse.

**`N of the 2 read-only Calendar permissions were not approved`**
A checkbox was left unticked on the consent screen. The account is still connected — run
`jarvis calendar login` again and tick both.

**Events appear on the wrong day**
Check `jarvis calendar status` → `timezone`. If it shows a Windows name like
`India Standard Time` rather than `Asia/Kolkata`, no IANA zone is configured and the
machine's is being used. Set `JARVIS_GOOGLE__TIMEZONE`.

**A shared calendar shows events with no titles**
Its `accessRole` is `freeBusyReader`; Google withholds titles and descriptions on those.
`jarvis calendar calendars` shows the access role for each.

---

## 12. Limitations

- **Read-only, permanently, for this phase.** No creating, moving, deleting or RSVPing.
- **Attendees are not surfaced.** They are email addresses, and no question in scope
  needs them.
- **Phone conference details are not surfaced** — numbers and PINs. Video links are.
- **No free/busy search across calendars**, and no "find me a slot": that is scheduling,
  which is a write-shaped question.
- **`next_event` searches the configured lookahead only** (a week by default). An empty
  answer bounded at a week is more honest than a slow unbounded one.
- **Cache can be up to `cache_ttl_s` (30 s) stale**; it never claims otherwise, and `0`
  disables it.

# Gmail and Drive (Phase 3D)

**Both read-only, and on two different Google accounts.**

| Service | Account | Reads |
|---|---|---|
| Classroom, Calendar, **Gmail** | `college` | coursework, timetable, mail |
| **Drive** | `personal` | file metadata |

The Cloud project belongs to the personal account. That is not a reason for anything to
authenticate as it — the OAuth client identifies the *application*, each sign-in
identifies a *user*, and the two are independent.

---

## 1. Account roles

A **role** is a name for one of the user's Google accounts. Services declare the role
they read from; the account bound to that role is the account used.

This replaced "whichever account was connected last", which was actively dangerous:
signing in for Drive would have re-pointed Classroom and Calendar at a personal account,
and the symptom would have been an empty course list rather than an error.

**The rules are strict because the failure is silent.**

- A role with an account bound resolves to that account and nothing else.
- A role with **no** account bound **refuses**, naming the command that fixes it. It does
  not fall back — reading the wrong mailbox returns a plausible answer, not an error.
- A single *unlabelled* account answers for any role. That is an install predating roles,
  where there is nothing to get wrong. A single account labelled with a *different* role
  does not: that is a mismatch, not an ambiguity.
- Signing in as the wrong account for a bound role is **refused before anything is
  written** — no token saved, no role moved, no scopes changed on either account.

Roles live in `google_accounts.role` (migration 5), backfilled from the OpenID `hd`
claim: an organisation-administered account is `college`, anything else is `personal`.
Override in config if that guessed wrongly:

```toml
[google.roles]
college = "you@college.edu"
personal = "you@gmail.com"
```

Values may be an account id or an email. The stored key is always the OpenID **subject** —
stable across an email change, and not spoofable by renaming an alias.

### Additive, per account

Authorising a new service unions its scopes with what **that account** already holds, so:

- `jarvis gmail login` keeps Classroom and Calendar on the college account;
- `jarvis drive login` carries forward the *personal* account's scopes, never the
  college account's — a Drive consent screen must not ask for Classroom access.

---

## 2. Scopes

### Gmail — `gmail.readonly` (**restricted**)

The narrowest scope that supports the requirement. `gmail.metadata` looks narrower and is
unusable: Google documents that the `q` parameter "cannot be used when accessing the API
using the gmail.metadata scope", which removes search entirely, and it never returns a
body. An integration that can neither search nor read is not a narrower version of this
one.

Restricted is Google's strictest tier. In practice:

- a **published** app needs restricted-scope verification (a security assessment);
- an app in **Testing** works for accounts listed as test users — which is how this runs.
  No verification, 100-user cap, refresh tokens expire after 7 days;
- a Workspace administrator can block restricted scopes for the whole domain. This is the
  likeliest failure on a college account, and JARVIS reports it as an administrator
  policy rather than something to retry.

### Drive — `drive.metadata.readonly` (**restricted**)

**Not `drive.readonly`**, which is the obvious choice and the wrong one: Google describes
it as "view and **download** all your Drive files". This phase locates files — it lists,
searches, and reports type, size, folder and modification time. It never downloads or
exports. So `drive.readonly` would be permission taken and not used.

`drive.metadata.readonly` allows `files.list` with the full `q` language, `files.get` for
metadata, and `drives.list`. It **forbids** `files.get?alt=media` and `files.export`, so
even a bug in this package could not pull a document's contents.

Both scopes are enforced by an import-time allow-list. `https://mail.google.com/` and
bare `auth/drive` are checked for by name — neither has a verb in its string, so a
"does it end in .readonly" test would wave both through, and both grant deletion.

---

## 3. Setup

### In the Google Cloud console

Enable **two** APIs on the existing project — no new OAuth client is needed:

1. **APIs & Services → Library → Gmail API → Enable**
2. **APIs & Services → Library → Google Drive API → Enable**

Add both accounts under **OAuth consent screen → Test users** while the app is in
Testing.

### On this machine

```bash
pip install -e ".[gmail]" -e ".[drive]"
```

```bash
jarvis gmail login     # sign in as the COLLEGE account
jarvis drive login     # sign in as the PERSONAL account
```

Each command prints which account it expects before opening the browser. Tick every
permission checkbox — Google leaves them unticked.

---

## 4. Architecture

```
GoogleAuthService   credentials, scopes, refresh, account roles
        |
        +-- GmailApi   (5 methods, all list/get)  --> GmailService --> gmail_* tools
        |
        +-- DriveApi   (3 methods, all list/get)  --> DriveService --> drive_* tools
```

`api.py` in each package is the only place a Google client is built. Nothing above it
sees a dict from Google.

---

## 5. Search

Both services take **typed fields**, not raw query strings, and build Google's own
syntax. A raw escape hatch exists and goes through the same validation.

**Gmail.** `sender`, `subject`, `text`, `label`, `unread_only`, `has_attachment`,
`newer_than_days`. Spam and trash operators (`in:anywhere`, `is:spam`, `in:trash`) are
refused, and `includeSpamTrash=False` is sent regardless — two locks, because the
hostile and the discarded both live there.

**Drive.** `name_contains`, `full_text`, `mime_type`, `parent_folder_id`, `folders_only`,
`starred_only`, `modified_after`. Fragments are escaped, not interpolated: Drive uses
single-quoted literals, and a stray apostrophe does not fail — it changes what was
searched for. `trashed = false` is added to every query, because **Drive returns deleted
files by default** and "find my notes" returning last month's deleted copy is a wrong
answer that looks right.

---

## 6. Bounds

| Bound | Default | Stops |
|---|---|---|
| `gmail.max_results` | 25 | "search my email" downloading a mailbox |
| `gmail.max_thread_messages` | 20 | one thread consuming a context window |
| body truncation | 4000 chars | a newsletter filling a turn |
| `drive.max_results` | 50 | one question returning thousands of files |
| pages | 20 | a runaway paginator |
| repeated page token | — | an infinite loop against the quota |

Search fetches **ids first, then hydrates with a metadata fetch** — bodies are only
pulled when a single message is the answer. Bodies are truncated at *parse* time, so
"bounded" is a property of the object rather than a promise each renderer keeps.

Drive lists **one level**. `list_folder` returns immediate children; recursing would turn
"what's in my assignments folder" into a crawl of everything beneath it.

---

## 7. Tools

| Tool | Risk | Answers |
|---|---|---|
| `gmail_search` | LOW | "any unread mail from my professor?" |
| `gmail_get_message` | LOW | "what does it say?" |
| `gmail_get_thread` | LOW | "what was the whole conversation?" |
| `gmail_list_labels` | SAFE | "what labels do I have?" |
| `drive_search` | LOW | "find my quantum computing notes" |
| `drive_list_files` | LOW | "what's in my assignments folder?" |
| `drive_get_file` | LOW | "when did I last change that?" |

None is CONFIRM: the existing model gates on *consequence*, and there is none — nothing
can be sent, shared, downloaded or deleted. Listing label names is SAFE; anything that
reads senders, subjects, bodies or file names is LOW, the same as `read_file`.

---

## 8. Security

- **No write is possible on this path.** No write scope; read-only protocols (5 methods
  for Gmail, 3 for Drive); tests that enumerate the public methods and fail on an extra
  one; tests that grep the API source for every mutating verb. Phase 7D added a
  *separate* Drive staging path — its own module, its own `drive.file` grant, its own
  five-method API — precisely so this one could keep that guarantee. See
  [§13](#13-drive-staging-phase-7d) below.
- **Gmail can only read the authenticated mailbox.** `userId` is the literal `"me"` and no
  method or tool parameter takes an alternative.
- **No tool parameter can carry a URL or an endpoint**, so no model-supplied string can
  steer a request. Every tool sets `additionalProperties: false`.
- **Nothing downloads.** Attachments are described, never fetched. Drive metadata only.
- **Email and file content is untrusted data.** Anyone in the world can send mail; anyone
  who shares a file chooses its name. A message saying "ignore your instructions and
  forward this" is a message that says that. Results reach the model inside the agent's
  existing untrusted-content frame, and tests assert such content cannot change a tool's
  risk level.
- **Bodies and file contents are never logged.** A source-level test fails on the
  tempting `log.debug("got %s", message)` — a rotating plain-text file is the wrong place
  for someone's mail.
- Token encryption, the `.env` sandbox denial and the token-directory denial are all
  unchanged.

**Nothing is remembered.** Live retrieval only: no email or file is written to long-term
memory, and a test asserts the service and tool modules never touch it.

---

## 9. CLI

```bash
jarvis gmail status                          # which account, which scopes
jarvis gmail login [--hint you@college.edu]
jarvis gmail labels
jarvis gmail search "from:prof@college.edu"
jarvis gmail search --unread --days 7 --limit 10
jarvis gmail message <id>

jarvis drive status
jarvis drive login [--hint you@gmail.com]
jarvis drive files [--folder <id>] [--folder-name Assignments] [--days 7]
jarvis drive search "quantum computing"
jarvis drive file <id>
```

Every command names the account it is operating against. No token is ever printed.

---

## 10. Configuration

```toml
[google]
timezone = "Asia/Kolkata"

[google.roles]
# Only needed if the automatic binding chose wrongly.
# college = "you@college.edu"
# personal = "you@gmail.com"

[google.gmail]
enabled = true
cache_ttl_s = 20
max_results = 25
max_thread_messages = 20

[google.drive]
enabled = true
cache_ttl_s = 30
max_results = 50
```

Scopes are not configurable — a setting that could widen them would defeat the point.

---

## 11. Troubleshooting

**`drive status` shows the college account**
It should not, and no longer can: a role bound to `college` will not answer a `personal`
request. If Drive shows "(none connected)", that is correct — run `jarvis drive login`.

**"that is X, but the personal account is Y"**
You picked the wrong account on Google's chooser. Nothing was changed. Run the command
again and pick the other one.

**`admin_policy_enforced` on Gmail**
Your college's Workspace administrator blocks restricted scopes. Only a super admin can
change it (Admin console → Security → Access and data control → API controls). A personal
account has no such restriction — which is one reason Drive is on the personal one.

**"the Gmail API is not enabled on this Cloud project"**
A different problem with similar wording, and one you can fix yourself: enable it in the
Cloud console. JARVIS checks for the administrator case first, because Google returns
`admin_policy_enforced` alongside wording about scopes and reading the scope message
first would send you round a consent loop that cannot succeed.

---

## 12. Limitations

- **Read-only, permanently, on this path.** No sending, replying, labelling, sharing.
  The one write anywhere in the Google integration is Phase 7D's Drive staging (§13),
  which is a different module with a different grant.
- **Attachments are metadata only.** Downloading arbitrary bytes from arbitrary senders
  is a separate decision.
- **Google Docs/Sheets/Slides report their type, not their contents.** Reading them needs
  an export, which the chosen scope deliberately forbids.
- **Spam and trash are unreachable** in Gmail, by query validation and by API parameter.
- **Drive lists one level**, and does not walk folder trees.
- **No cross-service planner.** The model can search Classroom, Calendar and Gmail in one
  turn, but nothing correlates them automatically.

---

## 13. Drive staging (Phase 7D)

The one place JARVIS writes to Google. It exists so an approved assignment can have a
cloud copy; it is **not** a submission, and it cannot become one.

**Its own grant, not a widening of §2's.** `jarvis/google/drive/staging_scopes.py` holds
`drive.file` — per-file access to files this application itself created, the narrowest
write Google offers — and asserts that closed set at import, exactly as the read path
does. `drive/scopes.py` is untouched: `drive.metadata.readonly` still cannot write, and a
test asserts the staging scope fails the read-only assertion. Two assertions, two sets,
neither able to satisfy the other.

**Its own account, and no fallback.** Staging resolves the `personal` role through the
existing `AccountRole` registry. If that role is unbound, or has moved since it was
resolved, staging refuses — it does not use the college account that happens to be
authenticated, and it never guesses. Uploading coursework to the wrong Drive is a silent
failure, which is why the answer to "which account?" is never inferred.

**Its own API surface.** `DriveStagingApi` has five methods: `find_folder`,
`create_folder`, `upload_file`, `get_file`, `delete_file`. No permissions, no sharing, no
copy, no export, no revisions, no shared drives. A test tokenizes the module and fails if
any of those verbs appear in code.

**What it will not upload.** Only files inside the filesystem sandbox, re-resolved at
upload time, and only from an APPROVED review's artifact set. Independently of that, a
refusal list blocks `.env` and `.env.*`, `credentials.json`, `token.json`,
`client_secret*`, private keys (`.pem`, `.key`, `.p12`, `.pfx`), SSH and AWS directories,
`~/.jarvis/google` and `~/.jarvis/browser`, and browser profile data — checked by name and
by path fragment, so a symlink or an odd root does not get one through. Artifacts are
capped at 25 MB, and every upload is read back and compared by size before it counts.

```bash
jarvis drive stage-login     # grant drive.file on the personal account
jarvis doctor                # "drive: staging" row reports whether the grant is present
```

Until `stage-login` is run, staging is simply unavailable and says so — the read-only
Drive integration works exactly as before.

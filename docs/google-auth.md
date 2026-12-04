# Connecting a Google account (Phase 3A)

**This phase establishes authentication and nothing else.** JARVIS can sign in to a
Google account, keep the credential safe, refresh it, and tell you the state. It does
**not** read Classroom, Gmail, Calendar or Drive — none of those scopes are requested
anywhere, and no tool exists for them. Those come later, and each will ask for its own
scopes through the same service.

The whole integration is optional. JARVIS is fully usable without it, and `jarvis
doctor` reports an unconfigured Google integration as `ok`, not a failure.

---

## 1. Set up a Google Cloud project

You only do this once.

1. Go to the [Google Cloud console](https://console.cloud.google.com/) and create a
   project (or pick an existing one).
2. **APIs & Services → OAuth consent screen.** Choose **External** unless you have a
   Workspace organisation, fill in the app name and your email, and save. While the app
   is in *Testing*, add your own Google account under **Test users** — an unpublished
   consent screen will refuse anyone not on that list.
3. **APIs & Services → Credentials → Create credentials → OAuth client ID.**
   - Application type: **Desktop app**. This matters; a "Web application" client is
     rejected with an explanation, because the redirect rules are different.
   - Name it anything (`JARVIS desktop`).
4. Download the JSON, or copy the client ID and client secret.

### Redirect URI

**There is nothing to configure.** A Desktop app client is allowed to use a loopback
redirect, and Google does not require you to register the port. JARVIS asks the
operating system for a free port at sign-in time, so nothing collides and no firewall
rule is needed.

---

## 2. Give JARVIS the client

```bash
jarvis google setup
```

That is the whole step. It looks for the download, checks it is the right kind of
client, copies it into `~/.jarvis/google/`, and writes the one line of configuration
that points at it. Pass `--from <path>` if the file is somewhere unusual, or `--check`
to validate what is already configured without changing anything.

It prints the Cloud project and a **masked** client id. It never prints the secret.

**Where it looks, and only where it looks:** `~/.jarvis/google/`, `~/.jarvis/`, and your
`Downloads` folder matched against Google's own literal filename
(`client_secret_*.apps.googleusercontent.com.json`). It does not go looking through your
files for things that resemble credentials, and it says which directories it searched
when it finds nothing.

**Why `~/.jarvis/google/`** rather than `.env`: that directory is the one path
`jarvis.tools.fs_sandbox.Sandbox` refuses to resolve, so no `read_file` the model can
propose will reach the credential. `.env` sits inside the repository, which is a
sandbox root by default — it is denied too, but keeping the secret out of it entirely
is the better arrangement.

### Doing it by hand instead

The environment pair still works, in `.env`:

```
GOOGLE_OAUTH_CLIENT_ID=000000000000-xxxxxxxxxxxx.apps.googleusercontent.com
GOOGLE_OAUTH_CLIENT_SECRET=GOCSPX-your-client-secret
```

Environment wins if both are present. Neither source is ever written back to
`config.toml`, and the secret is held as a `SecretStr` so it cannot fall out of a
`repr` or a log line.

> A desktop OAuth client's "secret" is not truly secret — it ships inside the
> application and Google's own documentation says so. JARVIS still treats it as one.

`.gitignore` covers `client_secret*.json` and `*.token`, so an accidental copy inside
the repository will not be committed.

---

## 3. Sign in

```bash
jarvis google login
```

Your browser opens Google's consent screen. Approve it, and the tab tells you to come
back. That is the whole flow.

If what you actually want is Classroom, run `jarvis classroom login` instead — it does
this sign-in *and* grants the read-only Classroom scopes in one consent, so you choose
the account once rather than twice.

### Two Google accounts, and why they need not match

**The account that owns the Cloud project is not the account JARVIS reads.** A personal
Gmail can own the project while a school account owns the Classroom; this is the normal
arrangement, not a workaround. The client identifies *the application*; the sign-in
identifies *the user*. They are independent.

This matters because getting it wrong fails silently. Consent succeeds, a token is
stored, and the course list is simply empty — there is no error to read. So JARVIS
always sends `prompt=select_account`, which forces Google's account chooser to appear
even when the browser is already signed in to one account:

```bash
jarvis classroom login --hint you@college.edu
```

`--hint` pre-selects an entry on the chooser. It is a hint, not a restriction: the
chooser still appears, so a stale or mistyped value costs nothing. The same value can
live in configuration as `JARVIS_GOOGLE__LOGIN_HINT`.

`consent` is sent alongside it, so Google reliably returns a refresh token. Without one,
every restart would need the browser again.

### If the account is managed by an organisation

`jarvis google status` reports `account type` as either `personal Google account` or
`Workspace (yourdomain.edu)`, taken from the OpenID `hd` claim. A Workspace account's
administrator can refuse third-party apps outright, and when that happens Google returns
`admin_policy_enforced` — which JARVIS reports as an administrator policy rather than
telling you to try again, because nothing on this machine can lift it. The fix is a
Workspace super admin marking the OAuth client as trusted under **Admin console →
Security → Access and data control → API controls → Manage Third-Party App Access**.

```bash
jarvis google status
```

```
                    Google account
 state          authenticated
 account        you@example.com
 name           Your Name
 id             109876543210
 scopes         openid
                https://www.googleapis.com/auth/userinfo.email
                https://www.googleapis.com/auth/userinfo.profile
 connected      2026-09-06 19:40
 token expires  2026-09-06 20:40
 detail         Connected.
```

Nothing on that screen is a credential — `AuthStatus`, the object it prints, has no
field that could hold one.

---

## 4. Which flow, and why

**Loopback IP redirect with PKCE**, via
`google_auth_oauthlib.flow.InstalledAppFlow.run_local_server`.

Google's current *OAuth 2.0 for Mobile & Desktop Apps* guidance leaves exactly one
option for a Windows desktop application:

| Option | Status |
|---|---|
| **Loopback IP** (`http://127.0.0.1:<port>`) | **Recommended** for Windows/macOS/Linux desktop |
| Custom URI scheme | Mobile only; not supported for Android/Chrome apps |
| Out-of-band / manual copy-paste (`urn:ietf:wg:oauth:2.0:oob`) | **No longer supported** (retired from 2022) |

So JARVIS uses the loopback flow, and uses Google's own implementation of it rather
than hand-rolling the authorization-code exchange. Two details:

- **`127.0.0.1`, not `localhost`.** Google's guidance notes the hostname form can trip
  client firewalls.
- **Port 0.** The OS picks a free ephemeral port; the listener exists only for the few
  seconds the browser round-trip takes, and is gone afterwards. There is no publicly
  hosted server anywhere in this, and the browser is your own.

**PKCE** is enabled (`autogenerate_code_verifier=True`). Google marks it *recommended*
rather than required for installed apps; there is no reason for a new client not to.

---

## 5. Scopes

Phase 3A requests three, and only three:

```
openid
https://www.googleapis.com/auth/userinfo.email
https://www.googleapis.com/auth/userinfo.profile
```

That is the minimum needed to learn *who* signed in. The `openid` scope is what
produces the `sub` claim, and without a stable account identifier there is nothing to
key a stored credential on.

**Scopes are chosen by the caller, not by this layer:**

```python
creds = await auth.credentials_for(SOME_SERVICE_SCOPES)
```

`authenticate(scopes=...)` takes whatever a future adapter needs and adds the identity
scopes to it. That is the least-privilege model: a Classroom adapter will request
Classroom scopes and nothing else, rather than one accumulated "Google access" token
covering everything JARVIS has ever wanted. If a caller asks for credentials covering a
scope the account has not granted, it gets `ReauthenticationRequired` naming how many
are missing — not a silent failure and not an over-broad token.

No Gmail, Calendar, Classroom or Drive scope string appears anywhere in the codebase.

---

## 6. Where the credential is stored

| What | Where | Protection |
|---|---|---|
| Refresh token, access token, client secret | `~/.jarvis/google/<account_id>.token` | **Encrypted with Windows DPAPI** (`CryptProtectData`), bound to your Windows user |
| Account id, email, display name, scopes, timestamps | `google_accounts` table in `~/.jarvis/jarvis.db` | Non-secret metadata only |

**Credentials are never in SQLite.** `jarvis.db` holds conversation history, is read by
`jarvis memory`, is mirrored into `audit.jsonl`, and is the obvious thing to copy when
backing up. A credential in there would be a credential in all of those places. The
`google_accounts` table has no token column and will not gain one.

**Why DPAPI rather than Windows Credential Manager?** Credential Manager (through
`keyring`) would drag in `keyring` plus `pywin32-ctypes` and their dependencies, and
caps a credential blob at 2560 bytes — a Google token payload runs to roughly a
kilobyte, which is close enough to that ceiling to be a failure waiting for a longer
scope list. DPAPI is reached through stdlib `ctypes`, costs no dependency at all, has
no size limit, and gives the same property that matters: the file is useless to another
user on the machine and useless on any other machine.

**On POSIX** there is no equivalent needing neither a dependency nor a passphrase, so
the payload is written in the clear with mode `0600` and the scheme is recorded in the
file. That is a real, documented downgrade; Windows is the target platform.

The token directory is also **explicitly denied to the filesystem tools**, whatever
roots are configured — a `read_file` call cannot reach it even if someone points a
sandbox root at their home directory.

---

## 7. Authentication states

`jarvis google status` and `jarvis doctor` both report one of:

| State | Meaning | Doctor |
|---|---|---|
| `disabled` | switched off in settings | ok |
| `not_configured` | no OAuth client credentials — never set up | ok (optional) |
| `not_authenticated` | configured, nobody has signed in | warn |
| `authenticated` | a usable credential is held | ok |
| `token_expired` | access token lapsed; refreshes silently on next use | ok |
| `reauth_required` | refresh token revoked or rejected — only a human can fix it | warn |
| `error` | unreadable token file, malformed client config | fail |

Code asks `status().connected` rather than knowing any of this.

---

## 8. Token refresh

Access tokens last about an hour. JARVIS refreshes one **five minutes before it
expires** (`google.refresh_margin_s`), so a request never races the expiry. A refresh
response that omits a new refresh token does not lose the old one.

When Google says the grant is dead — `invalid_grant`, revoked, expired, deleted account
— the failure is recorded against the account and the state becomes `reauth_required`.
**It is not retried.** Nothing will attempt that credential again until you sign in,
which is the difference between a clear prompt and an app quietly hammering Google's
token endpoint with a key it knows is dead.

A *transient* failure (offline, a 5xx) is different: it is reported, the account is not
poisoned, and the next attempt tries again.

Nothing here raises into a conversation. Authentication failures produce a state and a
catchable exception; they never crash JARVIS.

---

## 9. Signing out

```bash
jarvis google logout
jarvis google logout --no-revoke     # delete locally without telling Google
```

Revokes the grant with Google, then deletes the token file and the `google_accounts`
row. **It touches nothing else** — conversation history, memories and audit records are
not involved. If revocation fails because you are offline, the local credential is
still removed: someone who said "log out" should end up logged out.

---

## 10. Security notes

- **No OAuth operation is exposed to the language model.** There is no `google_login`
  tool and there will not be one. Authorising and revoking access are application
  decisions, made through the CLI.
- **Tokens are never logged.** Two layers: a pattern scrubber for the well-known shapes
  (`refresh_token=`, `"access_token":`, bare `ya29.`/`1//`/`GOCSPX-` values) and a
  `SecretRedactingFilter` installed on both log handlers, told the exact values in play
  so an unanticipated shape cannot slip through either. Both are a net, not a plan —
  the plan is not to log them.
- **OAuth exception messages are sanitised at the boundary.** `oauthlib` and `requests`
  raise with the full token-endpoint response attached; every message leaving this
  package has been through the scrubber first.
- **`TokenBundle.__repr__` shows the account and scope count, never the secret.**
- **`AuthStatus` cannot carry a credential**, which is why the CLI and doctor can print
  it without a redaction step.
- Tests assert each of these, including that a full agent turn with Google connected
  sends nothing token-shaped to the model.

---

## 11. Configuration reference

```toml
[google]
enabled = true
client_secrets_file = "google/client_secret.json"  # what `google setup` writes
redirect_host = "127.0.0.1"
redirect_port = 0        # 0 = let the OS pick a free port
login_timeout_s = 180    # how long to wait at the consent screen
refresh_margin_s = 300   # refresh this long before expiry
default_account = ""     # which stored account to use when none is named
login_hint = ""          # pre-selects an account on Google's chooser
```

Everything is settable as `JARVIS_GOOGLE__<NAME>` in the environment too. The client id
and secret are **not** in this section — they are `GOOGLE_OAUTH_CLIENT_ID` and
`GOOGLE_OAUTH_CLIENT_SECRET`, read from the environment only.

## 12. Dependencies

```bash
pip install -e ".[google]"
```

- **`google-auth`** — credential objects, refresh, the authorised HTTP transport.
  Already arrives with the `gemini` extra, declared here so the OAuth path works
  without it.
- **`google-auth-oauthlib`** — Google's supported helper for the installed-app loopback
  flow. Pulls `oauthlib` and `requests-oauthlib`, both small and pure Python.

Deliberately **not** added: `google-api-python-client` (account identity comes from the
OpenID UserInfo endpoint over an authorised session, which needs nothing more) and
`keyring` (see §6).

---

## 13. Troubleshooting

**"Access blocked: JARVIS has not completed the Google verification process"**
Your consent screen is in *Testing* and your account is not a test user. Add it under
APIs & Services → OAuth consent screen → Test users.

**"This app is a Web application OAuth client"**
You downloaded the wrong client type. Create one of type **Desktop app**.

**The browser opens but nothing happens**
Something is blocking the loopback listener — usually an aggressive firewall or
security suite. The port is ephemeral, so allow the JARVIS Python process rather than a
specific port.

**`jarvis google status` says `error: the stored credential could not be read`**
The token file is corrupt, or was encrypted by a different Windows user. Run `jarvis
google logout` then `jarvis google login`.

**Sign-in worked but `status` shows `reauth_required` soon after**
The grant was revoked at
[myaccount.google.com/permissions](https://myaccount.google.com/permissions), or the
consent screen is in *Testing* — refresh tokens for unpublished apps expire after seven
days. Publishing the app removes that limit.

**Where is the token file?**
`~/.jarvis/google/<account_id>.token` — encrypted, and never readable through a JARVIS
filesystem tool. The OAuth client sits beside it as `client_secret.json`, under the same
denial.

**`Error 400: admin_policy_enforced`, or "blocked by your admin"**
The account's Google Workspace administrator has not allowed this app. Nothing on this
machine changes that; a super admin must trust the OAuth client under **Admin console →
Security → Access and data control → API controls → Manage Third-Party App Access**. If
the account has an alternative — a personal account enrolled in the same class, say —
signing in as that one is the other way round it.

**`Error 400: redirect_uri_mismatch`**
The OAuth client is a "Web application" rather than a "Desktop app". Create a Desktop app
client and run `jarvis google setup` again. `jarvis google setup --check` catches this
before you reach a browser.

**The browser said it worked, but `google status` says `not_authenticated`**
Consent and the token exchange are two separate steps. The browser tab is rendered when
Google redirects back, *before* the code is exchanged for a token — so a green tab proves
consent happened, not that a credential was stored. The terminal is where the real answer
appears, and a failure there is now logged as well as printed.

The usual cause is a **partial grant**. Google shows each non-identity permission as its
own checkbox, unticked by default, and clicking Continue without ticking them returns a
valid credential for a smaller set of scopes. JARVIS keeps that credential, connects the
account, and names the scopes that were not approved — run `jarvis classroom login` again
and tick every box. Nothing needs deleting first; the second consent upgrades the account
in place.

> Historically this lost the sign-in entirely: `oauthlib` raises on *any* difference
> between requested and granted scopes, which discarded the credential and left nothing
> behind — no token, no account row, no log line. JARVIS now relaxes that check for the
> exchange and verifies the granted scopes itself, which is both stricter and able to say
> what is missing.

**Signed in successfully, but there are no courses**
Most likely the wrong account. `jarvis google status` shows `signed in as` — if that is
the account that owns the Cloud project rather than the one that owns the Classroom, run
`jarvis google logout` and then `jarvis classroom login --hint you@college.edu`.

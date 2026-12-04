# Demonstrating the JARVIS desktop app

## Launch

```powershell
.\.venv\Scripts\jarvis-gui.exe                # live: cloud model router, real tools, voice
.\.venv\Scripts\jarvis-gui.exe --demo         # offline demo: no internet needed
```

Or double-click the Desktop **JARVIS** icon. For a one-click offline demo icon:

```powershell
.\scripts\install_shortcuts.ps1 -Demo         # adds "JARVIS Offline Demo" to the Desktop
```

A splash appears at once; the window follows in about 7 s, and the voice models finish
loading about 5 s after that. Launching again while JARVIS is open only brings the
window forward. Double-click the title area to maximise it for a projector.

## Controls

| Action | How |
|---|---|
| Speak | click **SPEAK**, or press **Space** (or **Ctrl+Space** from anywhere) |
| Wake word | **Ctrl+W** or click **WAKE OFF**, then say "Hey Jarvis" |
| Type a command | just start typing (or click the box, **/** or **Ctrl+K**), Enter to send |
| Interrupt speech | click **INTERRUPT** (the mic while it talks), or press Space |
| Cancel | **Esc**, or click the mic while it reads **ESC** |
| Leave the command line | **Esc** on an empty line (Space speaks again) |
| Approve / decline an action | the AUTHORISATION REQUIRED dialog: **ALLOW** / **DECLINE** |

## What the corner readout means

* `LIVE · CLOUD MODEL ROUTER`: answers come from real language models (Groq, Gemini,
  OpenRouter, Cloudflare; Ollama if installed).
* `OFFLINE DEMO · SIMULATED REASONING` (amber): no language model. Requests are matched
  by keywords to **real local tools**: the clock, the system probe, memory, and notes in
  `Documents\jarvis-demo`. Everything else, including speech recognition, the wake word,
  the voice, permissions and the audit log, is the real system.
* `GOOGLE · STORED SIGN-IN, UNVERIFIED`: a sign-in is saved locally, but JARVIS has not
  checked it with Google. It may have expired. `GOOGLE · OFF IN DEMO MODE`: Google is not
  contacted at all.
* `SUBMISSION OFF`: turning in Classroom work is disabled in this build, in every mode.

## A 5-minute demonstration (works offline: use `--demo`)

1. **Launch.** Point out the splash, then the reactor interface. Note the
   *OFFLINE DEMO · SIMULATED REASONING* label: the demo is honest about what is real.
2. **Voice.** Click **SPEAK** and say *"What time is it?"* The core shows LISTENING →
   TRANSCRIBING → WORKING (`CHRONOMETER`) → SPEAKING, and the reply appears in
   EXCHANGE and is spoken aloud.
3. **Wake word.** Press **Ctrl+W** (`WAKE ARMED`). Say *"Hey Jarvis"*, pause briefly, then
   *"How much memory is free?"* The answer comes from the real system probe.
4. **Typing.** Type *"Remember that the staff demo is today"* and press Enter. Then
   *"What do you remember about the demo?"* (stored in and recalled from the real
   memory database).
5. **Permission gate.** Type *"Create a note saying the demo works"*. The
   AUTHORISATION REQUIRED dialog names the exact file. Click **DECLINE**: JARVIS reports
   nothing was changed. Repeat and click **ALLOW**: the note is created in
   `Documents\jarvis-demo`. Every decision is in the audit log.
6. **Honesty about limits.** Type *"Show my Google Classroom assignments"*. In demo mode
   JARVIS says Google is not reachable and that it will not pretend. Submission is
   disabled in every mode.
7. **Interrupt / cancel.** Ask something long, then click **INTERRUPT** or press **Esc**.
8. **Close** with the X. The app exits in under a second with no leftover processes.

With internet, run the same sequence in live mode for real conversation (e.g.
*"Explain what a transformer is in two sentences"*).

## Known limits

* Live answers depend on the free-tier model providers; Groq was unavailable during
  testing, so replies came from Gemini (5–8 s). File actions in live mode depend on the
  model choosing the tool; the deterministic way to show the permission dialog is demo
  mode.
* The wake word needs a clear "Hey Jarvis" at normal volume; across a noisy room, use
  the SPEAK button.
* Listening stops after 4 s of silence; start speaking promptly after pressing SPEAK.
* Google features need a valid sign-in, which has expired for the college account. They
  are shown as unverified, never as working.

# Bundled fonts

## Cinzel

* **File:** `Cinzel-Variable.ttf` (variable weight axis, 400-900)
* **Version:** upstream `main` as of 2026-09-05
* **Source:** <https://github.com/google/fonts/tree/main/ofl/cinzel> — the canonical
  Google Fonts repository for the family.
* **Upstream project:** <https://github.com/NDISCOVER/Cinzel>
* **Copyright:** 2020 The Cinzel Project Authors
* **Licence:** SIL Open Font License 1.1 — full text in `OFL.txt` beside this file.

The OFL permits bundling and redistribution with software, including commercially,
provided the licence travels with the font and the font is not sold on its own. Both
conditions are met by shipping `OFL.txt` in this directory.

### Why it is bundled rather than assumed

Cinzel is not installed on a stock Windows system. Relying on a locally installed copy
would make the JARVIS wordmark render differently -- or fall back to a generic serif --
on any other machine. Shipping the file makes the identity portable.

### Where it is used

Only the two JARVIS wordmarks: the top-left identity in `Main.qml` and the engraved one
inside the reactor's bore in `CentralWell.qml`. Everything else in the interface stays
on Segoe UI; the contrast between an inscriptional name and technical readouts is
deliberate.

`Theme.qml` loads it via `FontLoader` and falls back to Palatino Linotype -- the
closest inscriptional face Windows ships -- if the file is ever missing.

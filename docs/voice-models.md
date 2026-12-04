# Voice models, and their licensing

## The short version

The default voice is a **fan-trained clone of a copyrighted performance**. Use it
personally. Do not ship it, sell anything with it, or put it in a public demo. If this
project ever becomes something other people run, the voice has to change.

Nothing in this section is legal advice. It is a description of what the model's own
publishers say about it, which is enough to make the cautious choice obvious.

## What is downloaded, and from where

`scripts/fetch_models.py` fetches into `$JARVIS_HOME/models` (default `~/.jarvis/models`).
No model file is ever committed to this repository — `.gitignore` excludes `*.onnx` and
`*.onnx.json` precisely so an absent-minded `git add -A` cannot do it for you.

| Thing | Source | Licence |
|---|---|---|
| Piper binary | [`rhasspy/piper`](https://github.com/rhasspy/piper) release `2023.11.14-2` | MIT (that release) |
| `jarvis-high`, `jarvis-medium` | [`jgkawell/jarvis`](https://huggingface.co/jgkawell/jarvis) | **Community-trained. Personal use only.** |
| `en_GB-alan-medium` | [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices) | Open, redistributable |
| `base.en` (speech-to-text) | Systran / faster-whisper on Hugging Face | MIT |
| `hey_jarvis` (wake word) | [`dscripka/openWakeWord`](https://github.com/dscripka/openWakeWord) | Apache 2.0 |

## The JARVIS voice specifically

`jgkawell/jarvis` is a community model trained to imitate Paul Bettany's performance as
J.A.R.V.I.S. in the Marvel films. The projects distributing it state it is **not
licensed for commercial use**, and the underlying performance is copyrighted and the
voice itself is the likeness of a living person.

So:

- **Fine:** running it on your own laptop, for yourself.
- **Not fine:** publishing audio made with it, using it in anything commercial,
  redistributing the weights, or using it to make it sound like a real person said
  something they did not.

There is a second reason to be careful, beyond copyright: a convincing synthetic voice
of a real person is the raw material of impersonation. Keeping it local is the whole
mitigation.

## Using a properly licensed voice instead

`en_GB-alan-medium` is Piper's own British voice — calm, clear, redistributable, and a
perfectly reasonable JARVIS. One line:

```
JARVIS_TTS__VOICE=en_GB-alan-medium
```

```powershell
.\.venv\Scripts\python.exe scripts\fetch_models.py --piper --voice en_GB-alan-medium
```

If this project is ever shared, this becomes the default and the JARVIS model becomes
an opt-in for the person running it, on their own responsibility.

## How the code stays out of it

`PiperTTS` knows nothing about JARVIS. It takes a path to an `.onnx` file and a sidecar
`.onnx.json`, reads the sample rate from the sidecar, and synthesises. The voice is
configuration; the persona — British, dry, restrained — lives separately in
`core/agent/persona.py` as prompt text.

That separation is the point. The character and the voice can each change without the
other, and swapping to ElevenLabs, Kokoro, or something not yet released is a new
`TTSProvider` implementation, not an edit to the pipeline.

## If the voice will not load

`PiperTTS.is_available()` returns false when the binary or the model is missing, and
`build_voice_pipeline` falls back to Windows SAPI (and then to printed text). You get a
worse-sounding assistant rather than a crash, and `jarvis doctor` tells you exactly
which file is missing and the command that fetches it.

"""Download the models and binaries JARVIS needs.

Run:  .venv\\Scripts\\python.exe scripts/fetch_models.py --all

Everything lands under ``~/.jarvis/models`` (or ``$JARVIS_HOME/models``). Nothing is
committed to this repository -- see ``docs/voice-models.md`` for why that matters for
the JARVIS voice in particular.

Each downloader is idempotent: an existing file of the right size is left alone, so
re-running after a failure only fetches what is missing.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis.config.settings import load_settings

# --- sources ---------------------------------------------------------------
# Pinned by full URL rather than "latest", so a fresh install a year from now gets the
# same files this was tested against.

PIPER_BINARY_URL = (
    "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip"
)
PIPER_BINARY_URL_LINUX = (
    "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz"
)

_HF = "https://huggingface.co"

VOICES: dict[str, tuple[str, str]] = {
    # name: (onnx url, config url)
    "jarvis-high": (
        f"{_HF}/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/high/jarvis-high.onnx",
        f"{_HF}/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/high/jarvis-high.onnx.json",
    ),
    "jarvis-medium": (
        f"{_HF}/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/medium/jarvis-medium.onnx",
        f"{_HF}/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/medium/jarvis-medium.onnx.json",
    ),
    # Piper's own British voice. Properly licensed, unlike the two above.
    "en_GB-alan-medium": (
        f"{_HF}/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx",
        f"{_HF}/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json",
    ),
}

_VOICE_LICENCE_WARNING = """
  Note on this voice: the JARVIS models are community-trained clones of a copyrighted
  performance. They are for personal use only, are not licensed commercially, and must
  not be redistributed. See docs/voice-models.md. Use en_GB-alan-medium instead if you
  need a properly licensed British voice.
"""


def download(url: str, destination: Path, label: str) -> bool:
    """Stream a file to disk with a progress line. Returns False on failure."""
    if destination.exists() and destination.stat().st_size > 0:
        print(f"  {label}: already present")
        return True

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Download beside the target, then rename. An interrupted download must not leave
    # a truncated file that looks complete to the next run.
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            written = 0
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1 << 16):
                    handle.write(chunk)
                    written += len(chunk)
                    if total:
                        percent = 100 * written / total
                        print(f"\r  {label}: {percent:5.1f}%", end="", flush=True)
            print(f"\r  {label}: done ({written / 1e6:.1f} MB)      ")
        partial.replace(destination)
        return True
    except httpx.HTTPError as exc:
        print(f"\r  {label}: FAILED ({exc})            ")
        partial.unlink(missing_ok=True)
        return False


def fetch_piper_binary(models_dir: Path) -> bool:
    """Download and unpack the Piper executable."""
    target_dir = models_dir / "piper"
    executable = target_dir / ("piper.exe" if sys.platform == "win32" else "piper")
    if executable.exists():
        print("  piper binary: already present")
        return True

    if sys.platform == "win32":
        url = PIPER_BINARY_URL
    elif sys.platform.startswith("linux"):
        url = PIPER_BINARY_URL_LINUX
    else:
        print(f"  piper binary: no prebuilt download for {sys.platform}.")
        print("    Install it yourself and set JARVIS_TTS__PIPER_BINARY to its path.")
        return False

    print(f"  piper binary: downloading from {url.rsplit('/', 1)[-1]}")
    try:
        response = httpx.get(url, follow_redirects=True, timeout=120.0)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        print(f"  piper binary: FAILED ({exc})")
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    if url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(target_dir)
    else:
        import tarfile

        with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
            archive.extractall(target_dir)

    # Both archives contain a top-level `piper/` directory; flatten it so the path the
    # settings expect is the path that exists.
    nested = target_dir / "piper"
    if nested.is_dir() and not executable.exists():
        for item in nested.iterdir():
            item.replace(target_dir / item.name)
        nested.rmdir()

    if not executable.exists():
        print(f"  piper binary: unpacked, but no executable at {executable}")
        return False
    if sys.platform != "win32":
        executable.chmod(0o755)
    print(f"  piper binary: ready at {executable}")
    return True


def fetch_voice(models_dir: Path, voice: str) -> bool:
    if voice not in VOICES:
        print(f"  voice: unknown voice {voice!r}. Known: {', '.join(VOICES)}")
        return False

    onnx_url, config_url = VOICES[voice]
    voices_dir = models_dir / "piper" / "voices"
    ok = download(onnx_url, voices_dir / f"{voice}.onnx", f"voice {voice}")
    # The sidecar carries the sample rate. Without it the voice plays at the wrong
    # speed, so a partial success here is a failure.
    ok = download(config_url, voices_dir / f"{voice}.onnx.json", f"voice {voice} config") and ok

    if ok and voice.startswith("jarvis-"):
        print(_VOICE_LICENCE_WARNING)
    return ok


def fetch_whisper(models_dir: Path, model: str) -> bool:
    """Trigger faster-whisper's own download so first use is not a surprise delay."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print('  whisper: faster-whisper is not installed. Run: pip install -e ".[voice]"')
        return False

    print(f"  whisper: fetching {model} (this can take a minute)")
    try:
        WhisperModel(
            model,
            device="cpu",
            compute_type="int8",
            download_root=str(models_dir / "whisper"),
        )
    except Exception as exc:
        print(f"  whisper: FAILED ({exc})")
        return False
    print(f"  whisper: {model} ready")
    return True


_KOKORO_RELEASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)


def fetch_kokoro(models_dir: Path) -> bool:
    """Fetch the Kokoro ONNX model and voice bank (the production TTS voice)."""
    target = models_dir / "kokoro"
    target.mkdir(parents=True, exist_ok=True)
    files = {
        "kokoro-v1.0.onnx": f"{_KOKORO_RELEASE}/kokoro-v1.0.onnx",
        "voices-v1.0.bin": f"{_KOKORO_RELEASE}/voices-v1.0.bin",
    }
    ok = True
    for name, url in files.items():
        ok = download(url, target / name, f"kokoro {name}") and ok
    if ok:
        print(f"  kokoro: ready at {target}")
    return ok


def fetch_wakeword(model: str) -> bool:
    """Fetch the openWakeWord models, including its melspectrogram front end."""
    try:
        import openwakeword.utils
    except ImportError:
        print('  wake word: openwakeword is not installed. Run: pip install -e ".[voice]"')
        return False

    print(f"  wake word: fetching {model}")
    try:
        # The shared feature-extraction models are needed regardless of which wake
        # word is used, so fetch them unconditionally.
        openwakeword.utils.download_models([model])
    except Exception as exc:
        print(f"  wake word: FAILED ({exc})")
        return False
    print(f"  wake word: {model} ready")
    return True


# Optional semantic-memory embedding model: MiniLM exported to ONNX (~90 MB). The
# hashing embedder is the default and needs none of this; this is only for
# cross-vocabulary recall ("what language should I use?" -> "prefers Python").
_EMBEDDING_FILES = {
    "model.onnx": f"{_HF}/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx",
    "tokenizer.json": f"{_HF}/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json",
}


def fetch_embeddings(models_dir: Path) -> bool:
    """Download the optional ONNX sentence-embedding model."""
    target = models_dir / "embeddings"
    ok = True
    for name, url in _EMBEDDING_FILES.items():
        ok = download(url, target / name, f"embeddings/{name}") and ok
    if ok:
        print("  embeddings: set JARVIS_MEMORY__EMBEDDING_PROVIDER=auto (the default) to use it")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Fetch everything.")
    parser.add_argument("--piper", action="store_true", help="Piper binary and the voice.")
    parser.add_argument("--whisper", action="store_true", help="The speech-to-text model.")
    parser.add_argument("--wakeword", action="store_true", help="The wake word model.")
    parser.add_argument("--kokoro", action="store_true", help="The Kokoro TTS model and voices.")
    parser.add_argument(
        "--embeddings", action="store_true", help="The optional semantic-memory model."
    )
    parser.add_argument(
        "--voice",
        default=None,
        help=f"Which Piper voice. One of: {', '.join(VOICES)}. Defaults to the configured one.",
    )
    args = parser.parse_args()

    if not any(
        [args.all, args.piper, args.kokoro, args.whisper, args.wakeword, args.embeddings]
    ):
        parser.print_help()
        return 1

    settings = load_settings()
    settings.ensure_dirs()
    models_dir = settings.paths.models_dir
    print(f"Fetching into {models_dir}\n")

    results: list[tuple[str, bool]] = []
    if args.all or args.piper:
        results.append(("piper binary", fetch_piper_binary(models_dir)))
        results.append(("piper voice", fetch_voice(models_dir, args.voice or settings.tts.voice)))
    if args.all or args.kokoro:
        results.append(("kokoro", fetch_kokoro(models_dir)))
    if args.all or args.whisper:
        results.append(("whisper", fetch_whisper(models_dir, settings.stt.model)))
    if args.all or args.wakeword:
        results.append(("wake word", fetch_wakeword(settings.wake.model)))
    if args.embeddings:  # not in --all: it is optional and large
        results.append(("embeddings", fetch_embeddings(models_dir)))

    failed = [name for name, ok in results if not ok]
    print()
    if failed:
        print(f"Incomplete: {', '.join(failed)}. Re-run to retry only what is missing.")
        return 1
    print("All requested downloads complete. Run `jarvis doctor` to confirm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

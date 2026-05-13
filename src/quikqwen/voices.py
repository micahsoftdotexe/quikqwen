"""Voice resources: VCTK download / lookup and Qwen built-in speaker presets."""

import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

VCTK_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip?sequence=2&isAllowed=y"
VCTK_DIR = Path.home() / ".local" / "share" / "quikqwen" / "vctk"
VCTK_AUDIO_DIR = VCTK_DIR / "wav48_silence_trimmed"
VCTK_TXT_DIR = VCTK_DIR / "txt"

# Default speaker if none specified
DEFAULT_SPEAKER = "p273"  # Male, British English


@dataclass(frozen=True)
class QwenPreset:
    name: str
    language: str
    description: str


# Built-in CustomVoice presets shipped with Qwen3-TTS-12Hz-*-CustomVoice models.
# These work without the VCTK download and are the recommended workaround for
# AMD voice-cloning hangs (https://github.com/QwenLM/Qwen3-TTS/issues/93).
QWEN_PRESETS: list[QwenPreset] = [
    QwenPreset("Vivian",   "Chinese",                  "Bright, slightly edgy young female"),
    QwenPreset("Serena",   "Chinese",                  "Warm, gentle young female"),
    QwenPreset("Uncle_Fu", "Chinese",                  "Seasoned low, mellow timbre male"),
    QwenPreset("Dylan",    "Chinese (Beijing dialect)", "Youthful clear natural timbre male"),
    QwenPreset("Eric",     "Chinese (Sichuan dialect)", "Lively slightly husky bright male"),
    QwenPreset("Ryan",     "English",                  "Dynamic strong rhythmic drive male"),
    QwenPreset("Aiden",    "English",                  "Sunny American clear midrange male"),
    QwenPreset("Ono_Anna", "Japanese",                 "Playful light nimble timbre female"),
    QwenPreset("Sohee",    "Korean",                   "Warm rich emotion female"),
]
QWEN_PRESET_NAMES = {p.name for p in QWEN_PRESETS}


def is_vctk_downloaded() -> bool:
    """Check if the VCTK dataset has been downloaded and extracted."""
    return VCTK_AUDIO_DIR.exists() and any(VCTK_AUDIO_DIR.iterdir())


def get_available_speakers() -> list[str]:
    """Return sorted list of available VCTK speaker IDs."""
    if not is_vctk_downloaded():
        return []
    return sorted(
        d.name for d in VCTK_AUDIO_DIR.iterdir()
        if d.is_dir() and d.name.startswith("p")
    )


def get_speaker_samples(speaker_id: str, max_samples: int = 5) -> list[str]:
    """Get audio file paths for a given speaker.

    Returns up to max_samples files, preferring mic1 recordings.
    """
    speaker_dir = VCTK_AUDIO_DIR / speaker_id
    if not speaker_dir.exists():
        raise FileNotFoundError(
            f"Speaker '{speaker_id}' not found. "
            f"Run 'quikqwen list-voices' to see available speakers."
        )

    mic1_files = sorted(speaker_dir.glob("*_mic1.flac"))
    if mic1_files:
        return [str(f) for f in mic1_files[:max_samples]]

    all_files = sorted(speaker_dir.glob("*.flac"))
    if not all_files:
        all_files = sorted(speaker_dir.glob("*.wav"))

    if not all_files:
        raise FileNotFoundError(
            f"No audio files found for speaker '{speaker_id}' in {speaker_dir}"
        )

    return [str(f) for f in all_files[:max_samples]]


def get_speaker_ref_text(audio_path: str) -> str | None:
    """Load the VCTK transcript matching a given audio sample path.

    VCTK layout: wav48_silence_trimmed/p###/p###_xxx_mic1.flac maps to
    txt/p###/p###_xxx.txt. Returns None if the transcript can't be found.
    """
    audio = Path(audio_path)
    speaker_id = audio.parent.name  # "p###"
    stem = audio.stem  # e.g. "p273_001_mic1"
    if stem.endswith("_mic1") or stem.endswith("_mic2"):
        stem = stem[:-5]
    txt_path = VCTK_TXT_DIR / speaker_id / f"{stem}.txt"
    if not txt_path.exists():
        return None
    try:
        return txt_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def resolve_voice(voice_path: str | None, speaker_id: str | None) -> str | list[str]:
    """Resolve voice reference to file path(s).

    Priority:
    1. Custom voice file (--voice)
    2. VCTK speaker (--speaker or default)
    3. Error if VCTK not downloaded

    Returns a single path string or a list of paths for multiple samples.
    """
    if voice_path:
        path = Path(voice_path)
        if not path.exists():
            raise FileNotFoundError(f"Voice file not found: {voice_path}")
        return str(path)

    if not is_vctk_downloaded():
        print(
            "Error: No voice specified and VCTK dataset not found.\n"
            "Either:\n"
            "  1. Download voices:    quikqwen download-voices\n"
            "  2. Provide your own:   quikqwen convert book.epub --voice my_voice.wav\n"
            "  3. Use a Qwen preset:  quikqwen convert book.epub --qwen-speaker Aiden\n",
            file=sys.stderr,
        )
        sys.exit(1)

    speaker = speaker_id or DEFAULT_SPEAKER
    samples = get_speaker_samples(speaker)
    print(f"Using VCTK speaker: {speaker} ({len(samples)} reference samples)", file=sys.stderr)
    return samples


def _download_progress(block_num: int, block_size: int, total_size: int) -> None:
    """Print download progress."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\r  {mb_done:.0f}/{mb_total:.0f} MB ({pct:.1f}%)", end="", file=sys.stderr)
    else:
        mb_done = downloaded / (1024 * 1024)
        print(f"\r  {mb_done:.0f} MB downloaded", end="", file=sys.stderr)


def download_vctk() -> None:
    """Download and extract the VCTK corpus (audio + transcripts)."""
    if is_vctk_downloaded():
        speakers = get_available_speakers()
        print(f"VCTK dataset already downloaded ({len(speakers)} speakers available).")
        print(f"Location: {VCTK_DIR}")
        return

    print("Downloading VCTK Corpus (CC BY 4.0, University of Edinburgh)")
    print("This is approximately 11 GB — it may take a while.\n")

    VCTK_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = VCTK_DIR / "VCTK-Corpus-0.92.zip"

    try:
        print("Downloading...", file=sys.stderr)
        urlretrieve(VCTK_URL, zip_path, reporthook=_download_progress)
        print(file=sys.stderr)

        print("Extracting audio + transcripts...", file=sys.stderr)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                m for m in zf.namelist()
                if "wav48_silence_trimmed/" in m or "/txt/" in m
            ]
            for i, member in enumerate(members):
                # Strip the top-level "VCTK-Corpus-0.92/" prefix
                parts = member.split("/", 1)
                if len(parts) > 1:
                    target = VCTK_DIR / parts[1]
                    if member.endswith("/"):
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, open(target, "wb") as dst:
                            dst.write(src.read())

                if (i + 1) % 1000 == 0:
                    print(f"\r  Extracted {i + 1}/{len(members)} files", end="", file=sys.stderr)

        print(file=sys.stderr)
    finally:
        if zip_path.exists():
            zip_path.unlink()
            print("Cleaned up zip file.", file=sys.stderr)

    speakers = get_available_speakers()
    print(f"\nDone! {len(speakers)} speakers available.")
    print(f"Location: {VCTK_DIR}")
    print(f"\nAttribution: CSTR VCTK Corpus, University of Edinburgh (CC BY 4.0)")
    print(f"Run 'quikqwen list-voices' to see all speakers.")


def list_voices() -> None:
    """Print available VCTK speakers."""
    if not is_vctk_downloaded():
        print("VCTK dataset not downloaded yet.")
        print("Run 'quikqwen download-voices' to download it (~11 GB).")
        return

    speakers = get_available_speakers()
    print(f"Available VCTK speakers ({len(speakers)} total):\n")

    for speaker_id in speakers:
        speaker_dir = VCTK_AUDIO_DIR / speaker_id
        num_files = len(list(speaker_dir.glob("*_mic1.flac")))
        if num_files == 0:
            num_files = len(list(speaker_dir.glob("*.flac")))
        marker = " (default)" if speaker_id == DEFAULT_SPEAKER else ""
        print(f"  {speaker_id}  ({num_files} samples){marker}")

    print(f"\nUsage: quikqwen convert book.epub --speaker p225")
    print(f"Attribution: CSTR VCTK Corpus, University of Edinburgh (CC BY 4.0)")


def list_qwen_speakers() -> None:
    """Print Qwen3-TTS CustomVoice presets."""
    name_w = max(len(p.name) for p in QWEN_PRESETS)
    lang_w = max(len(p.language) for p in QWEN_PRESETS)
    print("Qwen3-TTS built-in CustomVoice presets:\n")
    for p in QWEN_PRESETS:
        print(f"  {p.name:<{name_w}}  {p.language:<{lang_w}}  {p.description}")
    print("\nUsage: quikqwen convert book.epub --qwen-speaker Aiden")
    print("These presets work without the VCTK download and are the recommended")
    print("workaround for AMD voice-cloning issues (Qwen3-TTS #93).")

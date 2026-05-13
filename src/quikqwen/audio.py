"""Audio concatenation and export."""

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


# Fallback sample rate used when generating silence before any model output is
# available (e.g. between chapters). Qwen 3 TTS returns its own sample rate
# alongside each generation; that value is preferred wherever available.
DEFAULT_SAMPLE_RATE = 24000


def make_silence(duration_seconds: float, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Create a silence array of the given duration."""
    return np.zeros(int(duration_seconds * sample_rate), dtype=np.float32)


def concatenate_chapter(
    chunk_paths: list[str],
    paragraph_ends: set[int],
    para_pause: float = 0.75,
) -> tuple[np.ndarray, int]:
    """Merge chunk WAV files into a single chapter audio array.

    Sample rate is inferred from the first chunk file; subsequent chunks are
    expected to match.

    Returns:
        Tuple of (audio array, sample rate).
    """
    segments = []
    sample_rate = DEFAULT_SAMPLE_RATE

    for i, path in enumerate(chunk_paths):
        data, sr = sf.read(path, dtype="float32")
        if i == 0:
            sample_rate = sr
        segments.append(data)

        if i in paragraph_ends and i < len(chunk_paths) - 1:
            segments.append(make_silence(para_pause, sample_rate))

    if not segments:
        return np.array([], dtype=np.float32), sample_rate

    return np.concatenate(segments), sample_rate


def sanitize_filename(name: str) -> str:
    """Convert a chapter title to a safe filename component."""
    name = name.lower().strip()
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"[\s]+", "_", name)
    return name[:50]


def export_audio(
    audio: np.ndarray,
    sample_rate: int,
    output_path: str,
    fmt: str = "wav",
) -> str:
    """Export audio array to WAV or MP3.

    Returns the output file path.
    """
    output = Path(output_path)

    if fmt == "wav":
        sf.write(str(output), audio, sample_rate)
    elif fmt == "mp3":
        if not shutil.which("ffmpeg"):
            raise RuntimeError(
                "ffmpeg is required for MP3 export. Install it with your package manager."
            )
        tmp_wav = output.with_suffix(".tmp.wav")
        sf.write(str(tmp_wav), audio, sample_rate)
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(tmp_wav),
                    "-codec:a", "libmp3lame", "-qscale:a", "2",
                    str(output),
                ],
                capture_output=True,
                check=True,
            )
        finally:
            tmp_wav.unlink(missing_ok=True)

    return str(output)

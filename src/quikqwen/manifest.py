"""Resume manifest — records each chunk's identity so a re-run can detect
which on-disk WAVs are still valid and which are stale.

A WAV is reusable only when the prior run's manifest entry has the same
text hash AND the run-identity fields (model, mode, ref audio, ref text,
language, normalizer version) match. Anything else and we resynthesize.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


MANIFEST_VERSION = 1


@dataclass
class ChunkEntry:
    i: int
    sha256: str
    len: int
    is_paragraph_end: bool
    basename: str


@dataclass
class ChapterEntry:
    index: int
    title: str
    chunks: list[ChunkEntry] = field(default_factory=list)


@dataclass
class Manifest:
    version: int
    input: str
    input_mtime: float
    chunk_size: int
    language: str
    normalizer_version: int
    model_id: str
    mode: str
    ref_audio_sha256: str | None
    ref_text_sha256: str | None
    speaker: str | None
    instruct: str | None
    chapters: list[ChapterEntry] = field(default_factory=list)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def chunk_basename(chapter_index: int, chunk_index: int) -> str:
    return f"ch{chapter_index:03d}_chunk{chunk_index:05d}.wav"


def build_manifest(
    *,
    input_path: str | Path,
    chapter_chunks: list[tuple[object, list[object]]],
    chunk_size: int,
    language: str,
    normalizer_version: int,
    model_id: str,
    mode: str,
    ref_audio_sha256: str | None,
    ref_text_sha256: str | None,
    speaker: str | None,
    instruct: str | None,
) -> Manifest:
    """Build an in-memory Manifest from a list of (Chapter, [Chunk]) pairs.

    Caller hands in already-normalized, already-chunked text — we just hash
    each chunk and record its identity.
    """
    input_path = Path(input_path)
    chapters: list[ChapterEntry] = []
    for ch, chunks in chapter_chunks:
        entries = [
            ChunkEntry(
                i=i,
                sha256=text_sha256(chunk.text),
                len=len(chunk.text),
                is_paragraph_end=bool(chunk.is_paragraph_end),
                basename=chunk_basename(ch.index, i),
            )
            for i, chunk in enumerate(chunks)
        ]
        chapters.append(ChapterEntry(index=ch.index, title=ch.title, chunks=entries))

    return Manifest(
        version=MANIFEST_VERSION,
        input=str(input_path),
        input_mtime=input_path.stat().st_mtime if input_path.exists() else 0.0,
        chunk_size=chunk_size,
        language=language,
        normalizer_version=normalizer_version,
        model_id=model_id,
        mode=mode,
        ref_audio_sha256=ref_audio_sha256,
        ref_text_sha256=ref_text_sha256,
        speaker=speaker,
        instruct=instruct,
        chapters=chapters,
    )


def save_manifest(manifest: Manifest, path: str | Path) -> None:
    """Write the manifest to disk atomically."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(asdict(manifest), fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_manifest(path: str | Path) -> Manifest | None:
    """Load a prior manifest from disk. Returns None on missing/corrupt."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("version") != MANIFEST_VERSION:
        return None

    chapters = [
        ChapterEntry(
            index=c["index"],
            title=c["title"],
            chunks=[ChunkEntry(**ck) for ck in c.get("chunks", [])],
        )
        for c in data.get("chapters", [])
    ]
    return Manifest(
        version=data["version"],
        input=data.get("input", ""),
        input_mtime=data.get("input_mtime", 0.0),
        chunk_size=data.get("chunk_size", 0),
        language=data.get("language", ""),
        normalizer_version=data.get("normalizer_version", 0),
        model_id=data.get("model_id", ""),
        mode=data.get("mode", ""),
        ref_audio_sha256=data.get("ref_audio_sha256"),
        ref_text_sha256=data.get("ref_text_sha256"),
        speaker=data.get("speaker"),
        instruct=data.get("instruct"),
        chapters=chapters,
    )


def run_identity_matches(prior: Manifest, current: Manifest) -> bool:
    """True iff prior WAVs can still belong to the current run.

    Comparing input path/mtime is deliberately omitted — a user editing
    their EPUB's metadata shouldn't invalidate the cache; per-chunk hashes
    catch any text changes.
    """
    return (
        prior.model_id == current.model_id
        and prior.mode == current.mode
        and prior.language == current.language
        and prior.normalizer_version == current.normalizer_version
        and prior.ref_audio_sha256 == current.ref_audio_sha256
        and prior.ref_text_sha256 == current.ref_text_sha256
        and prior.speaker == current.speaker
        and prior.instruct == current.instruct
    )


@dataclass
class ChunkStatus:
    chapter_index: int
    chunk_index: int
    entry: ChunkEntry
    done: bool  # WAV present and identity+hash valid


def classify(
    prior: Manifest | None,
    current: Manifest,
    tmp_dir: Path,
) -> tuple[list[ChunkStatus], list[Path]]:
    """Walk the current manifest and decide done vs pending per chunk.

    Returns (statuses, stale_paths). stale_paths are existing WAVs that no
    longer match the current hash and should be deleted before synthesis.
    """
    statuses: list[ChunkStatus] = []
    stale: list[Path] = []

    identity_ok = prior is not None and run_identity_matches(prior, current)
    prior_by_key: dict[tuple[int, int], ChunkEntry] = {}
    if prior is not None:
        for ch in prior.chapters:
            for ck in ch.chunks:
                prior_by_key[(ch.index, ck.i)] = ck

    for ch in current.chapters:
        for ck in ch.chunks:
            key = (ch.index, ck.i)
            wav_path = tmp_dir / ck.basename
            wav_exists = wav_path.exists()

            done = False
            if identity_ok and wav_exists:
                prior_entry = prior_by_key.get(key)
                if prior_entry is not None and prior_entry.sha256 == ck.sha256:
                    done = True

            if wav_exists and not done:
                stale.append(wav_path)

            statuses.append(
                ChunkStatus(
                    chapter_index=ch.index,
                    chunk_index=ck.i,
                    entry=ck,
                    done=done,
                )
            )

    return statuses, stale


def sweep_orphan_partials(tmp_dir: Path) -> int:
    """Delete *.partial files left by a prior crashed run. Returns count."""
    if not tmp_dir.exists():
        return 0
    count = 0
    for p in tmp_dir.glob("*.partial"):
        try:
            p.unlink()
            count += 1
        except OSError:
            pass
    return count

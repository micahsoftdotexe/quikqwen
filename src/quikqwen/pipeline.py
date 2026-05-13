"""Pipeline orchestrator — ties parsing, normalizing, chunking, synthesis, and audio together."""

import os
import sys
import time
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from quikqwen.audio import (
    DEFAULT_SAMPLE_RATE,
    concatenate_chapter,
    export_audio,
    make_silence,
    sanitize_filename,
)
from quikqwen.chunker import Chunk, chunk_text
from quikqwen.manifest import (
    Manifest,
    build_manifest,
    classify,
    file_sha256,
    load_manifest,
    save_manifest,
    sweep_orphan_partials,
    text_sha256,
)
from quikqwen.normalizer import NORMALIZER_VERSION, normalize_text
from quikqwen.parsers.base import Chapter


def get_parser(file_path: Path):
    """Select parser by file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".epub":
        from quikqwen.parsers.epub import EpubParser
        return EpubParser()
    elif suffix == ".txt":
        from quikqwen.parsers.txt import TxtParser
        return TxtParser()
    else:
        raise ValueError(f"Unsupported format: {suffix}")


def filter_chapters(chapters: list[Chapter], selection: list[int] | None) -> list[Chapter]:
    """Filter chapters by 1-based index selection."""
    if selection is None:
        return chapters
    return [ch for ch in chapters if ch.index in selection]


def _build_synthesizer(args: Namespace):
    """Construct a QwenSynthesizer from CLI args.

    Lazy-imports the synthesizer so --scan and the list-* subcommands don't
    pay the torch import cost.
    """
    from quikqwen.synthesizer import QwenSynthesizer
    from quikqwen.voices import get_speaker_ref_text, resolve_voice

    if args.qwen_speaker:
        return QwenSynthesizer(
            qwen_speaker=args.qwen_speaker,
            language=args.language,
            use_gpu=args.gpu,
            speed=args.speed,
            model_id=args.model,
            instruct=args.instruct,
        )

    # Voice-cloning path (or design mode if no voice and only --instruct)
    if args.instruct and not (args.voice or args.speaker):
        return QwenSynthesizer(
            language=args.language,
            use_gpu=args.gpu,
            speed=args.speed,
            model_id=args.model,
            instruct=args.instruct,
        )

    speaker_wav = resolve_voice(
        voice_path=str(args.voice) if args.voice else None,
        speaker_id=args.speaker,
    )

    # Auto-load VCTK transcript when using --speaker
    ref_text = args.ref_text
    if ref_text is None and args.speaker and isinstance(speaker_wav, list) and speaker_wav:
        ref_text = get_speaker_ref_text(speaker_wav[0])
        if ref_text:
            print(f"Loaded VCTK transcript ({len(ref_text)} chars) for cloning reference.", file=sys.stderr)

    return QwenSynthesizer(
        speaker_wav=speaker_wav,
        ref_text=ref_text,
        language=args.language,
        use_gpu=args.gpu,
        speed=args.speed,
        model_id=args.model,
        instruct=args.instruct,
    )


@dataclass
class PendingChunk:
    """A chunk that needs to be synthesized this run."""

    chapter_index: int
    chunk_index: int
    text: str
    output_path: str  # absolute path under tmp_dir
    sha256: str


def _write_fail_sidecar(tmp_dir: Path, basename: str, message: str) -> None:
    """Persist a per-chunk failure message next to its (missing) WAV."""
    sidecar = tmp_dir / f"{basename}.fail"
    try:
        sidecar.write_text(message, encoding="utf-8")
    except OSError:
        pass  # last-resort: failure log will still pick up the in-memory copy


def _clear_fail_sidecar(tmp_dir: Path, basename: str) -> None:
    sidecar = tmp_dir / f"{basename}.fail"
    if sidecar.exists():
        try:
            sidecar.unlink()
        except OSError:
            pass


def _read_all_failures(tmp_dir: Path) -> list[tuple[str, str]]:
    """Return [(basename, message)] across the run from on-disk sidecars."""
    if not tmp_dir.exists():
        return []
    out: list[tuple[str, str]] = []
    for sidecar in sorted(tmp_dir.glob("*.wav.fail")):
        try:
            msg = sidecar.read_text(encoding="utf-8").strip()
        except OSError:
            msg = "(unreadable .fail sidecar)"
        out.append((sidecar.name.removesuffix(".fail"), msg))
    return out


def _build_pending_list(
    statuses,
    chapter_chunks_list: list[tuple[Chapter, list[Chunk]]],
    tmp_dir: Path,
    skip_failed: bool,
) -> list[PendingChunk]:
    """Materialize the pending-synthesis list from classified statuses."""
    # Index chunks by (chapter_index, chunk_index) for text lookup.
    text_by_key: dict[tuple[int, int], str] = {}
    for ch, chunks in chapter_chunks_list:
        for i, chunk in enumerate(chunks):
            text_by_key[(ch.index, i)] = chunk.text

    pending: list[PendingChunk] = []
    for status in statuses:
        if status.done:
            continue
        basename = status.entry.basename
        sidecar = tmp_dir / f"{basename}.fail"
        if skip_failed and sidecar.exists():
            continue
        if sidecar.exists():
            _clear_fail_sidecar(tmp_dir, basename)
        pending.append(
            PendingChunk(
                chapter_index=status.chapter_index,
                chunk_index=status.chunk_index,
                text=text_by_key[(status.chapter_index, status.chunk_index)],
                output_path=str(tmp_dir / basename),
                sha256=status.entry.sha256,
            )
        )
    return pending


def _run_scheduler(
    synth,
    pending: list[PendingChunk],
    *,
    tmp_dir: Path,
    initial_batch_size: int,
    total_chunks: int,
    already_done: int,
    verbose: bool,
) -> None:
    """Drive batched synthesis for one chapter's pending chunks.

    Batches never cross chapters (caller groups by chapter), so this only
    operates on a single chapter's pending list at a time. We sort by
    length to minimize padding waste within each batch.
    """
    from quikqwen.synthesizer import BatchOOMError

    batch_size = initial_batch_size
    # Length-bucket: ascending by text length.
    queue = sorted(pending, key=lambda p: len(p.text))
    completed = already_done

    while queue:
        take = min(batch_size, len(queue))
        batch = queue[:take]
        queue = queue[take:]

        texts = [p.text for p in batch]
        paths = [p.output_path for p in batch]

        if verbose:
            max_len = max(len(t) for t in texts)
            print(
                f"  [batch of {len(batch)} | max_len={max_len} | {completed}/{total_chunks} done]",
                file=sys.stderr,
            )
        batch_start = time.time()

        try:
            results = synth.synthesize_batch(texts, paths)
        except BatchOOMError as e:
            new_size = max(1, batch_size // 2)
            print(
                f"  OOM at batch size {batch_size}: {e}. "
                f"Halving to {new_size} and requeuing.",
                file=sys.stderr,
            )
            batch_size = new_size
            queue = batch + queue  # requeue to head
            continue

        elapsed = time.time() - batch_start
        for pc, result in zip(batch, results):
            if isinstance(result, Exception):
                msg = f"Chapter {pc.chapter_index}, Chunk {pc.chunk_index}: {result}"
                print(f"    FAILED: {msg}", file=sys.stderr)
                _write_fail_sidecar(tmp_dir, Path(pc.output_path).name, str(result))
            else:
                completed += 1
                _clear_fail_sidecar(tmp_dir, Path(pc.output_path).name)

        if verbose:
            print(f"    → {elapsed:.1f}s", file=sys.stderr)
        else:
            pct = completed / total_chunks * 100 if total_chunks else 100.0
            print(
                f"  {completed}/{total_chunks} chunks [{pct:.0f}%]",
                end="\r",
                file=sys.stderr,
            )


def _concatenate_chapter_from_manifest(
    chapter_entry,
    tmp_dir: Path,
    para_pause: float,
) -> tuple[np.ndarray, int] | None:
    """Build a chapter's audio from its manifest entries.

    Returns None if any chunk WAV is missing — the caller should skip the
    chapter (don't silently emit a truncated chapter).
    """
    chunk_paths: list[str] = []
    paragraph_ends: set[int] = set()
    for ck in chapter_entry.chunks:
        wav = tmp_dir / ck.basename
        if not wav.exists():
            return None
        chunk_paths.append(str(wav))
        if ck.is_paragraph_end:
            paragraph_ends.add(len(chunk_paths) - 1)
    if not chunk_paths:
        return None
    return concatenate_chapter(chunk_paths, paragraph_ends, para_pause=para_pause)


def _ref_identity(synth) -> tuple[str | None, str | None]:
    """Hash the reference audio file and ref text for manifest invalidation."""
    ref_audio_sha = None
    if getattr(synth, "_ref_audio", None):
        try:
            ref_audio_sha = file_sha256(synth._ref_audio)
        except OSError:
            ref_audio_sha = None
    ref_text_sha = None
    if synth.ref_text:
        ref_text_sha = text_sha256(synth.ref_text)
    return ref_audio_sha, ref_text_sha


def run_pipeline(args: Namespace) -> None:
    """Main pipeline entry point."""
    start_time = time.time()

    # Parse ebook
    parser = get_parser(args.input)
    print(f"Parsing {args.input}...", file=sys.stderr)
    chapters = parser.parse(str(args.input))

    if not chapters:
        print("No chapters found in the ebook.", file=sys.stderr)
        sys.exit(1)

    # Scan mode — print chapters and exit
    if args.scan:
        print(f"\nFound {len(chapters)} chapter(s):\n")
        for ch in chapters:
            preview = ch.text[:80].replace("\n", " ")
            print(f"  {ch.index:3d}. {ch.title}")
            print(f"       {preview}...")
            print(f"       ({len(ch.text)} characters)\n")
        return

    # Filter chapters
    chapters = filter_chapters(chapters, args.chapters)
    if not chapters:
        print("No chapters match the selection.", file=sys.stderr)
        sys.exit(1)

    print(f"Processing {len(chapters)} chapter(s)...", file=sys.stderr)

    # Set up output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / ".tmp"
    tmp_dir.mkdir(exist_ok=True)
    manifest_path = tmp_dir / "manifest.json"

    # Initialize synthesizer
    synth = _build_synthesizer(args)

    # Pre-chunk every selected chapter — this is what gets manifested.
    chapter_chunks_list: list[tuple[Chapter, list[Chunk]]] = []
    total_chunks = 0
    for ch in chapters:
        normalized = normalize_text(ch.text)
        chunks = chunk_text(normalized, max_len=args.chunk_size, language=args.language)
        chapter_chunks_list.append((ch, chunks))
        total_chunks += len(chunks)

    print(f"Total chunks: {total_chunks}", file=sys.stderr)

    # Build the current run's manifest.
    ref_audio_sha, ref_text_sha = _ref_identity(synth)
    current_manifest: Manifest = build_manifest(
        input_path=args.input,
        chapter_chunks=chapter_chunks_list,
        chunk_size=args.chunk_size,
        language=args.language,
        normalizer_version=NORMALIZER_VERSION,
        model_id=synth._model_id,
        mode=synth._mode,
        ref_audio_sha256=ref_audio_sha,
        ref_text_sha256=ref_text_sha,
        speaker=synth.qwen_speaker,
        instruct=synth.instruct,
    )

    # Decide what to keep vs resynthesize.
    if args.resume:
        sweep_orphan_partials(tmp_dir)
        prior = load_manifest(manifest_path)
        statuses, stale = classify(prior, current_manifest, tmp_dir)
        for path in stale:
            try:
                path.unlink()
            except OSError:
                pass
        done_count = sum(1 for s in statuses if s.done)
        pending = _build_pending_list(
            statuses, chapter_chunks_list, tmp_dir, skip_failed=args.skip_failed
        )
        print(
            f"Resume: {done_count} cached, {len(pending)} to synthesize"
            + (f", {len(stale)} stale wav(s) removed" if stale else ""),
            file=sys.stderr,
        )
    else:
        # Fresh run: nuke any prior temp content.
        for p in tmp_dir.iterdir():
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass
        statuses, _ = classify(None, current_manifest, tmp_dir)
        pending = _build_pending_list(
            statuses, chapter_chunks_list, tmp_dir, skip_failed=False
        )

    # Write the current manifest BEFORE synthesis so a crash mid-run still
    # leaves enough state for the next --resume.
    save_manifest(current_manifest, manifest_path)

    # Schedule pending chunks per chapter (batches never cross chapters).
    pending_by_chapter: dict[int, list[PendingChunk]] = {}
    for p in pending:
        pending_by_chapter.setdefault(p.chapter_index, []).append(p)

    already_done = total_chunks - len(pending)

    all_chapter_audio: list[np.ndarray] = []
    full_sample_rate: int | None = None
    skipped_chapters: list[int] = []

    for ch_entry in current_manifest.chapters:
        ch_idx = ch_entry.index
        title = ch_entry.title
        ch_pending = pending_by_chapter.get(ch_idx, [])

        print(f"\nChapter {ch_idx}: {title}", file=sys.stderr)
        if ch_pending:
            _run_scheduler(
                synth,
                ch_pending,
                tmp_dir=tmp_dir,
                initial_batch_size=args.batch_size,
                total_chunks=total_chunks,
                already_done=already_done,
                verbose=args.verbose,
            )
            already_done += sum(1 for p in ch_pending if Path(p.output_path).exists())
        else:
            print("  (all chunks cached)", file=sys.stderr)
        print(file=sys.stderr)

        result = _concatenate_chapter_from_manifest(ch_entry, tmp_dir, args.pause)
        if result is None:
            print(
                f"  Chapter {ch_idx} has missing chunks; skipping export.",
                file=sys.stderr,
            )
            skipped_chapters.append(ch_idx)
            continue
        chapter_audio, sample_rate = result
        if full_sample_rate is None:
            full_sample_rate = sample_rate

        if args.per_chapter:
            safe_title = sanitize_filename(title)
            filename = f"{ch_idx:02d}_{safe_title}.{args.format}"
            out_path = str(output_dir / filename)
            export_audio(chapter_audio, sample_rate, out_path, fmt=args.format)
            print(f"  Exported: {out_path}", file=sys.stderr)
        else:
            all_chapter_audio.append(chapter_audio)

    # Export full audiobook
    if not args.per_chapter and all_chapter_audio:
        sr = full_sample_rate or DEFAULT_SAMPLE_RATE
        chapter_silence = make_silence(args.chapter_pause, sr)

        combined_segments = []
        for i, audio in enumerate(all_chapter_audio):
            combined_segments.append(audio)
            if i < len(all_chapter_audio) - 1:
                combined_segments.append(chapter_silence)

        full_audio = np.concatenate(combined_segments)
        stem = args.input.stem
        out_path = str(output_dir / f"{stem}.{args.format}")
        export_audio(full_audio, sr, out_path, fmt=args.format)
        print(f"\nExported: {out_path}", file=sys.stderr)

    # Aggregate failures from sidecars
    failures = _read_all_failures(tmp_dir)
    if failures or skipped_chapters:
        failures_path = output_dir / ".failures.log"
        with open(failures_path, "w", encoding="utf-8") as fh:
            for basename, msg in failures:
                fh.write(f"{basename}: {msg}\n")
            for idx in skipped_chapters:
                fh.write(f"chapter {idx}: missing chunks, not exported\n")
        print(
            f"\n{len(failures)} chunk failure(s)"
            + (f", {len(skipped_chapters)} chapter(s) skipped" if skipped_chapters else "")
            + f". See {failures_path}",
            file=sys.stderr,
        )

    # Clean up temp files only on a fresh, fully-successful run.
    if not args.resume and not failures and not skipped_chapters:
        for f in tmp_dir.iterdir():
            try:
                f.unlink()
            except OSError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    print(f"\nDone in {minutes}m {seconds}s.", file=sys.stderr)

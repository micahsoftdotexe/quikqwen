"""Pipeline orchestrator — ties parsing, normalizing, chunking, synthesis, and audio together."""

import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

from quikqwen.audio import (
    DEFAULT_SAMPLE_RATE,
    concatenate_chapter,
    export_audio,
    make_silence,
    sanitize_filename,
)
from quikqwen.chunker import chunk_text
from quikqwen.normalizer import normalize_text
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

    # Initialize synthesizer
    synth = _build_synthesizer(args)

    # Failure log
    failures_path = output_dir / ".failures.log"
    failures = []

    # Process chapters
    all_chapter_audio: list[np.ndarray] = []
    full_sample_rate: int | None = None
    total_chunks = 0
    completed_chunks = 0

    # Pre-count total chunks for progress
    chapter_chunks_list = []
    for ch in chapters:
        normalized = normalize_text(ch.text)
        chunks = chunk_text(normalized, max_len=args.chunk_size, language=args.language)
        chapter_chunks_list.append((ch, chunks))
        total_chunks += len(chunks)

    print(f"Total chunks to synthesize: {total_chunks}", file=sys.stderr)

    for ch, chunks in chapter_chunks_list:
        print(f"\nChapter {ch.index}: {ch.title}", file=sys.stderr)

        chunk_paths = []
        paragraph_ends = set()

        for i, chunk in enumerate(chunks):
            completed_chunks += 1
            chunk_path = str(tmp_dir / f"ch{ch.index:03d}_chunk{i:05d}.wav")

            # Resume support
            if args.resume and Path(chunk_path).exists():
                chunk_paths.append(chunk_path)
                if chunk.is_paragraph_end:
                    paragraph_ends.add(i)
                continue

            pct = completed_chunks / total_chunks * 100
            chunk_start: float | None = None
            if args.verbose:
                preview = chunk.text[:80].replace("\n", " ")
                suffix = "…" if len(chunk.text) > 80 else ""
                print(
                    f"  [chunk {i + 1}/{len(chunks)} | {pct:.0f}% total] {preview}{suffix}",
                    file=sys.stderr,
                )
                chunk_start = time.time()
            else:
                print(
                    f"  Chunk {i + 1}/{len(chunks)} [{pct:.0f}% overall]",
                    end="\r",
                    file=sys.stderr,
                )

            try:
                _, _ = synth.synthesize_chunk(chunk.text, chunk_path)
                chunk_paths.append(chunk_path)
            except RuntimeError as e:
                msg = f"Chapter {ch.index}, Chunk {i}: {e}"
                failures.append(msg)
                print(f"\n  FAILED: {msg}", file=sys.stderr)
                continue

            if args.verbose and chunk_start is not None:
                elapsed = time.time() - chunk_start
                rate = len(chunk.text) / elapsed if elapsed > 0 else 0.0
                print(
                    f"      → {elapsed:.1f}s ({len(chunk.text)} chars, {rate:.1f} chars/s)",
                    file=sys.stderr,
                )

            if chunk.is_paragraph_end:
                paragraph_ends.add(i)

        print(file=sys.stderr)

        if not chunk_paths:
            print(f"  No audio generated for chapter {ch.index}", file=sys.stderr)
            continue

        chapter_audio, sample_rate = concatenate_chapter(
            chunk_paths, paragraph_ends, para_pause=args.pause
        )
        if full_sample_rate is None:
            full_sample_rate = sample_rate

        if args.per_chapter:
            safe_title = sanitize_filename(ch.title)
            filename = f"{ch.index:02d}_{safe_title}.{args.format}"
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

    # Clean up temp files
    if not args.resume:
        for f in tmp_dir.iterdir():
            f.unlink()
        tmp_dir.rmdir()

    # Write failures log
    if failures:
        with open(failures_path, "w") as f:
            f.write("\n".join(failures) + "\n")
        print(f"\n{len(failures)} chunk(s) failed. See {failures_path}", file=sys.stderr)

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    print(f"\nDone in {minutes}m {seconds}s.", file=sys.stderr)

"""Command-line interface for quikqwen."""

import argparse
import os
import sys
from pathlib import Path


def _default_batch_size() -> int:
    raw = os.environ.get("QUIKQWEN_BATCH")
    if raw is None:
        return 8
    try:
        n = int(raw)
        return n if n >= 1 else 8
    except ValueError:
        return 8


def parse_chapters(value: str) -> list[int]:
    """Parse chapter selection string into a list of chapter indices (1-based).

    Supports: "3", "1-5", "1,3,7", "1-3,7,10-12"
    """
    chapters = []
    for part in value.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            chapters.extend(range(int(start), int(end) + 1))
        else:
            chapters.append(int(part))
    return sorted(set(chapters))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quikqwen",
        description="Convert ebooks to audiobooks using Qwen 3 TTS voice cloning (CUDA + ROCm).",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- convert subcommand ---
    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert an ebook to an audiobook",
    )
    convert_parser.add_argument(
        "input",
        type=Path,
        help="Path to ebook file (.epub, .txt)",
    )
    convert_parser.add_argument(
        "--voice", "-v",
        type=Path,
        default=None,
        help="Path to a custom voice reference WAV/FLAC file (3+ seconds). "
             "If omitted, uses a VCTK speaker (see --speaker).",
    )
    convert_parser.add_argument(
        "--ref-text",
        default=None,
        help="Transcript of --voice. Improves cloning quality. "
             "Auto-loaded for --speaker. Omit to use x_vector_only_mode (lower quality).",
    )
    convert_parser.add_argument(
        "--speaker", "-s",
        default=None,
        help="VCTK speaker ID to use as voice cloning reference (e.g. p225, p260). "
             "Run 'quikqwen list-voices' to see available speakers. "
             "Ignored if --voice is provided.",
    )
    convert_parser.add_argument(
        "--qwen-speaker",
        default=None,
        help="Use a Qwen built-in CustomVoice preset (e.g. Aiden, Ryan). "
             "Run 'quikqwen list-qwen-speakers'. Mutex with --voice/--speaker. "
             "Recommended workaround for AMD voice-cloning hangs (#93).",
    )
    convert_parser.add_argument(
        "--model",
        default=None,
        help="Qwen3-TTS model alias or full HF id. "
             "Run 'quikqwen list-models'. Default: auto-pick by mode.",
    )
    convert_parser.add_argument(
        "--instruct",
        default=None,
        help="Natural-language style instruction passed to Qwen "
             "(e.g. 'Speak warmly and slowly').",
    )
    convert_parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("./output"),
        help="Output directory (default: ./output/)",
    )
    convert_parser.add_argument(
        "--language", "-l",
        default="en",
        help="Language code (default: en). "
             "Supported by Qwen3-TTS: en, zh, ja, ko, de, fr, ru, pt, es, it, auto.",
    )
    convert_parser.add_argument(
        "--chapters",
        type=parse_chapters,
        default=None,
        help="Chapter selection, e.g. '1-5', '3', '1,3,7' (default: all)",
    )
    convert_parser.add_argument(
        "--format", "-f",
        choices=["wav", "mp3"],
        default="wav",
        help="Output audio format (default: wav)",
    )
    convert_parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier (default: 1.0). "
             "Only honored on CustomVoice mode (translated into an instruction); "
             "ignored on Base/VoiceDesign models.",
    )
    convert_parser.add_argument(
        "--pause",
        type=float,
        default=0.75,
        help="Silence between paragraphs in seconds (default: 0.75)",
    )
    convert_parser.add_argument(
        "--chapter-pause",
        type=float,
        default=2.0,
        help="Silence between chapters in seconds (default: 2.0)",
    )
    convert_parser.add_argument(
        "--chunk-size",
        type=int,
        default=250,
        help="Max characters per Qwen inference call (default: 250)",
    )
    convert_parser.add_argument(
        "--per-chapter",
        action="store_true",
        help="Output one file per chapter instead of a single file",
    )
    convert_parser.add_argument(
        "--scan",
        action="store_true",
        help="Print chapter list and exit (dry run)",
    )
    convert_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last completed chunk (skip re-synthesis)",
    )
    convert_parser.add_argument(
        "--batch-size",
        type=int,
        default=_default_batch_size(),
        help="Chunks per GPU call (default: 8, or $QUIKQWEN_BATCH). "
             "On OOM the run sticky-halves down to 1. "
             "Raise on big VRAM, lower on 8 GB cards with the 1.7B model.",
    )
    convert_parser.add_argument(
        "--skip-failed",
        action="store_true",
        help="On --resume, skip chunks that previously failed (have a .fail "
             "sidecar). Default: retry them, matching pre-batching behavior.",
    )
    convert_parser.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="Force GPU usage (default: auto-detect CUDA/ROCm)",
    )
    convert_parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="Print each chunk's text preview and synthesis time. "
             "Useful for debugging slowdowns and seeing exactly what's being synthesized.",
    )

    # --- download-voices subcommand ---
    subparsers.add_parser(
        "download-voices",
        help="Download the VCTK voice dataset (~11 GB, audio + transcripts)",
    )

    # --- list-voices subcommand ---
    subparsers.add_parser(
        "list-voices",
        help="List available VCTK speakers",
    )

    # --- list-qwen-speakers subcommand ---
    subparsers.add_parser(
        "list-qwen-speakers",
        help="List Qwen3-TTS built-in CustomVoice presets",
    )

    # --- list-models subcommand ---
    subparsers.add_parser(
        "list-models",
        help="List Qwen3-TTS model variants and their aliases",
    )

    return parser


def _validate_convert_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}")

    suffix = args.input.suffix.lower()
    if suffix not in (".epub", ".txt"):
        parser.error(f"Unsupported file format: {suffix}. Supported: .epub, .txt")

    voice_modes = sum(
        1 for x in (args.voice, args.speaker, args.qwen_speaker) if x
    )
    if voice_modes > 1:
        parser.error(
            "--voice, --speaker, and --qwen-speaker are mutually exclusive. "
            "Pick one."
        )

    if args.qwen_speaker:
        from quikqwen.voices import QWEN_PRESET_NAMES
        if args.qwen_speaker not in QWEN_PRESET_NAMES:
            valid = ", ".join(sorted(QWEN_PRESET_NAMES))
            parser.error(
                f"Unknown Qwen preset '{args.qwen_speaker}'. Valid: {valid}"
            )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "download-voices":
        from quikqwen.voices import download_vctk
        download_vctk()
        return

    if args.command == "list-voices":
        from quikqwen.voices import list_voices
        list_voices()
        return

    if args.command == "list-qwen-speakers":
        from quikqwen.voices import list_qwen_speakers
        list_qwen_speakers()
        return

    if args.command == "list-models":
        from quikqwen.synthesizer import list_models
        list_models()
        return

    if args.command == "convert":
        _validate_convert_args(parser, args)
        from quikqwen.pipeline import run_pipeline
        run_pipeline(args)

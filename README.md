# quikqwen

Convert ebooks to audiobooks using Qwen 3 TTS voice cloning. Runs locally on CUDA (NVIDIA) or ROCm (AMD) GPUs.

## Setup

```bash
# Clone and enter the project
cd quikqwen

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install PyTorch (pick one)
pip install torch                                                    # CPU only (very slow)
pip install torch --index-url https://download.pytorch.org/whl/cu124 # CUDA 12.4 (NVIDIA)
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4 # ROCm 6.4 (AMD)

# Install quikqwen
pip install -e .

# Install ffmpeg (required for MP3 export)
# Arch:   sudo pacman -S ffmpeg
# Ubuntu: sudo apt install ffmpeg
# macOS:  brew install ffmpeg
```

The Qwen3-TTS checkpoint (~1.2 GB for the default `0.6B-Base` model in bf16) downloads automatically into `~/.cache/huggingface/hub/` on first use. Override the cache location with `HF_HOME`.

## Voices

quikqwen has three ways to pick a voice:

1. **VCTK speaker** (default) — 110 English speakers, voice cloning from a sample WAV. Requires the VCTK download.
2. **Custom voice file** — clone any voice from your own WAV/FLAC reference (3+ seconds, 5–15s ideal).
3. **Qwen built-in preset** — 9 voices baked into the `CustomVoice` model. No download required, **and** the recommended workaround for AMD voice-cloning issues (see below).

```bash
quikqwen download-voices       # ~11 GB VCTK corpus
quikqwen list-voices           # all 110 VCTK speakers
quikqwen list-qwen-speakers    # 9 Qwen presets
quikqwen list-models           # Qwen3-TTS variants and aliases
```

## Usage

```bash
# Convert an EPUB using the default VCTK speaker (p273)
quikqwen convert book.epub

# Pick a specific VCTK speaker
quikqwen convert book.epub --speaker p225

# Use your own voice file for cloning (with optional transcript for higher quality)
quikqwen convert book.epub --voice my_voice.wav --ref-text "what's said in my_voice.wav"

# Use a Qwen built-in preset (no VCTK needed, works on AMD)
quikqwen convert book.epub --qwen-speaker Aiden

# Preview chapters without converting
quikqwen convert book.epub --scan

# French, chapters 1-5, MP3 output
quikqwen convert book.epub --speaker p225 -l fr --chapters 1-5 -f mp3

# One file per chapter, resumable
quikqwen convert book.epub --per-chapter --resume

# Force GPU
quikqwen convert book.epub --gpu

# Switch to the larger 1.7B Base model for higher quality cloning
quikqwen convert book.epub --model 1.7b-base --voice my_voice.wav
```

### Options

| Option | Default | Description |
|---|---|---|
| `--voice`, `-v` | VCTK | Custom voice WAV/FLAC for cloning (3+ seconds) |
| `--ref-text` | auto | Transcript of `--voice` for higher quality (auto-loaded for `--speaker`) |
| `--speaker`, `-s` | p273 | VCTK speaker ID (e.g. p225, p260) |
| `--qwen-speaker` | — | Qwen built-in preset (e.g. Aiden, Ryan) — mutex with --voice/--speaker |
| `--model` | auto | Model alias (e.g. `0.6b-base`) or full HF id |
| `--instruct` | — | Natural-language style instruction passed to Qwen |
| `--output-dir`, `-o` | `./output/` | Output directory |
| `--language`, `-l` | `en` | Language code |
| `--chapters` | all | Chapter selection (`1-5`, `3`, `1,3,7`) |
| `--format`, `-f` | `wav` | Output format: `wav` or `mp3` |
| `--speed` | `1.0` | Speech speed (only honored on CustomVoice via instruction) |
| `--pause` | `0.75` | Silence between paragraphs (seconds) |
| `--chapter-pause` | `2.0` | Silence between chapters (seconds) |
| `--chunk-size` | `250` | Max characters per inference call |
| `--batch-size` | `8` | Chunks per GPU call (auto sticky-halves on OOM; env `QUIKQWEN_BATCH`) |
| `--per-chapter` | off | Output one file per chapter |
| `--scan` | off | Print chapter list and exit |
| `--resume` | off | Skip already-synthesized chunks (manifest-based) |
| `--skip-failed` | off | On `--resume`, skip chunks that previously failed instead of retrying |
| `--gpu` | auto | Force GPU usage |

### Resume semantics

`--resume` keeps a `.tmp/manifest.json` alongside the per-chunk WAVs. On re-run, a chunk is reused only if its WAV exists *and* its text hash + run identity (model, mode, ref audio, ref text, language, normalizer version) match the prior run. Anything else and the chunk is resynthesized; stale WAVs are deleted. WAVs are written atomically (`.partial` → fsync → rename), so an interrupted run never leaves a truncated chunk. Per-chunk failures are recorded as `.fail` sidecars; on resume they are retried by default, or skipped with `--skip-failed`.

### Environment variables (power-user knobs)

| Variable | Default | Values |
|---|---|---|
| `QUIKQWEN_DTYPE` | `bf16` (GPU) / `fp32` (CPU) | `bf16` / `fp16` / `fp32` |
| `QUIKQWEN_ATTN` | `sdpa` | `sdpa` / `flash_attention_2` / `eager` |
| `HF_HOME` | `~/.cache/huggingface` | Override Hugging Face cache location |

### Supported languages

Qwen3-TTS supports 10 languages:

`en` (English), `zh` (Chinese), `ja` (Japanese), `ko` (Korean), `de` (German), `fr` (French), `ru` (Russian), `pt` (Portuguese), `es` (Spanish), `it` (Italian). Pass `auto` to let Qwen detect from the input text.

### Supported formats

- **EPUB** — chapters extracted automatically
- **TXT** — splits on "Chapter N" headings, or treats the whole file as one chapter
- **PDF** — not supported; convert to EPUB with [Calibre](https://calibre-ebook.com/) first

## AMD GPU notes

quikqwen supports AMD GPUs via PyTorch's ROCm build. The default `--attn sdpa` uses PyTorch's built-in flash-attention (since PyTorch 2.3+ ROCm) — no need to compile `flash-attn` from the AMD fork.

### Known bug: voice cloning may hang on AMD (Qwen3-TTS #93)

Voice cloning via the `*-Base` models has been reported to hang silently in the speaker encoder on at least some AMD GPUs (RX 7800 XT confirmed; likely affects other RDNA3 cards). The model loads into VRAM, then the synthesis call never returns.

quikqwen wraps each chunk in a watchdog timer and will raise `synthesis stalled` after ~60–135 s. **Workaround: switch to a Qwen preset, which uses the `*-CustomVoice` model and works correctly on AMD on the same hardware:**

```bash
quikqwen convert book.epub --qwen-speaker Aiden
```

Run `quikqwen list-qwen-speakers` to see all 9 presets. Track the upstream fix at <https://github.com/QwenLM/Qwen3-TTS/issues/93>.

### Recommended ROCm environment variables

Especially useful on integrated GPUs (e.g. Strix Halo / gfx1151) — set these before running quikqwen:

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0   # match your GPU's gfx target
export GPU_MAX_ALLOC_PERCENT=100
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
```

## Performance

Qwen3-TTS-12Hz-0.6B-Base runs ~250-character chunks in well under a second on a modern GPU. A full-length book takes roughly 30 minutes – 2 hours on GPU depending on length and hardware. CPU inference works but is significantly slower; not recommended for full books.

Use `--resume` for long books so you can stop and restart without losing progress.

## Attribution

- Default voices via the [CSTR VCTK Corpus](https://datashare.ed.ac.uk/handle/10283/3443), University of Edinburgh, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Qwen3-TTS open-weight models © Qwen team, Alibaba Cloud, released under Apache 2.0.

## License

Apache-2.0 — see `LICENSE`.

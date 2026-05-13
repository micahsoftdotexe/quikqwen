"""Qwen 3 TTS synthesis wrapper.

Wraps the official ``qwen_tts.Qwen3TTSModel`` with a single
``synthesize_chunk(text, path)`` interface so the audiobook pipeline doesn't
need to know which generation method (clone / custom / design) is in play.
"""

import concurrent.futures
import os
import sys
import time
from pathlib import Path

import soundfile as sf

from quikqwen.device import select_attn_impl, select_device


class BatchOOMError(RuntimeError):
    """Raised when a batched generation OOMs. Caller is expected to halve
    the batch size and requeue the failing batch."""


def atomic_write_wav(wav, sample_rate: int, output_path: str) -> None:
    """Write a WAV via .partial → fsync → os.replace so an interrupted run
    never leaves a truncated file at output_path."""
    tmp = f"{output_path}.partial"
    sf.write(tmp, wav, sample_rate)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, output_path)


# Friendly aliases → HF ids. Users can also pass a full HF id directly to --model.
MODELS: dict[str, str] = {
    "0.6b-base":         "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "1.7b-base":         "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "0.6b-customvoice":  "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "1.7b-customvoice":  "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "1.7b-voicedesign":  "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
}

# Default model id for each mode.
DEFAULT_MODEL_BY_MODE: dict[str, str] = {
    "clone":  MODELS["0.6b-base"],
    "custom": MODELS["0.6b-customvoice"],
    "design": MODELS["1.7b-voicedesign"],
}

# ISO 639-1 → Qwen-friendly language string. Auto is also accepted.
LANGUAGE_MAP: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
    "auto": "Auto",
}


def list_models() -> None:
    """Print the supported Qwen3-TTS variants."""
    rows = [
        ("0.6b-base",         "0.6B", "clone",  "Default for cloning — fastest"),
        ("1.7b-base",         "1.7B", "clone",  "Higher quality cloning"),
        ("0.6b-customvoice",  "0.6B", "preset", "Default for preset speakers"),
        ("1.7b-customvoice",  "1.7B", "preset", "Higher quality presets"),
        ("1.7b-voicedesign",  "1.7B", "design", "Description-based voice via --instruct"),
    ]
    print("Qwen3-TTS model variants:\n")
    print(f"  {'Alias':<20}  {'Size':<5}  {'Mode':<7}  Notes")
    print(f"  {'-' * 20}  {'-' * 5}  {'-' * 7}  {'-' * 32}")
    for alias, size, mode, notes in rows:
        hf_id = MODELS[alias]
        print(f"  {alias:<20}  {size:<5}  {mode:<7}  {notes}")
        print(f"  {'':<20}  {'':<5}  {'':<7}  → {hf_id}")
    print("\n--model accepts an alias above OR a full HF id (e.g. Qwen/...).")


def resolve_model_id(model_arg: str | None, mode: str) -> str:
    """Map --model arg (alias / full id / None) to a concrete HF id."""
    if model_arg is None:
        return DEFAULT_MODEL_BY_MODE[mode]
    if model_arg in MODELS:
        return MODELS[model_arg]
    return model_arg  # assume full HF id; let from_pretrained validate


def mode_for_model_id(model_id: str) -> str:
    """Infer mode (clone / custom / design) from a model id."""
    lid = model_id.lower()
    if "voicedesign" in lid:
        return "design"
    if "customvoice" in lid:
        return "custom"
    return "clone"  # *-Base or unknown → cloning path


def resolve_language(code: str) -> str:
    """Map an ISO code to Qwen's full language name. Errors on unknown codes."""
    key = code.lower()
    if key not in LANGUAGE_MAP:
        supported = ", ".join(sorted(c for c in LANGUAGE_MAP if c != "auto"))
        raise ValueError(
            f"Language '{code}' is not supported by Qwen3-TTS. "
            f"Supported codes: {supported} (or 'auto')."
        )
    return LANGUAGE_MAP[key]


class QwenSynthesizer:

    def __init__(
        self,
        *,
        speaker_wav: str | list[str] | None = None,
        ref_text: str | None = None,
        qwen_speaker: str | None = None,
        language: str = "en",
        use_gpu: bool = False,
        speed: float = 1.0,
        model_id: str | None = None,
        dtype: str | None = None,
        attn_impl: str | None = None,
        instruct: str | None = None,
    ):
        # Resolve mode from explicit model, falling back to flag inspection.
        if model_id is not None:
            resolved_id = resolve_model_id(model_id, mode="clone")  # 'clone' is a placeholder; mode is re-derived
            mode = mode_for_model_id(resolved_id)
        else:
            mode = self._infer_mode(speaker_wav, qwen_speaker, instruct)
            resolved_id = DEFAULT_MODEL_BY_MODE[mode]

        self._mode = mode
        self._model_id = resolved_id
        self.language = resolve_language(language)
        self.speed = speed
        self.speaker_wav = speaker_wav
        self.ref_text = ref_text
        self.qwen_speaker = qwen_speaker
        self.instruct = instruct

        self._validate_mode_inputs()

        ref_audio = self._pick_ref_audio() if mode == "clone" else None
        self._ref_audio = ref_audio

        device, torch_dtype, backend = select_device(force_gpu=use_gpu, dtype_override=dtype)
        attn = attn_impl or select_attn_impl()

        print(
            f"Loading {resolved_id} on {backend} (dtype={torch_dtype}, attn={attn})…",
            file=sys.stderr,
        )

        from qwen_tts import Qwen3TTSModel

        self._model = Qwen3TTSModel.from_pretrained(
            resolved_id,
            device_map=device,
            dtype=torch_dtype,
            attn_implementation=attn,
        )
        print("Model loaded.", file=sys.stderr)
        self._print_voice_summary()

    @staticmethod
    def _preview(text: str, n: int = 60) -> str:
        snippet = text[:n].replace("\n", " ")
        return f'"{snippet}{"…" if len(text) > n else ""}"'

    def _print_voice_summary(self) -> None:
        if self._mode == "clone":
            print(f"Mode: clone | language: {self.language} | ref_audio: {self._ref_audio}", file=sys.stderr)
            if self.ref_text:
                print(
                    f"       ref_text: {self._preview(self.ref_text)} ({len(self.ref_text)} chars)",
                    file=sys.stderr,
                )
            else:
                print("       ref_text: (none — using x_vector_only_mode, lower quality)", file=sys.stderr)
        elif self._mode == "custom":
            print(f"Mode: custom | language: {self.language} | speaker: {self.qwen_speaker}", file=sys.stderr)
            composed = self._build_instruct()
            if composed:
                print(f"       instruct: {self._preview(composed)}", file=sys.stderr)
        else:  # design
            print(f"Mode: design | language: {self.language}", file=sys.stderr)
            print(f"       instruct: {self._preview(self.instruct or '')}", file=sys.stderr)

    @staticmethod
    def _infer_mode(speaker_wav, qwen_speaker, instruct) -> str:
        if qwen_speaker:
            return "custom"
        if speaker_wav:
            return "clone"
        if instruct:
            return "design"
        raise ValueError(
            "Could not infer synthesis mode. Provide one of:\n"
            "  --voice / --speaker  (voice cloning)\n"
            "  --qwen-speaker NAME   (preset CustomVoice)\n"
            "  --instruct \"…\"       (description-based VoiceDesign)"
        )

    def _validate_mode_inputs(self) -> None:
        if self._mode == "clone" and not self.speaker_wav:
            raise ValueError(
                f"Model {self._model_id} requires a reference voice. "
                "Pass --voice or --speaker."
            )
        if self._mode == "custom" and not self.qwen_speaker:
            raise ValueError(
                f"Model {self._model_id} requires a preset speaker. "
                "Pass --qwen-speaker (run 'quikqwen list-qwen-speakers')."
            )
        if self._mode == "design" and not self.instruct:
            raise ValueError(
                f"Model {self._model_id} requires a voice description. "
                "Pass --instruct \"deep male voice with British accent\"."
            )

    def _pick_ref_audio(self) -> str:
        """Pick a single reference audio file from speaker_wav.

        VCTK provides a list of mic1 samples; Qwen takes one. Prefer the
        longest sample ≥ 5s; fall back to the longest available.
        """
        paths = self.speaker_wav if isinstance(self.speaker_wav, list) else [self.speaker_wav]
        if not paths:
            raise ValueError("No reference audio provided.")

        best = None
        best_len = -1.0
        long_enough: list[tuple[str, float]] = []

        for p in paths:
            path = Path(p)
            if not path.exists():
                raise FileNotFoundError(f"Reference audio not found: {p}")
            try:
                info = sf.info(str(path))
            except Exception as e:
                raise ValueError(f"Cannot read reference audio {path}: {e}") from e
            duration = info.frames / info.samplerate
            if duration > best_len:
                best, best_len = str(path), duration
            if duration >= 5.0:
                long_enough.append((str(path), duration))

        if best_len < 3.0:
            print(
                f"Warning: reference audio is only {best_len:.1f}s. "
                "Qwen3-TTS works best with 3+ seconds (5–15s ideal).",
                file=sys.stderr,
            )

        if long_enough:
            return max(long_enough, key=lambda x: x[1])[0]
        return best  # type: ignore[return-value]

    def _build_instruct(self) -> str | None:
        """Compose the natural-language style instruction.

        Lets the user's --instruct take precedence; appends a speed nudge for
        CustomVoice mode (speed has no direct knob in Qwen).
        """
        parts: list[str] = []
        if self._mode == "custom" and self.speed != 1.0:
            if self.speed > 1.0:
                parts.append("Speak faster.")
            else:
                parts.append("Speak slower.")
        if self.instruct:
            parts.append(self.instruct)
        return " ".join(parts) if parts else None

    def _generate(self, text: str):
        """Single generation call — no retry, no timeout. Returns (wavs, sr)."""
        return self._generate_batch([text])

    def _generate_batch(self, texts: list[str]):
        """Batched generation call. Returns (wavs_list, sr).

        The Qwen3-TTS wrapper accepts `Union[str, List[str]]` for `text` on
        all three generate_* methods; internally model.generate() pads and
        masks the batch.
        """
        if self._mode == "clone":
            return self._model.generate_voice_clone(
                text=texts,
                language=self.language,
                ref_audio=self._ref_audio,
                ref_text=self.ref_text or None,
                x_vector_only_mode=(self.ref_text is None),
            )
        if self._mode == "custom":
            return self._model.generate_custom_voice(
                text=texts,
                language=self.language,
                speaker=self.qwen_speaker,
                instruct=self._build_instruct(),
            )
        # design mode
        return self._model.generate_voice_design(
            text=texts,
            language=self.language,
            instruct=self._build_instruct(),
        )

    def synthesize_chunk(
        self,
        text: str,
        output_path: str,
        max_retries: int = 3,
    ) -> tuple[str, int]:
        """Synthesize one chunk to a WAV file.

        Returns ``(output_path, sample_rate)`` on success. Raises
        ``RuntimeError`` after ``max_retries`` exhausted, with a hint about
        the AMD hang workaround.
        """
        import torch

        timeout = max(60.0, len(text) * 0.3)
        last_error = "unknown error"

        for attempt in range(max_retries):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(self._generate, text)
                    wavs, sr = future.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                last_error = (
                    f"synthesis stalled (>{timeout:.0f}s) — if you're on AMD/ROCm, "
                    "voice cloning may be hitting QwenLM/Qwen3-TTS#93. "
                    "Try --qwen-speaker Aiden (or another preset)."
                )
                time.sleep(2 ** attempt)
                continue
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                last_error = "CUDA out of memory"
                time.sleep(2 ** attempt)
                continue
            except Exception as e:  # noqa: BLE001
                last_error = str(e)
                time.sleep(2 ** attempt)
                continue

            atomic_write_wav(wavs[0], int(sr), output_path)
            return output_path, int(sr)

        raise RuntimeError(
            f"Failed to synthesize chunk after {max_retries} attempts: {last_error}"
        )

    def synthesize_batch(
        self,
        texts: list[str],
        output_paths: list[str],
        max_retries: int = 3,
    ) -> list[tuple[str, int] | RuntimeError]:
        """Synthesize B chunks in a single GPU call.

        On success, writes each WAV atomically and returns a list of
        ``(path, sample_rate)`` tuples in input order.

        On OOM, raises ``BatchOOMError`` — the caller is expected to halve
        the batch size and requeue these chunks.

        On any other batch failure (timeout, exception), demotes the entire
        batch to per-chunk ``synthesize_chunk`` calls. The returned list then
        mixes ``(path, sr)`` on per-chunk success and ``RuntimeError`` on
        per-chunk failure.
        """
        import torch

        if len(texts) != len(output_paths):
            raise ValueError("texts and output_paths must have equal length")
        if not texts:
            return []

        max_len = max(len(t) for t in texts)
        timeout = max(60.0, max_len * 0.6)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self._generate_batch, texts)
                wavs, sr = future.result(timeout=timeout)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise BatchOOMError(str(e)) from e
        except concurrent.futures.TimeoutError:
            return self._demote_batch(
                texts,
                output_paths,
                reason=(
                    f"batch synthesis stalled (>{timeout:.0f}s) — if you're on AMD/ROCm, "
                    "voice cloning may be hitting QwenLM/Qwen3-TTS#93. "
                    "Try --qwen-speaker Aiden (or another preset)."
                ),
                max_retries=max_retries,
            )
        except Exception as e:  # noqa: BLE001
            return self._demote_batch(
                texts, output_paths, reason=str(e), max_retries=max_retries
            )

        # Success path: write each WAV atomically.
        results: list[tuple[str, int] | RuntimeError] = []
        sr_int = int(sr)
        for wav, path in zip(wavs, output_paths):
            try:
                atomic_write_wav(wav, sr_int, path)
                results.append((path, sr_int))
            except OSError as e:
                results.append(RuntimeError(f"failed to write {path}: {e}"))
        return results

    def _demote_batch(
        self,
        texts: list[str],
        output_paths: list[str],
        *,
        reason: str,
        max_retries: int,
    ) -> list[tuple[str, int] | RuntimeError]:
        """Fall back to one-at-a-time synthesis after a batch failure.

        This preserves the existing watchdog + AMD hint behavior on a
        per-chunk basis.
        """
        print(
            f"  Batch failed ({reason}); retrying {len(texts)} chunks individually.",
            file=sys.stderr,
        )
        results: list[tuple[str, int] | RuntimeError] = []
        for text, path in zip(texts, output_paths):
            try:
                results.append(self.synthesize_chunk(text, path, max_retries))
            except RuntimeError as err:
                results.append(err)
        return results

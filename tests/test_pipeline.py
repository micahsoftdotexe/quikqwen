"""End-to-end tests for the parallelized pipeline + resume manifest."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from quikqwen import pipeline
from quikqwen.manifest import load_manifest, save_manifest, text_sha256


SR = 24000


def _write_dummy_wav(path: str) -> None:
    audio = np.zeros(int(0.05 * SR), dtype=np.float32)
    sf.write(path, audio, SR)


class FakeSynth:
    """Stand-in for QwenSynthesizer that writes deterministic dummy WAVs."""

    def __init__(self):
        self._mode = "custom"
        self._model_id = "fake/test"
        self._ref_audio = None
        self.ref_text = None
        self.qwen_speaker = "Aiden"
        self.instruct = None
        self.batch_calls: list[tuple[list[str], list[str]]] = []
        self.chunk_calls: list[tuple[str, str]] = []
        self.raise_on_batch = False
        self.raise_on_chunk = False

    def synthesize_batch(self, texts, output_paths, max_retries=3):
        self.batch_calls.append((list(texts), list(output_paths)))
        if self.raise_on_batch:
            # Simulate the synthesizer's own demotion path.
            results = []
            for t, p in zip(texts, output_paths):
                try:
                    results.append(self.synthesize_chunk(t, p))
                except RuntimeError as e:
                    results.append(e)
            return results
        results = []
        for t, p in zip(texts, output_paths):
            _write_dummy_wav(p)
            results.append((p, SR))
        return results

    def synthesize_chunk(self, text, output_path, max_retries=3):
        self.chunk_calls.append((text, output_path))
        if self.raise_on_chunk:
            raise RuntimeError("simulated per-chunk failure")
        _write_dummy_wav(output_path)
        return (output_path, SR)


def _make_args(input_path: Path, output_dir: Path, **overrides) -> Namespace:
    defaults = dict(
        input=input_path,
        output_dir=output_dir,
        voice=None,
        ref_text=None,
        speaker=None,
        qwen_speaker="Aiden",
        model=None,
        instruct=None,
        language="en",
        chapters=None,
        format="wav",
        speed=1.0,
        pause=0.75,
        chapter_pause=2.0,
        chunk_size=250,
        per_chapter=False,
        scan=False,
        resume=False,
        gpu=False,
        verbose=False,
        batch_size=4,
        skip_failed=False,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


@pytest.fixture
def fake_synth(monkeypatch):
    synth = FakeSynth()
    monkeypatch.setattr(pipeline, "_build_synthesizer", lambda args: synth)
    return synth


@pytest.fixture
def book(tmp_path):
    src = tmp_path / "book.txt"
    src.write_text(
        "Chapter 1\n\n"
        "First paragraph of chapter one. It has two sentences.\n\n"
        "Second paragraph here, short.\n\n"
        "Chapter 2\n\n"
        "Chapter two has a single sentence.\n",
        encoding="utf-8",
    )
    return src


def _tmp_dir(out: Path) -> Path:
    return out / ".tmp"


def _wav_files(tmp_dir: Path) -> list[Path]:
    return sorted(tmp_dir.glob("ch*_chunk*.wav"))


# --- happy path ---------------------------------------------------------


def test_fresh_run_cleans_tmp_and_exports_output(book, tmp_path, fake_synth):
    out = tmp_path / "out"
    pipeline.run_pipeline(_make_args(book, out))

    tmp = _tmp_dir(out)
    # Fresh run with no failures cleans tmp at end.
    assert not tmp.exists() or list(tmp.iterdir()) == []
    assert (out / "book.wav").exists()
    assert len(fake_synth.batch_calls) > 0


def test_resume_run_preserves_manifest_and_wavs(book, tmp_path, fake_synth):
    out = tmp_path / "out"
    pipeline.run_pipeline(_make_args(book, out, resume=True))

    tmp = _tmp_dir(out)
    assert (tmp / "manifest.json").exists(), "manifest must survive resume run"
    assert _wav_files(tmp), "chunk WAVs must survive resume run"
    assert (out / "book.wav").exists()


# --- resume reuses cached WAVs ------------------------------------------


def test_resume_with_no_changes_skips_synth(book, tmp_path, fake_synth):
    out = tmp_path / "out"
    # First run with --resume so tmp survives.
    pipeline.run_pipeline(_make_args(book, out, resume=True))
    first_batch_calls = len(fake_synth.batch_calls)
    first_chunk_calls = len(fake_synth.chunk_calls)
    assert first_batch_calls > 0
    assert (out / "book.wav").exists()

    # Reset call tracking for the resume run.
    fake_synth.batch_calls.clear()
    fake_synth.chunk_calls.clear()

    pipeline.run_pipeline(_make_args(book, out, resume=True))

    assert fake_synth.batch_calls == [], "resume should not call synthesize_batch"
    assert fake_synth.chunk_calls == [], "resume should not call synthesize_chunk"


def test_resume_resynthesizes_only_missing_chunk(book, tmp_path, fake_synth):
    out = tmp_path / "out"
    pipeline.run_pipeline(_make_args(book, out, resume=True))
    tmp = _tmp_dir(out)
    wavs = _wav_files(tmp)
    assert len(wavs) >= 2

    victim = wavs[0]
    victim.unlink()

    fake_synth.batch_calls.clear()
    fake_synth.chunk_calls.clear()
    pipeline.run_pipeline(_make_args(book, out, resume=True))

    submitted = [path for call in fake_synth.batch_calls for path in call[1]]
    assert submitted == [str(victim)], (
        f"expected exactly one resynth for {victim.name}, got {submitted}"
    )
    assert victim.exists()


# --- hash invalidation --------------------------------------------------


def test_resume_invalidates_stale_chunk_when_text_hash_changes(
    book, tmp_path, fake_synth
):
    out = tmp_path / "out"
    pipeline.run_pipeline(_make_args(book, out, resume=True))
    tmp = _tmp_dir(out)
    manifest_path = tmp / "manifest.json"

    # Mutate the prior manifest so one chunk's sha256 no longer matches.
    prior = load_manifest(manifest_path)
    assert prior is not None
    target_basename = prior.chapters[0].chunks[0].basename
    prior.chapters[0].chunks[0].sha256 = "0" * 64
    save_manifest(prior, manifest_path)

    fake_synth.batch_calls.clear()
    fake_synth.chunk_calls.clear()
    pipeline.run_pipeline(_make_args(book, out, resume=True))

    submitted = [
        Path(p).name for call in fake_synth.batch_calls for p in call[1]
    ]
    assert submitted == [target_basename], (
        f"expected only the stale chunk to be resynth'd, got {submitted}"
    )


# --- batch failure → per-chunk fallback ---------------------------------


def test_batch_failure_falls_back_to_per_chunk_and_writes_sidecar(
    book, tmp_path, fake_synth
):
    out = tmp_path / "out"
    # Make the batch path demote, and per-chunk fail.
    fake_synth.raise_on_batch = True
    fake_synth.raise_on_chunk = True

    args = _make_args(book, out, resume=True, batch_size=8)
    pipeline.run_pipeline(args)

    tmp = _tmp_dir(out)
    # No WAVs (all per-chunk synths failed)
    assert _wav_files(tmp) == []
    # All chunks have .fail sidecars
    sidecars = list(tmp.glob("*.wav.fail"))
    assert len(sidecars) > 0
    # Per-chunk synthesize_chunk was called for every chunk in the demoted batch
    assert len(fake_synth.chunk_calls) == len(sidecars)
    # Aggregate failure log was written
    assert (out / ".failures.log").exists()


# --- orphan .partial sweep ----------------------------------------------


def test_orphan_partial_is_swept_on_resume(book, tmp_path, fake_synth):
    out = tmp_path / "out"
    pipeline.run_pipeline(_make_args(book, out, resume=True))
    tmp = _tmp_dir(out)
    wavs = _wav_files(tmp)
    assert wavs

    # Plant an orphan from a "previously crashed" run.
    orphan = wavs[0].with_suffix(wavs[0].suffix + ".partial")
    orphan.write_bytes(b"truncated garbage")
    assert orphan.exists()

    fake_synth.batch_calls.clear()
    pipeline.run_pipeline(_make_args(book, out, resume=True))

    assert not orphan.exists(), "orphan .partial should have been swept"
    # All WAVs intact; no resynths needed.
    assert fake_synth.batch_calls == []


# --- skip-failed flag ---------------------------------------------------


def test_skip_failed_excludes_chunks_with_sidecar(book, tmp_path, fake_synth):
    out = tmp_path / "out"
    fake_synth.raise_on_batch = True
    fake_synth.raise_on_chunk = True

    pipeline.run_pipeline(_make_args(book, out, resume=True, batch_size=8))
    tmp = _tmp_dir(out)
    sidecars_before = sorted(p.name for p in tmp.glob("*.wav.fail"))
    assert sidecars_before

    # Now turn off the failure switches; with --skip-failed, those previously
    # failed chunks should NOT be retried (no new synth calls for them).
    fake_synth.raise_on_batch = False
    fake_synth.raise_on_chunk = False
    fake_synth.batch_calls.clear()
    fake_synth.chunk_calls.clear()

    pipeline.run_pipeline(_make_args(book, out, resume=True, skip_failed=True))

    # No batch calls because the only pending chunks were the failed ones,
    # which we skipped.
    submitted = [p for call in fake_synth.batch_calls for p in call[1]]
    assert submitted == []

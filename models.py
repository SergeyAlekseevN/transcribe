"""Pinned speech models with a single, local-first weight cache."""

import hashlib
import json
import os
import subprocess
import sys
import warnings
from functools import lru_cache
from pathlib import Path

GIGAAM = "ai-sage/GigaAM-Multilingual-v2"
WHISPER = "mlx-community/whisper-large-v3-turbo"
PRECISE = "mlx-community/whisper-large-v3-mlx"
PYANNOTE = "pyannote/speaker-diarization-community-1"
NEMOTRON = "mlx-community/Nemotron-3-Diarization"
NEMOTRON_SHA256 = "21e8427d1795c9c46c5800f56b16061734ffd0dcadd71d9bcf0b4d6ef7261da5"
NEMOTRON_PYTHON = Path(__file__).resolve().parent / ".venv/nemotron/bin/python"
REVISIONS = {
    NEMOTRON: "59ed2dbfc1346dcea9d423c71306a3a2499c568f",
    GIGAAM: "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8",
    PYANNOTE: "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
}
FILES = {
    NEMOTRON: ["config.json", "model.safetensors"],
    GIGAAM: ["config.json", "model.safetensors", "modeling_gigaam.py",
             "raw_tokenizer.model", "e2e_tokenizer.model", "vad.safetensors", "vad_config.json"],
    PYANNOTE: ["config.yaml", "embedding/pytorch_model.bin", "segmentation/pytorch_model.bin",
               "plda/plda.npz", "plda/xvec_transform.npz"],
}
ROOT = Path(os.environ.get("TRANSCRIBE_MODELS_DIR", "~/Models/audio/transcribe")).expanduser()
HUB = ROOT / "hub"


def configure_cache():
    # Set before importing transformers, pyannote, mlx-whisper or huggingface_hub.
    os.environ.update(HF_HOME=str(ROOT), HF_HUB_CACHE=str(HUB), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1", PYANNOTE_METRICS_ENABLED="0",
                      TORCH_HOME=str(ROOT / "torch"))
    os.environ.setdefault("HF_MODULES_CACHE", str(Path(sys.prefix) / "hf_modules")
                          if sys.prefix != sys.base_prefix else str(ROOT / "modules"))


def local_snapshot(repo):
    path = HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / REVISIONS[repo]
    if all((path / f).is_file() and (path / f).stat().st_size for f in FILES[repo]):
        return path
    return None


def snapshot(repo, token=False):
    path = local_snapshot(repo)
    if path is not None:
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=REVISIONS[repo], token=token,
                                  cache_dir=str(HUB), allow_patterns=FILES[repo]))


@lru_cache(maxsize=1)
def gigaam_model():
    from transformers import AutoModel
    # Custom implementation from the pinned snapshot only. CPU uses float32 on Mac.
    return AutoModel.from_pretrained(
        str(snapshot(GIGAAM)), trust_remote_code=True, local_files_only=True,
        token=False, device="cpu", fp16_encoder=False,
    ).eval()


def gigaam_segments(audio_path, language):
    result = gigaam_model().transcribe_longform(
        str(audio_path), language=language, word_timestamps=True,
        fr_batch_size=2, vad_batch_size=4,
    )["e2e"]
    return {"segments": [
        {"start": seg.start, "end": seg.end, "text": seg.text,
         "words": [{"text": w.text, "start": w.start, "end": w.end} for w in seg.words or []]}
        for seg in result.segments if seg.text.strip()
    ]}


@lru_cache(maxsize=1)
def nemotron_snapshot():
    path = snapshot(NEMOTRON)
    verify_nemotron(path)
    return path


def verify_nemotron(path):
    digest = hashlib.sha256()
    with (path / "model.safetensors").open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != NEMOTRON_SHA256:
        raise RuntimeError(f"Контрольная сумма весов Nemotron не совпала. Проверь {path}")


def nemotron_turns(audio_path):
    # mlx-audio needs newer Transformers and Hub versions than GigaAM.
    if not os.access(NEMOTRON_PYTHON, os.X_OK):
        raise RuntimeError("Нет окружения Nemotron. Выполни ./setup.sh или укажи --diarizer pyannote.")
    worker = Path(__file__).with_name("nemotron.py")
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.pop("HF_TOKEN", None)
    result = subprocess.run(
        [NEMOTRON_PYTHON, "-I", "-B", worker, nemotron_snapshot(), audio_path],
        env=env, capture_output=True, text=True,
    )
    if result.returncode:
        reason = result.stderr.strip().splitlines()[-1:] or [f"код {result.returncode}"]
        raise RuntimeError(f"Ошибка Nemotron: {reason[0]}")
    return json.loads(result.stdout)


@lru_cache(maxsize=1)
def speaker_pipeline():
    # We supply decoded PCM even when the optional TorchCodec backend is absent.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"\s*torchcodec is not installed correctly",
                                module=r"pyannote\.audio\.core\.io")
        from pyannote.audio import Pipeline
    import torch
    pipeline = Pipeline.from_pretrained(str(snapshot(PYANNOTE, os.getenv("HF_TOKEN") or False)))
    if pipeline is None:
        raise RuntimeError("Не удалось загрузить pyannote")
    if torch.backends.mps.is_available():
        pipeline.to(torch.device("mps"))
    return pipeline


def speaker_turns(audio_path, min_speakers, max_speakers):
    import soundfile
    import torch
    audio, rate = soundfile.read(audio_path, dtype="float32", always_2d=True)
    params = {"min_speakers": min_speakers, "max_speakers": max_speakers}
    result = speaker_pipeline()(
        {"waveform": torch.from_numpy(audio.T), "sample_rate": rate},
        **{k: v for k, v in params.items() if v is not None},
    )
    annotation = getattr(result, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(result, "speaker_diarization", result)
    return [(turn.start, turn.end, speaker)
            for turn, _, speaker in annotation.itertracks(yield_label=True)]

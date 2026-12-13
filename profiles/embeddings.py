"""Offline WeSpeaker features from clean, non-overlapping mono speech."""
import hashlib
import math
from pathlib import Path
from functools import lru_cache

import models
from .storage import MODEL, DIM

WEIGHTS = "pyannote/wespeaker-voxceleb-resnet34-LM"
SHA = "366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56"
BUNDLED = "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929"


def weights(download=False):
    bundled = models.local_snapshot(models.PYANNOTE)
    if bundled:
        path, sha = bundled / "embedding/pytorch_model.bin", BUNDLED
    else:
        folder = models.HUB / ("models--" + WEIGHTS.replace("/", "--")) / "snapshots" / MODEL.split(":")[1]
        path, sha = folder / "pytorch_model.bin", SHA
        if not path.is_file() and download:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(WEIGHTS, path.name, revision=folder.name,
                                             cache_dir=str(models.HUB), token=False))
    if not path.is_file():
        raise ValueError("Нет весов WeSpeaker. Выполни transcribe --profiles prepare.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Контрольная сумма WeSpeaker не совпала.")
    return path


@lru_cache(maxsize=1)
def extractor():
    import torch
    from pyannote.audio import Inference, Model
    return Inference(Model.from_pretrained(weights()), window="whole", device=torch.device("cpu"))


def intervals(turns):
    # Reject overlapping turns. Combine adjacent fragments of the same voice.
    merged = []
    for start, end, label in sorted(turns, key=lambda t: t[0]):
        if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end)):
            raise ValueError("Неверные границы реплики.")
        if start < 0 or end < start:
            raise ValueError("Неверная длительность реплики.")
        if merged and start < merged[-1][1] and label != merged[-1][2]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), None)
        elif merged and merged[-1][2] == label and start <= merged[-1][1] + 0.2:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]), label)
        else:
            merged.append((start, end, label))
    return sorted(merged, key=lambda t: t[1]-t[0], reverse=True)


def samples(wav, turns, only=None):
    import numpy as np
    import soundfile as sf
    import torch
    result = {}
    with sf.SoundFile(wav) as audio:
        if audio.samplerate != 16000 or audio.channels != 1:
            raise ValueError("Нужен WAV 16 кГц моно.")
        for start, end, label in intervals(turns):
            if not label or label == "UNKNOWN" or (only and label != only) or end-start < 2.2:
                continue
            if len(result.get(label, [])) >= 3 or end > len(audio)/16000 + 0.2:
                continue
            audio.seek(round((start+0.1)*16000))
            x = audio.read(int(min(6, end-start-0.2)*16000), dtype="float32")
            if len(x) < 31999 or not np.isfinite(x).all() or (np.abs(x) > 0.995).mean() > 0.02:
                continue
            frames = x[:len(x)//320*320].reshape(-1, 320)
            energy = np.sqrt(np.mean(frames**2, axis=1))
            quiet, loud = np.percentile(energy, [10, 90])
            if loud < 0.003 or loud < 2 * quiet:
                continue
            with torch.inference_mode():
                v = extractor()({"waveform": torch.from_numpy(x)[None], "sample_rate": 16000}).reshape(-1)
            norm = np.linalg.norm(v)
            if len(v) != DIM or not np.isfinite(norm) or norm < 1e-6:
                continue
            result.setdefault(label, []).append(((v/norm).tolist(), len(x)/16000, float(1-quiet/loud)))
    return result

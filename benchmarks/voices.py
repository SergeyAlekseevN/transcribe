"""Compare open-set identification on separate chapters of LibriSpeech dev-clean.

Run from the repository root with python -m benchmarks.voices ARCHIVE MODEL.
No extraction to disk and no recording identifiers in the output.
"""
import argparse
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import models


def clips(archive):
    # At most one clean five-second window per chapter, no shared utterances.
    samples = {}
    with tarfile.open(archive, "r|gz") as source:
        for entry in source:
            if not entry.isfile() or not entry.name.endswith(".flac") or entry.size > 8_000_000:
                continue
            speaker, chapter = entry.name.split("/")[-3:-1]
            seen = samples.setdefault(speaker, {})
            if len(seen) >= 2 or chapter in seen:
                continue
            signal, sr = sf.read(io.BytesIO(source.extractfile(entry).read()), frames=80000, dtype="float32")
            if sr == 16000 and signal.shape == (80000,):
                seen[chapter] = signal
    return [list(samples[k].values()) for k in sorted(samples) if len(samples[k]) == 2]


def extractor(name):
    if name == "wespeaker":
        from pyannote.audio import Model, Inference
        path = models.local_snapshot(models.PYANNOTE) / "embedding/pytorch_model.bin"
        infer = Inference(Model.from_pretrained(path), window="whole", device=torch.device("cpu"))
        return lambda x: infer({"waveform": torch.from_numpy(x)[None], "sample_rate": 16000}).reshape(-1)
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    path = models.HUB / "models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/embedding_model.ckpt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2":
        raise ValueError("Неверные веса ECAPA")
    model = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
                       kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                       attention_channels=128, lin_neurons=192)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    fbank = Fbank(n_mels=80)
    norm = InputNormalization(norm_type="sentence", std_norm=False)
    def embed(x):
        features = norm(fbank(torch.from_numpy(x)[None]), torch.ones(1))
        return model(features).flatten().numpy()
    return embed


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("model", choices=["wespeaker", "ecapa"])
    args = p.parse_args()
    torch.set_num_threads(3)
    models.configure_cache()
    pairs = clips(args.archive)
    if len(pairs) < 6:
        raise ValueError("Недостаточно независимых глав")
    embed = extractor(args.model)
    start = time.perf_counter()
    vectors = np.array([[embed(x) for x in pair] for pair in pairs])
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    n = 2 * len(pairs) // 3
    scores = vectors[:, 1] @ vectors[:n, 0].T
    order = scores.argsort(axis=1)
    best = order[:, -1]
    top = scores.max(axis=1)
    margin = top - np.sort(scores, axis=1)[:, -2]
    print(json.dumps(dict(model=args.model, known=n, unknown=len(pairs)-n,
                         top1=int(np.sum(best[:n] == np.arange(n))),
                         seconds=round(time.perf_counter()-start, 2),
                         lowest_known=round(float(min(top[:n])), 4),
                         highest_unknown=round(float(max(top[n:])), 4),
                         minimum_margin=round(float(min(margin[:n])), 4))))
    for threshold in (0.4, 0.5, 0.6, 0.7):
        accepted = (top >= threshold) & (margin >= 0.1)
        correct = (best == np.arange(len(pairs))) & accepted
        print(threshold, "correct", int(correct.sum()), "wrong", int((accepted & ~correct).sum()))


if __name__ == "__main__":
    main()

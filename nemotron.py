"""Offline MLX worker. The parent supplies a verified snapshot and 16 kHz mono WAV."""

import json
import sys
from contextlib import redirect_stdout


def main(snapshot, audio):
    # Library diagnostics must not become part of the JSON response.
    with redirect_stdout(sys.stderr):
        from mlx_audio.vad import load

        model = load(snapshot, strict=True)
        result = model.generate(audio)
    turns = [(float(s.start), float(s.end), f"SPEAKER_{int(s.speaker):02d}")
             for s in result.segments]
    json.dump(turns, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])

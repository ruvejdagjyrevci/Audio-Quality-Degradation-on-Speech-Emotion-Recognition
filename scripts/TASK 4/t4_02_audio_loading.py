from pathlib import Path

import numpy as np
import soundfile as sf


EXPECTED_SAMPLE_RATE = 16_000


def load_audio(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Load and validate one audio recording."""

    # 1. The audio path and extension are validated.
    path = Path(audio_path)

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if path.suffix.lower() not in {".wav", ".flac"}:
        raise ValueError(f"Unsupported audio format: {path.suffix}")

    # 2. The waveform is decoded as float32.
    waveform, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True,
    )

    # 3. The audio properties are validated.
    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"Invalid sample rate in {path}: {sample_rate}"
        )

    if waveform.shape[1] != 1:
        raise ValueError(
            f"Audio must be mono: {path}"
        )

    # 4. The mono waveform is converted to a 1D array.
    waveform = np.ascontiguousarray(
        waveform[:, 0],
        dtype=np.float32,
    )

    # 5. Empty or non-finite waveforms are rejected.
    if waveform.size == 0:
        raise ValueError(f"Empty audio recording: {path}")

    if not np.isfinite(waveform).all():
        raise ValueError(
            f"Non-finite audio samples detected: {path}"
        )

    # 6. The validated waveform and sample rate are returned.
    return waveform, sample_rate
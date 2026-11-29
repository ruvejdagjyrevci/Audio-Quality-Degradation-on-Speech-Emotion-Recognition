import csv
import random
from pathlib import Path

import numpy as np
import torch

from t4_02_audio_loading import load_audio
from t4_06_feature_storage import EXPECTED_RECORDINGS, feature_paths
from t4_04_layer_selection import select_hidden_layer
from t4_05_temporal_pooling import pool_hidden_states


MANIFEST_PATH = Path("outputs/TASK 1/manifest.csv")
SAMPLE_RATE = 16000
SEED = 42


def configure_reproducibility():
    """Configure the random seeds for repeatable processing."""

    # 1. The random seeds are fixed.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def ordered_audio_paths(kind, condition_id=None):
    """Return audio paths in the original manifest order."""

    # 1. The condition configuration is validated.
    feature_paths(kind, condition_id)

    if kind == "clean":
        root = Path("data/CREMA-D/AudioWAV")
        extension = ".wav"
    elif kind == "identity":
        root = Path("data/degraded_audio/identity")
        extension = ".flac"
    else:
        root = Path("data/degraded_audio/family_b") / condition_id
        extension = ".flac"

    # 2. The manifest identifiers are read in their original order.
    with MANIFEST_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if "path" not in (reader.fieldnames or []):
            raise ValueError("Manifest path column is missing.")

        identifiers = []

        for row in reader:
            if not row["path"]:
                raise ValueError("Empty recording path in manifest.")

            identifiers.append(Path(row["path"]).stem)

    # 3. The manifest size and identifiers are validated.
    if len(identifiers) != EXPECTED_RECORDINGS:
        raise ValueError("Unexpected number of manifest rows.")

    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate recording identifiers detected.")

    # 4. The ordered audio paths are constructed.
    return [
        root / f"{identifier}{extension}"
        for identifier in identifiers
    ]


def extract_batch(audio_paths, extractor, model):
    """Extract pooled XLS-R features from an ordered audio batch."""

    if not audio_paths:
        raise ValueError("The audio batch is empty.")

    # 1. The selected recordings are loaded.
    waveforms = []

    for path in audio_paths:
        waveform, sample_rate = load_audio(path)

        if sample_rate != SAMPLE_RATE:
            raise ValueError("Unexpected audio sample rate.")

        waveforms.append(waveform)

    # 2. The waveforms are padded and attention masks are created.
    inputs = extractor(
        waveforms,
        sampling_rate=SAMPLE_RATE,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )

    # 3. The valid waveform lengths are identified.
    sample_lengths = inputs["attention_mask"].sum(dim=1)

    # 4. The pretrained model is evaluated without gradients.
    model.eval()

    with torch.inference_mode():
        outputs = model(
            **inputs,
            output_hidden_states=True,
        )

        selected = select_hidden_layer(outputs.hidden_states)

        # 5. The valid waveform lengths are converted to frame lengths.
        frame_lengths = sample_lengths.clone()

        for kernel, stride in zip(
            model.config.conv_kernel,
            model.config.conv_stride,
        ):
            frame_lengths = (
                torch.div(
                    frame_lengths - kernel,
                    stride,
                    rounding_mode="floor",
                ) + 1
            )

        if torch.any(frame_lengths < 1):
            raise ValueError("Audio recording is too short for XLS-R.")

        if torch.any(frame_lengths > selected.shape[1]):
            raise ValueError("Invalid XLS-R frame lengths.")

        # 6. The selected features are pooled without padded frames.
        features = pool_hidden_states(
            selected,
            valid_frame_lengths=frame_lengths,
        )

    # 7. The validated float32 feature vectors are returned.
    return features.cpu().numpy()

import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model


MODEL_ID = "facebook/wav2vec2-xls-r-300m"
MODEL_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"


def load_xlsr():
    """Load the pretrained XLS-R model for CPU inference."""

    # 1. The fixed feature extractor is loaded.
    extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )

    # 2. The pretrained encoder is loaded.
    model = Wav2Vec2Model.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )

    # 3. Evaluation mode is enabled on the CPU.
    model = model.to("cpu")
    model.eval()

    return extractor, model


def run_xlsr(waveform, sample_rate, extractor, model):
    """Return the hidden states for one recording."""

    # 1. The waveform is prepared for XLS-R.
    inputs = extractor(
        waveform,
        sampling_rate=sample_rate,
        return_tensors="pt",
    )

    # 2. Inference is performed without gradients.
    with torch.inference_mode():
        outputs = model(
            **inputs,
            output_hidden_states=True,
        )

    # 3. The hidden-state representations are returned.
    if outputs.hidden_states is None:
        raise RuntimeError("XLS-R did not return hidden states.")

    return outputs.hidden_states
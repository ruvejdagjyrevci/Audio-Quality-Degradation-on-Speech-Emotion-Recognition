import torch


EXPECTED_HIDDEN_SIZE = 1024
EXPECTED_FEATURE_SIZE = 2048


def pool_hidden_states(hidden_states, valid_frame_lengths=None):
    """Apply masked temporal mean and standard-deviation pooling."""

    # 1. The hidden-state dimensions are validated.
    if hidden_states.ndim != 3:
        raise ValueError("Expected a three-dimensional tensor.")

    batch_size, time_steps, hidden_size = hidden_states.shape

    if hidden_size != EXPECTED_HIDDEN_SIZE:
        raise ValueError(f"Unexpected hidden size: {hidden_size}")

    if time_steps == 0:
        raise ValueError("The hidden-state sequence is empty.")

    # 2. The valid frame lengths are established.
    if valid_frame_lengths is None:
        if batch_size != 1:
            raise ValueError(
                "Valid frame lengths are required for batches."
            )

        lengths = torch.tensor(
            [time_steps],
            device=hidden_states.device,
            dtype=torch.long,
        )
    else:
        lengths = torch.as_tensor(
            valid_frame_lengths,
            device=hidden_states.device,
            dtype=torch.long,
        )

        if lengths.shape != (batch_size,):
            raise ValueError("Invalid frame-length dimensions.")

        if torch.any(lengths < 1) or torch.any(lengths > time_steps):
            raise ValueError("Invalid frame lengths.")

    # 3. The valid-frame mask is constructed.
    values = hidden_states.to(torch.float32)

    frame_indices = torch.arange(
        time_steps,
        device=values.device,
    )

    mask = (
        frame_indices.unsqueeze(0) < lengths.unsqueeze(1)
    ).unsqueeze(-1).to(torch.float32)

    counts = lengths.to(torch.float32).unsqueeze(-1)

    # 4. Temporal mean pooling is applied.
    means = (values * mask).sum(dim=1) / counts

    # 5. Population standard deviation is calculated.
    differences = (values - means.unsqueeze(1)) * mask
    variances = differences.square().sum(dim=1) / counts
    standard_deviations = torch.sqrt(variances.clamp_min(0.0))

    # 6. Both representations are concatenated and validated.
    features = torch.cat(
        [means, standard_deviations],
        dim=-1,
    )

    if features.shape != (batch_size, EXPECTED_FEATURE_SIZE):
        raise ValueError("Unexpected feature-vector dimensions.")

    if not torch.isfinite(features).all().item():
        raise ValueError("Non-finite pooled features detected.")

    return features

import torch


SELECTED_LAYER = 12
EXPECTED_HIDDEN_SIZE = 1024
EXPECTED_HIDDEN_STATES = 25


def select_hidden_layer(hidden_states):
    """Select and validate the required XLS-R hidden layer."""

    # 1. The hidden-state collection is validated.
    if len(hidden_states) != EXPECTED_HIDDEN_STATES:
        raise ValueError(
            f"Expected {EXPECTED_HIDDEN_STATES} hidden states, "
            f"received {len(hidden_states)}."
        )

    # 2. The required transformer layer is selected.
    selected = hidden_states[SELECTED_LAYER]

    # 3. The selected tensor dimensions are validated.
    if selected.ndim != 3:
        raise ValueError(
            f"Expected 3 dimensions, received {selected.ndim}."
        )

    if selected.shape[-1] != EXPECTED_HIDDEN_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_HIDDEN_SIZE} features, "
            f"received {selected.shape[-1]}."
        )

    # 4. Non-finite hidden-state values are rejected.
    if not torch.isfinite(selected).all().item():
        raise ValueError("Non-finite hidden-state values detected.")

    # 5. The selected representation is returned.
    return selected

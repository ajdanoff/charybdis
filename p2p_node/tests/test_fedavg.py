from pathlib import Path

import pytest
import torch
from safetensors.torch import (
    load_file,
    save_file,
)

from p2p_node.aggregator.fedavg import (
    FedAvgAggregationError,
    aggregate_lora_checkpoints,
)


def _write_checkpoint(
    path: Path,
    value: float,
) -> None:
    save_file(
        {
            "lora_A": torch.full(
                (2, 2),
                value,
                dtype=torch.float32,
            ),
        },
        str(path),
    )


def test_equal_weights_average_correctly(tmp_path: Path):
    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"
    output = tmp_path / "global.safetensors"

    _write_checkpoint(first, 2.0)
    _write_checkpoint(second, 4.0)

    aggregate_lora_checkpoints(
        checkpoint_paths=[first, second],
        weights=None,
        output_path=output,
    )

    state = load_file(str(output))

    assert state["lora_A"].tolist() == [
        [3.0, 3.0],
        [3.0, 3.0],
    ]


def test_weighted_average_uses_sample_counts(tmp_path: Path):
    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"
    output = tmp_path / "global.safetensors"

    _write_checkpoint(first, 2.0)
    _write_checkpoint(second, 4.0)

    aggregate_lora_checkpoints(
        checkpoint_paths=[first, second],
        weights=[1, 3],
        output_path=output,
    )

    state = load_file(str(output))

    assert state["lora_A"].tolist() == [
        [3.5, 3.5],
        [3.5, 3.5],
    ]


def test_zero_total_weight_is_rejected(tmp_path: Path):
    first = tmp_path / "first.safetensors"
    output = tmp_path / "global.safetensors"

    _write_checkpoint(first, 1.0)

    with pytest.raises(FedAvgAggregationError):
        aggregate_lora_checkpoints(
            checkpoint_paths=[first],
            weights=[0, 0],
            output_path=output,
        )

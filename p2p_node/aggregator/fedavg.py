"""Weighted FedAvg aggregation for LoRA adapters stored in safetensors format."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import (
    load_file,
    save_file,
)

logger = logging.getLogger(__name__)


class FedAvgAggregationError(Exception):
    """Raised when LoRA checkpoint aggregation fails."""


def _load_state_dict(
    checkpoint_path: Path,
) -> dict[str, torch.Tensor]:
    if not checkpoint_path.is_file():
        raise FedAvgAggregationError(
            "Checkpoint file does not exist: " f"{checkpoint_path}",
        )

    try:
        return load_file(
            str(checkpoint_path),
            device="cpu",
        )
    except Exception as exc:
        raise FedAvgAggregationError(
            "Failed to load safetensors checkpoint: " f"{checkpoint_path}: {exc}",
        ) from exc


def _normalize_weights(
    checkpoint_count: int,
    weights: list[float] | None,
) -> list[float]:
    if checkpoint_count == 0:
        raise FedAvgAggregationError(
            "No checkpoints provided for aggregation.",
        )

    if weights is None:
        return [1.0 / checkpoint_count for _ in range(checkpoint_count)]

    if len(weights) != checkpoint_count:
        raise FedAvgAggregationError(
            "Length of weights must match " "checkpoint_paths.",
        )

    if any(weight < 0 for weight in weights):
        raise FedAvgAggregationError(
            "Aggregation weights must be non-negative.",
        )

    total_weight = sum(weights)

    if total_weight <= 0:
        raise FedAvgAggregationError(
            "Sum of aggregation weights must be positive.",
        )

    return [weight / total_weight for weight in weights]


def _is_float_tensor(
    tensor: torch.Tensor,
) -> bool:
    return tensor.dtype in {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    }


def _aggregate_tensor(
    accumulated: torch.Tensor,
    incoming: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    if not _is_float_tensor(incoming):
        raise FedAvgAggregationError(
            "Only floating-point tensors can be " "aggregated with FedAvg.",
        )

    incoming_value = incoming.to(
        torch.float32,
    )

    if accumulated is None:
        return incoming_value * weight

    if accumulated.shape != incoming_value.shape:
        raise FedAvgAggregationError(
            "Tensor shape mismatch during aggregation: "
            f"{accumulated.shape} != "
            f"{incoming_value.shape}",
        )

    accumulated.add_(
        incoming_value,
        alpha=weight,
    )

    return accumulated


def aggregate_lora_checkpoints(
    checkpoint_paths: list[Path],
    weights: list[float] | None,
    output_path: Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Perform weighted FedAvg over LoRA adapter safetensors files.

    Args:
        checkpoint_paths:
            Local paths to participant `adapter_model.safetensors` files.

        weights:
            Participant weights, usually proportional to local sample count.
            If omitted, every participant receives an equal weight.

        output_path:
            Destination path for the aggregated global adapter.

        metadata:
            Optional safetensors header metadata, for example round number,
            model version and participant count.

    Returns:
        Path to the aggregated safetensors file.
    """

    checkpoint_paths = [Path(path) for path in checkpoint_paths]

    normalized_weights = _normalize_weights(
        checkpoint_count=len(checkpoint_paths),
        weights=weights,
    )

    reference_state = _load_state_dict(
        checkpoint_paths[0],
    )

    aggregated_state: dict[
        str,
        torch.Tensor,
    ] = {}

    for key, reference_tensor in reference_state.items():
        if not _is_float_tensor(
            reference_tensor,
        ):
            logger.warning(
                "Skipping non-floating tensor %s during FedAvg.",
                key,
            )

            continue

        aggregated_state[key] = (
            reference_tensor.to(
                torch.float32,
            )
            * normalized_weights[0]
        )

    for checkpoint_path, weight in zip(
        checkpoint_paths[1:],
        normalized_weights[1:],
    ):
        participant_state = _load_state_dict(
            checkpoint_path,
        )

        if set(participant_state.keys()) != set(reference_state.keys()):
            raise FedAvgAggregationError(
                "State dict keys mismatch in " f"{checkpoint_path}",
            )

        for key, tensor in participant_state.items():
            if key not in aggregated_state:
                continue

            aggregated_state[key] = _aggregate_tensor(
                accumulated=aggregated_state[key],
                incoming=tensor,
                weight=weight,
            )

    output_metadata: dict[str, str] = {
        "format": "pt",
        "aggregation": "weighted_fedavg",
        "participant_count": str(
            len(checkpoint_paths),
        ),
    }

    if metadata:
        output_metadata.update({key: str(value) for key, value in metadata.items()})

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".part",
    )

    try:
        save_file(
            aggregated_state,
            str(temporary_path),
            metadata=output_metadata,
        )

        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(
            missing_ok=True,
        )

        raise

    logger.info(
        "Aggregated %d LoRA checkpoints into %s",
        len(checkpoint_paths),
        output_path,
    )

    return output_path


def compute_file_sha256(
    file_path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Compute a SHA-256 digest for a local artifact."""

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as artifact_file:
        while chunk := artifact_file.read(
            chunk_size,
        ):
            digest.update(chunk)

    return digest.hexdigest()

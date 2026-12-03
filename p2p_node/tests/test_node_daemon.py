"""Tests for the P2P LoRA training node daemon."""

from __future__ import annotations

import difflib
import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import (
    AsyncMock,
    MagicMock,
    patch,
)

import pytest
import torch
from safetensors.torch import load_file

from p2p_node.node_daemon import (
    JsonlTextDataset,
    KuboNodeClient,
    LoRATrainerEngine,
    NodeConfig,
    P2PNodeDaemon,
)

logger = logging.getLogger(__name__)


class FakeTokenizer:
    """Minimal tokenizer used by dataset tests."""

    pad_token = None
    eos_token = "<eos>"

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 512,
        padding: str = "max_length",
        return_tensors: str = "pt",
    ):
        tokens = [
            min(
                index + 1,
                100,
            )
            for index in range(
                min(
                    len(text.split()),
                    max_length,
                )
            )
        ]

        while len(tokens) < max_length:
            tokens.append(0)

        input_ids = torch.tensor(
            [tokens],
        )

        attention_mask = torch.tensor(
            [[1 if token != 0 else 0 for token in tokens]],
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


class FakeKuboClient:
    """Deterministic Kubo RPC client used by daemon tests."""

    def __init__(
        self,
        peer_id: str = "12D3KooTestPeer",
    ) -> None:
        self.peer_id = peer_id

        self.downloaded: list[tuple[str, Path]] = []

        self.uploaded: list[Path] = []

        self.published: list[tuple[str, dict]] = []

        self.dht_get_calls: list[str] = []

    async def get_identity(self):
        return (
            self.peer_id,
            [
                "/ip4/127.0.0.1/tcp/4001/p2p/" f"{self.peer_id}",  # noqa: ISC004
            ],
        )

    async def dht_get(self, key: str):
        self.dht_get_calls.append(key)

        logger.info(
            "Fake DHT received key repr: %r",
            key,
        )

        if "shard-0" in key:
            logger.info(
                "Fake DHT returning manifest for %r",
                key,
            )

            return {
                "shard_cid": "bafy-shard-0",
                "shard_id": 0,
                "provider_peer_ids": [
                    self.peer_id,
                ],
                "assigned_peer_ids": [
                    self.peer_id,
                ],
            }

        logger.info(
            "Fake DHT returning None for %r",
            key,
        )

        return None

    async def dht_put(
        self,
        key: str,
        payload: dict,
    ) -> bool:
        self.published.append(
            (
                key,
                payload,
            )
        )

        return True

    async def download_cid(
        self,
        cid: str,
        destination: Path,
    ) -> Path:
        self.downloaded.append(
            (
                cid,
                destination,
            )
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if cid == "bafy-shard-0":
            destination.write_text(
                json.dumps(
                    {
                        "text": "traffic camera detects vehicle",
                    },
                )
                + "\n",
            )

        else:
            destination.write_bytes(
                b"fake-lora-weights",
            )

        return destination

    async def upload_file(
        self,
        file_path: Path,
    ) -> str:
        self.uploaded.append(file_path)

        return "bafy-local-lora-update"

    async def close(self) -> None:
        return None


class FakeTrainer:
    """Avoids loading a real transformer model in unit tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def train_round(
        self,
        base_lora_path,
        shard_path,
        output_lora_path,
        steps,
        batch_size,
        learning_rate,
    ):
        self.calls.append(
            {
                "base_lora_path": base_lora_path,
                "shard_path": shard_path,
                "output_lora_path": output_lora_path,
                "steps": steps,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            }
        )

        output_lora_path.write_bytes(
            b"local-lora-update",
        )

        return 0.25, 1


def make_config(
    tmp_path: Path,
) -> NodeConfig:
    return NodeConfig(
        access_token="test-access-token",
        cpu_dtype="float32",
        control_plane_url=("http://control-plane.test"),
        ipfs_rpc_url=("http://127.0.0.1:5001/api/v0"),
        enrollment_token="valid-token",
        base_model_name="test-model",
        work_dir=tmp_path / "work",
        heartbeat_interval_sec=1,
        poll_interval_sec=1,
        local_steps_per_round=2,
        batch_size=1,
        learning_rate=0.001,
        device="cpu",
    )


@pytest.mark.asyncio
async def test_jsonl_dataset_masks_padding_labels(
    tmp_path: Path,
):
    shard_path = tmp_path / "shard.jsonl"

    shard_path.write_text(
        json.dumps(
            {
                "text": "traffic camera detects vehicle",
            },
        )
        + "\n",
    )

    dataset = JsonlTextDataset(
        shard_path,
        FakeTokenizer(),
        max_length=8,
    )

    assert len(dataset) == 1

    sample = dataset[0]

    labels = sample["labels"]

    attention_mask = sample["attention_mask"]

    assert (labels[attention_mask == 0] == -100).all()

    assert (labels[attention_mask == 1] != -100).all()


@pytest.mark.asyncio
async def test_trainer_saves_only_lora_tensors(
    tmp_path: Path,
):
    trainer = LoRATrainerEngine(
        base_model_name="test-model",
        device="cpu",
    )

    trainer.tokenizer = FakeTokenizer()

    class FakeModel:
        def __init__(self) -> None:
            self._param = torch.nn.Parameter(torch.ones(2, 2))

        def parameters(self):
            return [self._param]

        def train(self) -> None:
            return None

        def __call__(self, **kwargs):
            class Out:
                loss = self._param.sum()

            return Out()

        def state_dict(self):
            return {
                "base_model.weight": torch.ones(2, 2),
                "lora_A.weight": torch.ones(2, 2),
                "lora_B.weight": torch.ones(2, 2),
            }

    trainer.model = FakeModel()

    shard_path = tmp_path / "shard.jsonl"

    shard_path.write_text(
        json.dumps(
            {
                "text": "traffic camera detects vehicle",
            },
        )
        + "\n",
    )

    output_path = tmp_path / "local_adapter.safetensors"

    average_loss, sample_count = trainer.train_round(
        base_lora_path=None,
        shard_path=shard_path,
        output_lora_path=output_path,
        steps=1,
        batch_size=1,
        learning_rate=0.001,
    )

    assert average_loss >= 0
    assert sample_count == 1

    state = load_file(
        str(output_path),
    )

    assert "lora_A.weight" in state
    assert "lora_B.weight" in state
    assert "base_model.weight" not in state


@pytest.mark.asyncio
async def test_register_node_posts_expected_payload(
    tmp_path: Path,
    monkeypatch,
):
    config = make_config(tmp_path)

    daemon = P2PNodeDaemon(config)

    daemon.kubo = FakeKuboClient()

    captured: dict[str, Any] = {}

    class FakeResponse:
        status = 201

        async def text(self) -> str:
            return ""

    class FakePostContext:
        def __init__(
            self,
            url: str,
            json: dict | None = None,
            headers: dict | None = None,
        ) -> None:
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers

        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(
            self,
            exc_type,
            exc,
            traceback,
        ) -> None:
            return None

    class FakeSession:
        def __init__(
            self,
            headers: dict | None = None,
            **kwargs,
        ) -> None:
            captured["session_headers"] = headers

        def post(
            self,
            url: str,
            json: dict | None = None,
            headers: dict | None = None,
            **kwargs,
        ):
            captured["request_headers"] = headers

            return FakePostContext(
                url,
                json,
                headers,
            )

        async def __aenter__(self):
            return self

        async def __aexit__(
            self,
            exc_type,
            exc,
            traceback,
        ) -> None:
            return None

    monkeypatch.setattr(
        "aiohttp.ClientSession",
        FakeSession,
    )

    daemon.config.work_dir = tmp_path / "work"

    await daemon.register_node()

    assert captured["url"] == ("http://control-plane.test/p2p/nodes/register")

    effective_headers = captured.get("request_headers") or captured.get(
        "session_headers"
    )

    assert effective_headers == {
        "Authorization": "Bearer test-access-token",
    }

    payload = captured["json"]

    assert payload["enrollment_token"] == "valid-token"
    assert payload["peer_id"] == "12D3KooTestPeer"

    assert payload["multiaddr"] == ("/ip4/127.0.0.1/tcp/4001/p2p/12D3KooTestPeer")

    assert payload["multiaddrs"] == [
        "/ip4/127.0.0.1/tcp/4001/p2p/12D3KooTestPeer",
    ]

    assert payload["public_key"] == daemon.public_key_hex
    assert len(payload["public_key"]) == 64

    assert payload["hardware_specs"]["device"] == "cpu"


@pytest.mark.asyncio
async def test_find_assigned_shard_returns_matching_manifest(
    tmp_path: Path,
):
    config = make_config(tmp_path)

    daemon = P2PNodeDaemon(config)

    daemon.kubo = FakeKuboClient()

    daemon.peer_id = daemon.kubo.peer_id

    manifest = await daemon._find_assigned_shard()

    logger.info(
        "Assigned shard manifest: %s",
        manifest,
    )

    assert manifest is not None

    assert manifest["shard_cid"] == ("bafy-shard-0")

    assert daemon.kubo.peer_id in manifest["provider_peer_ids"]


@pytest.mark.asyncio
async def test_execute_round_downloads_trains_and_publishes_update(
    tmp_path: Path,
):
    config = make_config(tmp_path)

    daemon = P2PNodeDaemon(config)

    daemon.kubo = FakeKuboClient()

    daemon.trainer = FakeTrainer()

    daemon.trainer.unload = lambda: None

    daemon.peer_id = daemon.kubo.peer_id

    await daemon._execute_round(
        round_number=3,
        model_version="traffic-vlm-v1",
        base_weights_cid="bafy-base-weights",
    )

    assert daemon.kubo.downloaded[0][0] == "bafy-shard-0"

    assert daemon.kubo.downloaded[1][0] == "bafy-base-weights"

    assert len(daemon.kubo.uploaded) == 1

    assert len(daemon.kubo.published) == 1

    key, record = daemon.kubo.published[0]

    assert key == ("/p2p-train/lora/traffic-vlm-v1/" "round-3/peer-12D3KooTestPeer")

    assert record["round_number"] == 3

    assert record["model_version"] == ("traffic-vlm-v1")

    assert record["update_cid"] == ("bafy-local-lora-update")

    assert record["parent_weights_cid"] == ("bafy-base-weights")

    assert record["contributor_peer_id"] == ("12D3KooTestPeer")

    assert record["sample_count"] == 1

    assert record["loss_metric"] == 0.25

    assert daemon.last_loss == 0.25

    assert 3 in daemon.completed_rounds

    assert daemon.current_status == ("waiting_aggregation")

    trainer_call = daemon.trainer.calls[0]

    assert trainer_call["steps"] == 2

    assert trainer_call["batch_size"] == 1

    assert trainer_call["learning_rate"] == 0.001


@pytest.mark.asyncio
async def test_execute_round_skips_when_no_shard_assigned(
    tmp_path: Path,
):
    config = make_config(tmp_path)

    daemon = P2PNodeDaemon(config)

    class NoShardKubo(FakeKuboClient):
        async def dht_get(self, key: str):
            return None

    daemon.kubo = NoShardKubo()

    daemon.trainer = FakeTrainer()

    await daemon._execute_round(
        round_number=1,
        model_version="traffic-vlm-v1",
        base_weights_cid="init",
    )

    assert daemon.trainer.calls == []

    assert daemon.kubo.published == []

    assert daemon.kubo.uploaded == []


import aresponses


@pytest.mark.asyncio
async def test_register_node_http_level(
    aresponses,
    tmp_path: Path,
):
    config = make_config(tmp_path)

    daemon = P2PNodeDaemon(config)

    daemon.kubo = FakeKuboClient()

    aresponses.add(
        "control-plane.test",
        "/p2p/nodes/register",
        "POST",
        aresponses.Response(
            status=201,
        ),
    )

    await daemon.register_node()

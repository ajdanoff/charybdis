"""P2P training node daemon."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import logging
import os
import signal
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
import torch
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
)
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
)
from safetensors.torch import (
    load_file,
    save_file,
)
from torch.utils.data import (
    DataLoader,
    Dataset,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

logging.basicConfig(
    level=logging.INFO,
    format=("%(asctime)s [%(levelname)s] " "%(name)s: %(message)s"),
)

logger = logging.getLogger(
    "p2p-node-daemon",
)


@dataclass
class NodeConfig:

    access_token: str = os.getenv(
        "NODE_ACCESS_TOKEN",
        "",
    )

    cpu_dtype: str = os.getenv(
        "CPU_DTYPE",
        "float32",
    )

    control_plane_url: str = os.getenv(
        "CONTROL_PLANE_URL",
        "http://127.0.0.1:8000",
    )

    ipfs_rpc_url: str = os.getenv(
        "IPFS_RPC_URL",
        "http://127.0.0.1:5001/api/v0",
    )

    enrollment_token: str = os.getenv(
        "NODE_ENROLLMENT_TOKEN",
        "",
    )

    listen_port: int = int(os.getenv("NODE_LISTEN_PORT", "31337"))

    base_model_name: str = os.getenv(
        "BASE_MODEL_NAME",
        "Qwen/Qwen2.5-1.5B",
    )

    work_dir: Path = Path(
        os.getenv(
            "NODE_WORK_DIR",
            "/tmp/p2p_node_work",
        )
    )

    heartbeat_interval_sec: int = int(
        os.getenv(
            "HEARTBEAT_INTERVAL_SEC",
            "25",
        )
    )

    poll_interval_sec: int = int(
        os.getenv(
            "POLL_INTERVAL_SEC",
            "10",
        )
    )

    local_steps_per_round: int = int(
        os.getenv(
            "LOCAL_STEPS_PER_ROUND",
            "10",
        )
    )

    batch_size: int = int(
        os.getenv(
            "BATCH_SIZE",
            "2",
        )
    )

    learning_rate: float = float(
        os.getenv(
            "LEARNING_RATE",
            "2e-4",
        )
    )

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class JsonlTextDataset(Dataset):
    """Reads JSONL training shards with `text` or prompt/completion fields."""

    def __init__(
        self,
        file_path: Path,
        tokenizer: Any,
        max_length: int = 512,
    ) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []

        with file_path.open(
            "r",
            encoding="utf-8",
        ) as shard_file:
            for line in shard_file:
                line = line.strip()

                if not line:
                    continue

                try:
                    record = json.loads(
                        line,
                    )
                except json.JSONDecodeError:
                    logger.warning(
                        "Skipping invalid JSONL line.",
                    )

                    continue

                text = record.get("text")

                if not text:
                    text = record.get("prompt", "") + record.get(
                        "completion",
                        "",
                    )

                if not text:
                    continue

                encoded = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_length,
                    padding="max_length",
                    return_tensors="pt",
                )

                input_ids = encoded["input_ids"].squeeze(0)

                attention_mask = encoded["attention_mask"].squeeze(0)

                labels = input_ids.clone()

                labels[attention_mask == 0] = -100

                self.samples.append(
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "labels": labels,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, torch.Tensor]:
        return self.samples[index]


class KuboNodeClient:
    """RPC client for a local Kubo IPFS sidecar."""

    def __init__(
        self,
        rpc_url: str,
    ) -> None:
        self.rpc_url = rpc_url.rstrip("/")

        self._session: aiohttp.ClientSession | None = None

    async def _get_session(
        self,
    ) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=300,
                ),
            )

        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def get_identity(
        self,
    ) -> tuple[str, list[str]]:
        session = await self._get_session()

        async with session.post(
            f"{self.rpc_url}/id",
        ) as response:
            response.raise_for_status()

            payload = await response.json()

        return (
            payload["ID"],
            payload.get(
                "Addresses",
                [],
            ),
        )

    async def dht_get(
        self,
        key: str,
    ) -> dict[str, Any] | None:
        session = await self._get_session()

        try:
            async with session.post(
                f"{self.rpc_url}/dht/get",
                params={"arg": key},
            ) as response:
                if response.status != 200:
                    return None

                text = await response.text()

            for line in text.splitlines():
                if not line.strip():
                    continue

                event = json.loads(line)

                if event.get("Type") == 5 and "Extra" in event:
                    return json.loads(
                        event["Extra"],
                    )
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "DHT get miss for %s: %s",
                key,
                exc,
            )

        return None

    async def dht_put(
        self,
        key: str,
        payload: dict[str, Any],
    ) -> bool:
        session = await self._get_session()

        value = json.dumps(
            payload,
            separators=(",", ":"),
        )

        async with session.post(
            f"{self.rpc_url}/dht/put",
            params={
                "arg": key,
                "value": value,
            },
        ) as response:
            return response.status == 200

    async def download_cid(
        self,
        cid: str,
        destination: Path,
    ) -> Path:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        session = await self._get_session()

        temporary_path = destination.with_suffix(
            destination.suffix + ".part",
        )

        try:
            async with session.post(
                f"{self.rpc_url}/cat",
                params={"arg": cid},
            ) as response:
                response.raise_for_status()

                with temporary_path.open(
                    "wb",
                ) as output_file:
                    async for chunk in response.content.iter_chunked(
                        1024 * 1024,
                    ):
                        output_file.write(
                            chunk,
                        )

            temporary_path.replace(
                destination,
            )
        except Exception:
            temporary_path.unlink(
                missing_ok=True,
            )

            raise

        return destination

    async def upload_file(
        self,
        file_path: Path,
    ) -> str:
        session = await self._get_session()

        form = aiohttp.FormData()

        with file_path.open("rb") as artifact:
            form.add_field(
                "file",
                artifact,
                filename=file_path.name,
                content_type=("application/octet-stream"),
            )

            async with session.post(
                f"{self.rpc_url}/add",
                params={
                    "cid-version": "1",
                    "pin": "true",
                    "quiet": "true",
                },
                data=form,
            ) as response:
                response.raise_for_status()

                result = await response.json()

        cid = result["Hash"]

        async with session.post(
            f"{self.rpc_url}/routing/provide",
            params={"arg": cid},
        ) as response:
            response.raise_for_status()

        return cid


class LoRATrainerEngine:
    """Loads a base causal LM lazily and performs one local LoRA training round."""

    def __init__(
        self,
        base_model_name: str,
        device: str,
        cpu_dtype: str = "float32",
    ) -> None:
        self.base_model_name = base_model_name
        self.device = device
        self.cpu_dtype = cpu_dtype

        self.tokenizer = None
        self.model = None

    @property
    def dtype(self):
        if self.device == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16

            return torch.float16

        if self.cpu_dtype == "bfloat16":
            return torch.bfloat16

        return torch.float32

    def initialize(self) -> None:
        if self.model is not None:
            return

        logger.info(
            "Loading base model %s on %s (%s).",
            self.base_model_name,
            self.device,
            self.dtype,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=self.dtype,
            device_map=("auto" if self.device == "cuda" else None),
        )

        if self.device != "cuda":
            base_model.to(self.device)

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "v_proj",
            ],
        )

        self.model = get_peft_model(
            base_model,
            lora_config,
        )

        logger.info(
            "LoRA adapters initialized.",
        )

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(
            "LoRA trainer unloaded.",
        )

    def train_round(
        self,
        base_lora_path: Path | None,
        shard_path: Path,
        output_lora_path: Path,
        steps: int,
        batch_size: int,
        learning_rate: float,
    ) -> tuple[float, int]:
        if self.model is None or self.tokenizer is None:
            self.initialize()

        # ... остальной существующий код train_round ...
        if base_lora_path is not None and base_lora_path.exists():
            state_dict = load_file(
                str(base_lora_path),
                device=self.device,
            )

            self.model.load_state_dict(
                state_dict,
                strict=False,
            )

        dataset = JsonlTextDataset(
            shard_path,
            self.tokenizer,
        )

        if len(dataset) == 0:
            raise ValueError(
                "Shard contains no valid samples: " f"{shard_path}",
            )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.AdamW(
            [
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ],
            lr=learning_rate,
        )

        self.model.train()

        total_loss = 0.0
        completed_steps = 0

        data_iterator = iter(loader)

        for _ in range(steps):
            try:
                batch = next(
                    data_iterator,
                )
            except StopIteration:
                data_iterator = iter(
                    loader,
                )

                batch = next(
                    data_iterator,
                )

            optimizer.zero_grad()

            batch = {key: value.to(self.device) for key, value in batch.items()}

            outputs = self.model(**batch)

            loss = outputs.loss

            loss.backward()

            optimizer.step()

            total_loss += float(
                loss.item(),
            )

            completed_steps += 1

        average_loss = total_loss / max(
            1,
            completed_steps,
        )

        lora_state = {
            key: value.detach().cpu()
            for key, value in self.model.state_dict().items()
            if "lora_" in key
        }

        output_lora_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_file(
            lora_state,
            str(output_lora_path),
            metadata={
                "format": "pt",
                "artifact_type": ("lora_update"),
            },
        )

        return (
            average_loss,
            len(dataset),
        )


class P2PNodeDaemon:
    """Registers the node, sends heartbeats and executes assigned training rounds."""

    def __init__(
        self,
        config: NodeConfig,
    ) -> None:
        self.config = config

        self.kubo = KuboNodeClient(
            config.ipfs_rpc_url,
        )

        self.trainer = LoRATrainerEngine(
            config.base_model_name,
            config.device,
            config.cpu_dtype,
        )
        self._private_key = None
        self.public_key_hex = ""

        self.peer_id = ""
        self.multiaddrs: list[str] = []

        self.completed_rounds: set[int] = set()

        self.current_status = "idle"
        self.last_loss = None

        self._stop_event = asyncio.Event()

        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=("lora-trainer"),
        )

    def _collect_hardware_specs(
        self,
    ) -> dict[str, Any]:
        specs: dict[str, Any] = {
            "device": self.config.device,
            "cpu_count": os.cpu_count() or 1,
            "vram_mb": 0,
            "gpu_name": "cpu",
        }

        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(
                0,
            )

            specs["gpu_name"] = properties.name

            specs["vram_mb"] = int(properties.total_memory / (1024 * 1024))

        return specs

    def _control_plane_headers(
        self,
    ) -> dict[str, str]:
        headers: dict[str, str] = {}

        if self.config.access_token:
            headers["Authorization"] = f"Bearer {self.config.access_token}"

        return headers

    def _load_or_create_ed25519_keypair(
        self,
    ) -> tuple[Ed25519PrivateKey, str]:
        key_path = self.config.work_dir / "node_ed25519_private.key"

        self.config.work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if key_path.exists():
            private_bytes = key_path.read_bytes()

            private_key = Ed25519PrivateKey.from_private_bytes(
                private_bytes,
            )
        else:
            private_key = Ed25519PrivateKey.generate()

            private_bytes = private_key.private_bytes(
                encoding=(serialization.Encoding.Raw),
                format=(serialization.PrivateFormat.Raw),
                encryption_algorithm=(serialization.NoEncryption()),
            )

            key_path.write_bytes(private_bytes)

            key_path.chmod(0o600)

        public_key_hex = (
            private_key.public_key()
            .public_bytes(
                encoding=(serialization.Encoding.Raw),
                format=(serialization.PublicFormat.Raw),
            )
            .hex()
        )

        return (
            private_key,
            public_key_hex,
        )

    async def register_node(self) -> None:
        (
            self.peer_id,
            self.multiaddrs,
        ) = await self.kubo.get_identity()

        logger.info(
            "Kubo identity resolved: peer_id=%s",
            self.peer_id,
        )

        (
            self._private_key,
            self.public_key_hex,
        ) = self._load_or_create_ed25519_keypair()

        primary_multiaddr = (
            self.multiaddrs[0]
            if self.multiaddrs
            else ("/ip4/127.0.0.1/tcp/4001/p2p/" f"{self.peer_id}")
        )

        payload = {
            "enrollment_token": (self.config.enrollment_token),
            "peer_id": self.peer_id,
            "multiaddr": primary_multiaddr,
            "multiaddrs": (self.multiaddrs or [primary_multiaddr]),
            "public_key": (self.public_key_hex),
            "public_ip": os.getenv("NODE_PUBLIC_IP", "127.0.0.1"),
            "port": self.config.listen_port,
            "hardware_specs": (self._collect_hardware_specs()),
        }

        headers = self._control_plane_headers()

        try:
            async with aiohttp.ClientSession(
                headers=headers,
            ) as session, session.post(
                f"{self.config.control_plane_url}/p2p/nodes/register",
                json=payload,
            ) as response:
                if response.status not in (
                    200,
                    201,
                ):
                    error = await response.text()

                    raise RuntimeError(
                        "Node registration failed " f"({response.status}): {error}"
                    )
        except Exception:
            await self.kubo.close()

            raise

        logger.info(
            "Node registered with control plane.",
        )

    async def _heartbeat_loop(
        self,
    ) -> None:
        while not self._stop_event.is_set():
            try:
                (
                    _,
                    addresses,
                ) = await self.kubo.get_identity()

                self.multiaddrs = addresses

                metrics = {
                    "state": (self.current_status),
                    "vram_allocated_mb": (
                        int(
                            torch.cuda.memory_allocated(
                                0,
                            )
                            / (1024 * 1024)
                        )
                        if torch.cuda.is_available()
                        else 0
                    ),
                }
                if self.last_loss is not None:
                    metrics["last_loss"] = float(self.last_loss)

                headers = self._control_plane_headers()

                async with aiohttp.ClientSession(  # noqa: SIM117
                    headers=headers,
                ) as session:
                    async with session.post(
                        f"{self.config.control_plane_url}/p2p/nodes/{self.peer_id}/heartbeat",
                        json={
                            "multiaddrs": self.multiaddrs,
                            "metrics": metrics,
                            "status": "online",
                        },
                    ) as response:
                        if response.status != 200:
                            logger.warning(
                                "Heartbeat returned status %s.",
                                response.status,
                            )
            except Exception:
                logger.exception(
                    "Heartbeat failed.",
                )

            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=(self.config.heartbeat_interval_sec),
                )
            except TimeoutError:
                pass

    async def _find_assigned_shard(
        self,
        dataset_name: str = "default",
    ) -> dict[str, Any] | None:
        for shard_index in range(64):
            manifest = await self.kubo.dht_get(
                f"/p2p-train/datasets/{dataset_name}/shard-{shard_index}",
            )

            if manifest is None:
                break

            if self.peer_id in manifest.get(
                "provider_peer_ids",
                [],
            ):
                return manifest

        return None

    async def _training_loop(
        self,
    ) -> None:
        while not self._stop_event.is_set():
            try:
                async with aiohttp.ClientSession() as session:  # noqa: SIM117
                    async with session.get(
                        f"{self.config.control_plane_url}/p2p/status",
                    ) as response:
                        if response.status != 200:
                            await asyncio.sleep(
                                self.config.poll_interval_sec,
                            )

                            continue

                        status = await response.json()

                active_round = status.get(
                    "active_round",
                )

                if not active_round:
                    self.current_status = "idle"

                    await asyncio.sleep(
                        self.config.poll_interval_sec,
                    )

                    continue

                round_number = int(active_round["round_number"])

                if (
                    active_round["status"] == "in_progress"
                    and round_number not in self.completed_rounds
                ):
                    await self._execute_round(
                        round_number=round_number,
                        model_version=active_round["model_version"],
                        base_weights_cid=active_round["base_weights_cid"],
                    )
            except Exception:
                logger.exception(
                    "Training loop failed.",
                )

                self.current_status = "error"

            await asyncio.sleep(
                self.config.poll_interval_sec,
            )

    async def _execute_round(
        self,
        round_number: int,
        model_version: str,
        base_weights_cid: str,
    ) -> None:
        shard_manifest = await self._find_assigned_shard()

        if shard_manifest is None:
            logger.debug(
                "No shard assigned to %s for round %s.",
                self.peer_id,
                round_number,
            )

            return

        self.current_status = f"training_round_{round_number}"

        logger.info(
            "Starting round %s with shard CID %s.",
            round_number,
            shard_manifest["shard_cid"],
        )

        self.config.work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tempfile.TemporaryDirectory(
            dir=self.config.work_dir,
        ) as temporary_directory:
            temporary_path = Path(
                temporary_directory,
            )

            shard_file = await self.kubo.download_cid(
                shard_manifest["shard_cid"],
                temporary_path / "shard.jsonl",
            )

            base_lora_file = None

            if base_weights_cid and base_weights_cid != "init":
                base_lora_file = await self.kubo.download_cid(
                    base_weights_cid,
                    temporary_path / "base_adapter.safetensors",
                )

            output_lora_file = temporary_path / (
                f"lora_r{round_number}_" f"{self.peer_id}.safetensors"
            )

            try:
                loop = asyncio.get_running_loop()

                average_loss, sample_count = await loop.run_in_executor(
                    self._executor,
                    self.trainer.train_round,
                    base_lora_file,
                    shard_file,
                    output_lora_file,
                    self.config.local_steps_per_round,
                    self.config.batch_size,
                    self.config.learning_rate,
                )

                update_cid = await self.kubo.upload_file(
                    output_lora_file,
                )

                update_record = {
                    "round_number": round_number,
                    "model_version": model_version,
                    "update_cid": update_cid,
                    "parent_weights_cid": base_weights_cid,
                    "contributor_peer_id": self.peer_id,
                    "sample_count": sample_count,
                    "loss_metric": average_loss,
                    "created_at": datetime.now(
                        UTC,
                    ).timestamp(),
                }

                dht_key = (
                    "/p2p-train/lora/"
                    f"{model_version}/"
                    f"round-{round_number}/"
                    f"peer-{self.peer_id}"
                )

                published = await self.kubo.dht_put(
                    dht_key,
                    update_record,
                )

                if not published:
                    raise RuntimeError(
                        "Failed to publish LoRA update to DHT.",
                    )

            finally:
                self.trainer.unload()

        self.last_loss = average_loss

        self.completed_rounds.add(
            round_number,
        )

        self.current_status = "waiting_aggregation"

        logger.info(
            "Round %s finished: loss=%.4f update_cid=%s",
            round_number,
            average_loss,
            update_cid,
        )

    async def run(self) -> None:
        self.config.work_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        await self.register_node()

        heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(),
        )

        training_task = asyncio.create_task(
            self._training_loop(),
        )

        await self._stop_event.wait()

        heartbeat_task.cancel()
        training_task.cancel()

        await asyncio.gather(
            heartbeat_task,
            training_task,
            return_exceptions=True,
        )

        self._executor.shutdown(
            wait=True,
        )

        await self.kubo.close()

        logger.info(
            "P2P node daemon shut down cleanly.",
        )

    def stop(self) -> None:
        self._stop_event.set()


async def main() -> None:
    config = NodeConfig()

    if not config.enrollment_token:
        raise RuntimeError(
            "NODE_ENROLLMENT_TOKEN environment " "variable is required",
        )

    daemon = P2PNodeDaemon(config)

    loop = asyncio.get_running_loop()

    for signal_number in (
        signal.SIGINT,
        signal.SIGTERM,
    ):
        loop.add_signal_handler(
            signal_number,
            daemon.stop,
        )

    await daemon.run()


if __name__ == "__main__":
    asyncio.run(main())

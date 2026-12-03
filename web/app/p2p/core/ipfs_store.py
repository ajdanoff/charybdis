"""Kubo (IPFS) artifact store for LoRA checkpoints and dataset shards."""

from __future__ import annotations

import logging
from pathlib import Path

import aiohttp

logger = logging.getLogger(__name__)


class ArtifactStoreError(Exception):
    """Base exception for IPFS artifact store operations."""


class ArtifactUploadError(ArtifactStoreError):
    """Raised when an artifact cannot be uploaded to IPFS."""


class ArtifactDownloadError(ArtifactStoreError):
    """Raised when an artifact cannot be downloaded from IPFS."""


class InvalidCIDError(ArtifactStoreError):
    """Raised when a CID has an unsupported format."""


class KuboArtifactStore:
    """Client for storing and retrieving artifacts through Kubo RPC."""

    def __init__(
        self,
        rpc_url: str = ("http://127.0.0.1:5001/api/v0"),
        timeout_seconds: int = 300,
    ) -> None:
        self.rpc_url = rpc_url.rstrip("/")
        self.timeout = aiohttp.ClientTimeout(
            total=timeout_seconds,
        )

    async def upload_file(
        self,
        file_path: Path,
        pin: bool = True,
    ) -> str:
        """Upload a file to IPFS, optionally pin it, and return its CIDv1."""

        file_path = Path(file_path)

        if not file_path.is_file():
            raise ArtifactUploadError(
                "Artifact file does not exist: " f"{file_path}",
            )

        params = {
            "cid-version": "1",
            "pin": str(pin).lower(),
            "quiet": "true",
        }

        form = aiohttp.FormData()

        with file_path.open("rb") as artifact_file:  # noqa: ASYNC230
            form.add_field(
                "file",
                artifact_file,
                filename=file_path.name,
                content_type=("application/octet-stream"),
            )

            try:
                async with (
                    aiohttp.ClientSession(
                        timeout=self.timeout,
                    ) as session,
                    session.post(
                        f"{self.rpc_url}/add",
                        params=params,
                        data=form,
                    ) as response,
                ):
                    if response.status != 200:
                        error_body = await response.text()

                        raise ArtifactUploadError(
                            "IPFS upload failed with "
                            f"status {response.status}: "
                            f"{error_body}",
                        )

                    payload = await response.json()

            except aiohttp.ClientError as exc:
                raise ArtifactUploadError(
                    "IPFS upload request failed: " f"{exc}",
                ) from exc

        cid = payload.get("Hash")

        if not cid:
            raise ArtifactUploadError(
                "IPFS response does not contain a CID.",
            )

        self._validate_cid(cid)

        logger.info(
            "Uploaded %s to IPFS: cid=%s",
            file_path.name,
            cid,
        )

        return cid

    async def download_file(
        self,
        cid: str,
        destination_path: Path,
    ) -> Path:
        """Stream an IPFS artifact to a local file."""

        self._validate_cid(cid)

        destination_path = Path(
            destination_path,
        )

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = destination_path.with_suffix(
            destination_path.suffix + ".part",
        )

        try:
            async with (
                aiohttp.ClientSession(
                    timeout=self.timeout,
                ) as session,
                session.post(
                    f"{self.rpc_url}/cat",
                    params={"arg": cid},
                ) as response,
            ):
                if response.status != 200:
                    error_body = await response.text()

                    raise ArtifactDownloadError(
                        "IPFS download failed with "
                        f"status {response.status}: "
                        f"{error_body}",
                    )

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
                destination_path,
            )

        except aiohttp.ClientError as exc:
            temporary_path.unlink(
                missing_ok=True,
            )

            raise ArtifactDownloadError(
                "IPFS download request failed: " f"{exc}",
            ) from exc

        except Exception:
            temporary_path.unlink(
                missing_ok=True,
            )

            raise

        logger.info(
            "Downloaded IPFS artifact: cid=%s path=%s",
            cid,
            destination_path,
        )

        return destination_path

    async def unpin(
        self,
        cid: str,
    ) -> bool:
        """Remove a local pin to reclaim storage for obsolete artifacts."""

        self._validate_cid(cid)

        try:
            async with (
                aiohttp.ClientSession(
                    timeout=self.timeout,
                ) as session,
                session.post(
                    f"{self.rpc_url}/pin/rm",
                    params={"arg": cid},
                ) as response,
            ):
                return response.status == 200
        except aiohttp.ClientError as exc:
            logger.warning(
                "IPFS unpin failed: cid=%s error=%s",
                cid,
                exc,
            )

            return False

    async def pin_status(
        self,
        cid: str,
    ) -> bool:
        """Return True when the CID is pinned locally."""

        self._validate_cid(cid)

        try:
            async with (
                aiohttp.ClientSession(
                    timeout=self.timeout,
                ) as session,
                session.post(
                    f"{self.rpc_url}/pin/ls",
                    params={"arg": cid},
                ) as response,
            ):
                return response.status == 200
        except aiohttp.ClientError as exc:
            logger.warning(
                "IPFS pin status check failed: cid=%s error=%s",
                cid,
                exc,
            )

            return False

    @staticmethod
    def _validate_cid(
        cid: str,
    ) -> None:
        if not cid:
            raise InvalidCIDError(
                "CID is empty.",
            )

        cid = cid.strip()

        if cid.startswith("ipfs://"):
            cid = cid.removeprefix(
                "ipfs://",
            )

        if "/" in cid:
            raise InvalidCIDError(
                "CID must not contain path separators.",
            )

        if len(cid) < 16:
            raise InvalidCIDError(
                "CID is too short.",
            )

        if not cid.startswith(
            (
                "Qm",
                "bafy",
                "bafk",
                "bafk",
                "b",
            )
        ):
            raise InvalidCIDError(
                "Unsupported CID format: " f"{cid[:12]}...",
            )

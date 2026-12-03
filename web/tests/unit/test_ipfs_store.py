from pathlib import Path

import pytest
from web.app.p2p.core.ipfs_store import (
    ArtifactUploadError,
    InvalidCIDError,
    KuboArtifactStore,
)


def test_invalid_cid_is_rejected():
    store = KuboArtifactStore()

    with pytest.raises(InvalidCIDError):
        store._validate_cid("")

    with pytest.raises(InvalidCIDError):
        store._validate_cid("../etc/passwd")


def test_valid_cid_passes_validation():
    store = KuboArtifactStore()

    store._validate_cid(
        "bafybeigdyrzt5sfp7udm7hu76uh7y26nf3efuylqabf3oclgtqy55fbzdi",
    )


@pytest.mark.asyncio
async def test_upload_missing_file_raises_error(
    tmp_path: Path,
):
    store = KuboArtifactStore()

    with pytest.raises(ArtifactUploadError):
        await store.upload_file(
            tmp_path / "missing.bin",
        )

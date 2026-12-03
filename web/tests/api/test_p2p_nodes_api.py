import pytest
from web.app.p2p.schemas.registry import NodeRegisterRequest
from pydantic import ValidationError


def test_register_p2p_node(client, auth_headers):
    headers, registration = auth_headers

    response = client.post(
        "/p2p/nodes/register",
        headers=headers,
        json={
            "enrollment_token": registration["node_enrollment_token"],
            "peer_id": "12D3KooWTestPeer0001",
            "multiaddr": "/ip4/127.0.0.1/tcp/31337",
            "public_key": "a" * 64,
            "public_ip": "127.0.0.1",
            "port": 31337,
            "hardware_specs": {
                "gpu_vram_mb": 8192,
                "cpu_cores": 8,
                "ram_mb": 16384,
            },
            "capabilities": {
                "lora_training": True,
                "vlm_inference": True,
            },
        },
    )

    print("STATUS:", response.status_code)
    print("BODY:", response.json())

    assert response.status_code == 201

    payload = response.json()

    assert payload["peer_id"] == "12D3KooWTestPeer0001"
    assert payload["status"] == "online"


def test_register_node_with_invalid_token_returns_401(
    client,
    auth_headers,
):
    headers, _ = auth_headers

    response = client.post(
        "/p2p/nodes/register",
        headers=headers,
        json={
            "enrollment_token": "invalid-token",
            "peer_id": "12D3KooWTestPeer0001",
            "multiaddr": "/ip4/127.0.0.1/tcp/31337",
            "public_key": "a" * 64,
            "port": 31337,
        },
    )

    assert response.status_code == 401


def test_heartbeat_updates_node_status(
    client,
    auth_headers,
):
    headers, registration = auth_headers

    register_response = client.post(
        "/p2p/nodes/register",
        headers=headers,
        json={
            "enrollment_token": registration["node_enrollment_token"],
            "peer_id": "12D3KooWTestPeer0001",
            "multiaddr": "/ip4/127.0.0.1/tcp/31337",
            "public_key": "a" * 64,
            "port": 31337,
        },
    )

    assert register_response.status_code == 201

    heartbeat_response = client.post(
        "/p2p/nodes/12D3KooWTestPeer0001/heartbeat",
        headers=headers,
        json={
            "hardware_specs": {
                "gpu_vram_mb": 8192,
                "cpu_cores": 8,
                "ram_mb": 16384,
            },
            "status": "online",
        },
    )

    assert heartbeat_response.status_code == 200

    payload = heartbeat_response.json()

    assert payload["status"] == "online"
    assert payload["last_heartbeat"] is not None


def test_node_register_request_requires_multiaddr():
    with pytest.raises(ValidationError):
        NodeRegisterRequest(
            enrollment_token="token",
            peer_id="12D3KooWTestPeer0001",
            port=31337,
        )

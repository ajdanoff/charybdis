def test_full_registration_and_node_flow(client):
    register_response = client.post(
        "/auth/register",
        json={
            "email": "flow@example.com",
            "username": "flow",
            "password": "StrongPassword123",
        },
    )

    assert register_response.status_code == 201

    registration = register_response.json()

    headers = {"Authorization": (f"Bearer {registration['access_token']}")}

    node_response = client.post(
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

    assert node_response.status_code == 201

    enrollment_reuse_response = client.post(
        "/p2p/nodes/register",
        headers=headers,
        json={
            "enrollment_token": registration["node_enrollment_token"],
            "peer_id": "12D3KooWTestPeer0001",
            "multiaddr": "/ip4/127.0.0.1/tcp/31338",
            "public_key": "a" * 64,
            "port": 31338,
        },
    )

    assert enrollment_reuse_response.status_code == 401

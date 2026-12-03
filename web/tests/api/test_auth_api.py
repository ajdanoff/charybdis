def test_register_user_returns_tokens(client):
    response = client.post(
        "/auth/register",
        json={
            "email": "user@example.com",
            "username": "user",
            "password": "StrongPassword123",
        },
    )

    assert response.status_code == 201

    payload = response.json()

    assert payload["access_token"]
    assert payload["node_enrollment_token"]
    assert payload["user_id"]


def test_register_duplicate_email_returns_409(client):
    payload = {
        "email": "duplicate@example.com",
        "username": "duplicate",
        "password": "StrongPassword123",
    }

    first = client.post(
        "/auth/register",
        json=payload,
    )

    second = client.post(
        "/auth/register",
        json=payload,
    )

    assert first.status_code == 201
    assert second.status_code == 409


def test_login_returns_access_token(client):
    client.post(
        "/auth/register",
        json={
            "email": "login@example.com",
            "username": "login",
            "password": "StrongPassword123",
        },
    )

    response = client.post(
        "/auth/login",
        json={
            "email": "login@example.com",
            "password": "StrongPassword123",
        },
    )

    assert response.status_code == 200
    assert response.json()["access_token"]

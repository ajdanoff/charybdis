import pytest

from web.app.p2p.core.security import (
    InvalidTokenError,
    TokenTypeMismatchError,
    create_access_token,
    create_node_enrollment_token,
    decode_access_token,
    decode_node_enrollment_token,
    get_password_hash,
    hash_token_value,
    validate_password_strength,
    verify_password,
)


def test_password_hash_and_verify():
    password = "StrongPassword123"
    hashed = get_password_hash(password)

    assert hashed != password
    assert verify_password(password, hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_password_policy_rejects_short_password():
    with pytest.raises(ValueError):
        validate_password_strength("short1")


def test_password_policy_rejects_missing_digit():
    with pytest.raises(ValueError):
        validate_password_strength("NoDigitsPassword")


def test_access_token_contains_expected_claims():
    token = create_access_token("user-id")

    payload = decode_access_token(token)

    assert payload["sub"] == "user-id"
    assert payload["type"] == "access"
    assert payload["iss"] == "traffic-homography-tracker"
    assert payload["aud"] == "traffic-p2p"


def test_node_enrollment_token_has_jti():
    token, jti_hash, expires_at = create_node_enrollment_token("user-id")

    payload = decode_node_enrollment_token(token)

    assert payload["type"] == "node_enrollment"
    assert payload["sub"] == "user-id"
    assert payload["jti"]
    assert hash_token_value(payload["jti"]) == jti_hash
    assert expires_at is not None


def test_access_token_cannot_be_used_as_enrollment_token():
    access_token = create_access_token("user-id")

    with pytest.raises(TokenTypeMismatchError):
        decode_node_enrollment_token(access_token)


def test_invalid_token_is_rejected():
    with pytest.raises(InvalidTokenError):
        decode_access_token("not-a-jwt")

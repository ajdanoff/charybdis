"""Security utilities for P2P authentication and node enrollment."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

from jose import JWTError, jwt
from passlib.context import CryptContext

from web.app.config import settings


class SecurityError(Exception):
    """Base security exception."""


class InvalidTokenError(SecurityError):
    """Raised when a JWT is malformed, invalid or expired."""


class TokenTypeMismatchError(InvalidTokenError):
    """Raised when a JWT has an unexpected token type."""


class EnrollmentTokenAlreadyUsedError(SecurityError):
    """Raised when a one-time node enrollment token is reused."""


pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
)

ACCESS_TOKEN_TYPE = "access"
NODE_ENROLLMENT_TOKEN_TYPE = "node_enrollment"


def utcnow() -> datetime:
    return datetime.now(UTC)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""

    return pwd_context.verify(
        plain_password,
        hashed_password,
    )


def get_password_hash(password: str) -> str:
    """Hash a plaintext password using bcrypt."""

    return pwd_context.hash(password)


def validate_password_strength(password: str) -> None:
    """Apply a minimal password policy.

    Replace or extend this with a password blacklist, zxcvbn scoring,
    or an external password-policy service if required.
    """

    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")

    if not any(character.isalpha() for character in password):
        raise ValueError("Password must contain at least one letter.")

    if not any(character.isdigit() for character in password):
        raise ValueError("Password must contain at least one digit.")


def _create_token(
    subject: str,
    token_type: str,
    expires_delta: timedelta,
    additional_claims: dict[str, Any] | None = None,
) -> str:
    now = utcnow()

    payload: dict[str, Any] = {
        "sub": subject,
        "type": token_type,
        "iat": now,
        "nbf": now,
        "exp": now + expires_delta,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
    }

    if additional_claims:
        payload.update(additional_claims)

    return jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )


def create_access_token(
    subject: str | Any,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a short-lived user access JWT."""

    return _create_token(
        subject=str(subject),
        token_type=ACCESS_TOKEN_TYPE,
        expires_delta=(
            expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
        ),
    )


def create_node_enrollment_token(
    user_id: str | Any,
) -> tuple[str, str, datetime]:
    """Create a short-lived, one-time node enrollment token.

    Returns:
        A tuple containing:
        - the signed JWT;
        - the SHA-256 hash of its JTI;
        - its expiration timestamp.
    """

    now = utcnow()

    expires_at = now + timedelta(minutes=settings.node_enrollment_token_expire_minutes)

    jti = secrets.token_urlsafe(32)

    token = _create_token(
        subject=str(user_id),
        token_type=NODE_ENROLLMENT_TOKEN_TYPE,
        expires_delta=expires_at - now,
        additional_claims={
            "jti": jti,
        },
    )

    jti_hash = hash_token_value(jti)

    return token, jti_hash, expires_at


def hash_token_value(value: str) -> str:
    """Hash a token identifier before persisting it."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def constant_time_equals(
    left: str,
    right: str,
) -> bool:
    """Compare two secret-derived strings without timing leaks."""

    return hmac.compare_digest(
        left.encode("utf-8"),
        right.encode("utf-8"),
    )


def decode_token(
    token: str,
    expected_type: str = ACCESS_TOKEN_TYPE,
) -> dict[str, Any]:
    """Decode and validate a JWT.

    Raises:
        InvalidTokenError: if the token is malformed, expired or invalid.
        TokenTypeMismatchError: if the token type does not match.
    """

    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
        )
    except JWTError as exc:
        raise InvalidTokenError("Invalid or expired authentication token.") from exc

    token_type = payload.get("type")

    if token_type != expected_type:
        raise TokenTypeMismatchError("Unexpected token type.")

    subject = payload.get("sub")

    if not subject:
        raise InvalidTokenError("Token subject is missing.")

    return payload


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode an access JWT."""

    return decode_token(
        token=token,
        expected_type=ACCESS_TOKEN_TYPE,
    )


def decode_node_enrollment_token(
    token: str,
) -> dict[str, Any]:
    """Decode a node enrollment JWT."""

    return decode_token(
        token=token,
        expected_type=NODE_ENROLLMENT_TOKEN_TYPE,
    )

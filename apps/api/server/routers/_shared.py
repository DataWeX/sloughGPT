"""Shared helpers for API routers.

Extracts duplicated logic so each router stays thin.
"""

from infrastructure.auth import require_auth_if_enabled  # noqa: F401
from schemas.common import raise_error


def user_id_from_auth(auth_user: dict | None) -> str:
    """Resolve the authenticated user's ID from the auth context.

    Raises ``E_AUTH_MISSING`` (401) when no user is present.
    """
    if not auth_user:
        raise_error("Authentication required", "E_AUTH_MISSING", status_code=401)
    return str(auth_user.get("sub", "") or "")


def require_fields(payload: dict, fields: list[str]) -> None:
    """Validate that all required fields are present in a payload dict.

    Raises ``E_VALIDATION`` (422) listing missing fields.
    """
    missing = [k for k, v in ((f, payload.get(f)) for f in fields) if not v]
    if missing:
        raise_error(
            f"Missing required field(s): {', '.join(missing)}",
            "E_VALIDATION",
            status_code=422,
            details={"missing": missing},
        )


def require_valid(value: str, valid: list[str], field_name: str) -> None:
    """Validate that a value is in the allowed set.

    Raises ``E_VALIDATION`` (422) when not.
    """
    if value not in valid:
        raise_error(
            f"Unknown {field_name}: {value}",
            "E_VALIDATION",
            status_code=422,
            details={field_name: value, "valid": list(valid)},
        )

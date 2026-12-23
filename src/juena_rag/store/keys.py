"""Personal API keys for codes-mcp: issue, list, revoke, and check one.

A key is shown once, when it is issued. The ``api_keys`` table keeps only its
SHA-256 digest, so a copy of the database cannot be used to call the service.
Keys are opaque random strings rather than signed tokens, so revoking one takes
effect on the next call.

Every function takes an open psycopg connection and leaves committing to the
caller. Every time -- issuing, expiry, revocation, last use -- is
``statement_timestamp()``, not ``now()``: ``now()`` is the start of the transaction,
so on a connection already inside one it would accept a key that has since expired,
or issue one that is already expired.
Loading this module needs no database driver.
"""

import hashlib
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from juena_rag.deadline import Deadline

if TYPE_CHECKING:  # pragma: no cover - for type checkers only, never at runtime
    from psycopg import Connection

    from juena_rag.store.pgvector import Store

#: Every key starts with this, so a leaked one is recognisable in logs and scanners.
KEY_PREFIX = "juena_k_"

#: How long a key lives unless the issuer says otherwise.
DEFAULT_LIFETIME = timedelta(days=90)

#: The longest lifetime a key may be given.
MAX_LIFETIME = timedelta(days=365)

#: ``last_used_at`` is written at most this often per key, not on every call.
TOUCH_INTERVAL = timedelta(minutes=1)

# 32 random bytes, 43 URL-safe characters.
_SECRET_BYTES = 32
# The prefix and four characters: enough to tell keys apart, far too few to guess.
_DISPLAY_LENGTH = len(KEY_PREFIX) + 4
# Longer than any key this module issues; anything longer is not worth hashing.
_MAX_KEY_LENGTH = 128

# What ``issue_key`` generates as a key id: 8 random bytes in hex.
_KEY_ID = re.compile(r"[0-9a-f]{16}")

_COLUMNS = (
    "key_id, display, owner, name, created_at, expires_at, last_used_at, revoked_at"
)


@dataclass(frozen=True)
class KeyRecord:
    """One key as the table describes it, without its digest."""

    key_id: str
    display: str
    owner: str
    name: str
    created_at: datetime
    expires_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None

    def status(self, now: datetime) -> str:
        """``revoked``, ``expired`` or ``active`` at ``now``."""
        if self.revoked_at is not None:
            return "revoked"
        if self.expires_at <= now:
            return "expired"
        return "active"


@dataclass(frozen=True)
class IssuedKey:
    """A newly issued key: the only time the secret itself is available."""

    key: str = field(repr=False)
    record: KeyRecord


def hash_key(key: str) -> str:
    """The digest the table stores for ``key``, as 64 hex characters."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def is_key_id(text: str) -> bool:
    """Does ``text`` have the shape of a key id, as opposed to, say, a key?"""
    return _KEY_ID.fullmatch(text) is not None


def _label(value: str, what: str) -> str:
    """An owner or name, stripped, refused when empty or not printable on one line."""
    value = value.strip()
    if not value:
        raise ValueError(f"a key needs {what}")
    if not value.isprintable():
        raise ValueError(
            f"{what} must not contain tabs, line breaks or control characters"
        )
    return value


def issue_key(
    connection: "Connection[Any]",
    *,
    owner: str,
    name: str,
    lifetime: timedelta = DEFAULT_LIFETIME,
) -> IssuedKey:
    """Create a key for ``owner`` and store its digest.

    Args:
        connection: An open connection to a schema with the ``api_keys`` table.
        owner: Who the key belongs to, such as a sign-in name.
        name: What the owner calls it, such as "laptop - Claude Code".
        lifetime: How long until it expires.

    Returns:
        The key and its record. The key cannot be recovered afterwards.

    Raises:
        ValueError: An empty owner or name, one with control characters, or a
            lifetime that is not positive or exceeds :data:`MAX_LIFETIME`.
    """
    owner = _label(owner, "an owner")
    name = _label(name, "a name")
    if not timedelta(0) < lifetime <= MAX_LIFETIME:
        raise ValueError(
            f"a key's lifetime must be positive and at most {MAX_LIFETIME.days} days"
        )

    key = KEY_PREFIX + secrets.token_urlsafe(_SECRET_BYTES)
    row = connection.execute(
        f"""INSERT INTO api_keys
                (key_id, key_hash, display, owner, name, created_at, expires_at)
            VALUES (%s, %s, %s, %s, %s,
                    statement_timestamp(), statement_timestamp() + %s)
            RETURNING {_COLUMNS}""",
        (
            secrets.token_hex(8),
            hash_key(key),
            key[:_DISPLAY_LENGTH],
            owner,
            name,
            lifetime,
        ),
    ).fetchone()
    assert row is not None
    return IssuedKey(key=key, record=KeyRecord(*row))


def list_keys(
    connection: "Connection[Any]", *, owner: str | None = None
) -> list[KeyRecord]:
    """Every key, or one owner's, oldest first. Revoked and expired ones included."""
    if owner is not None:
        owner = owner.strip()
    rows = connection.execute(
        f"""SELECT {_COLUMNS} FROM api_keys
            WHERE %(owner)s::text IS NULL OR owner = %(owner)s
            ORDER BY created_at, key_id""",
        {"owner": owner},
    ).fetchall()
    return [KeyRecord(*row) for row in rows]


def revoke_key(connection: "Connection[Any]", key_id: str) -> bool:
    """Revoke a key from its next use on.

    Returns:
        True if it was active until now; False if no such key, or one already
        revoked or expired.
    """
    row = connection.execute(
        """UPDATE api_keys SET revoked_at = statement_timestamp()
           WHERE key_id = %s AND revoked_at IS NULL
             AND expires_at > statement_timestamp()
           RETURNING key_id""",
        (key_id,),
    ).fetchone()
    return row is not None


def authenticate(
    connection: "Connection[Any]", key: str, deadline: Deadline | None = None
) -> KeyRecord | None:
    """The record of an active key, or None for anything else.

    Unknown, malformed, expired and revoked keys all give None, so a caller cannot
    tell them apart. Records the use, at most once per :data:`TOUCH_INTERVAL`; the
    returned record shows ``last_used_at`` as it was before this call.

    Args:
        connection: An open connection to a schema with the ``api_keys`` table.
        key: The key as the client sent it.
        deadline: When each statement must stop. None means no limit.
    """
    from juena_rag.store.waits import stop_at

    if not key.startswith(KEY_PREFIX) or len(key) > _MAX_KEY_LENGTH:
        return None
    stop_at(connection, deadline)
    row = connection.execute(
        f"""SELECT {_COLUMNS} FROM api_keys
            WHERE key_hash = %s AND revoked_at IS NULL
              AND expires_at > statement_timestamp()""",
        (hash_key(key),),
    ).fetchone()
    if row is None:
        return None
    record = KeyRecord(*row)
    stop_at(connection, deadline)
    connection.execute(
        """UPDATE api_keys SET last_used_at = statement_timestamp()
           WHERE key_id = %s
             AND (last_used_at IS NULL
                  OR last_used_at < statement_timestamp() - %s)""",
        (record.key_id, TOUCH_INTERVAL),
    )
    return record


def has_key_table(store: "Store") -> bool:
    """Whether the store's database has the ``api_keys`` table.

    Args:
        store: An open store.
    """
    with store._pool.connection() as connection:
        row = connection.execute("SELECT to_regclass('api_keys')").fetchone()
    return row is not None and row[0] is not None


def authenticate_in(
    store: "Store", key: str, deadline: Deadline | None = None
) -> KeyRecord | None:
    """:func:`authenticate` on a connection borrowed from the store's pool.

    The pool commits when the connection is returned, so the last-use time is
    kept. Blocking: from async code, run it in a worker thread.

    Args:
        store: An open store.
        key: The key as the client sent it.
        deadline: When to stop waiting for the database. None means the pool's
            own timeout for a connection, and no limit on a statement.

    Raises:
        OutOfTime: If ``deadline`` passes first.
    """
    from juena_rag.store.waits import connection_until

    with connection_until(store._pool, deadline) as connection:
        return authenticate(connection, key, deadline)

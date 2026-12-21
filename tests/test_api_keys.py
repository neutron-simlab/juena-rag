"""Personal API keys -- `juena_rag.store.keys`, its table and the `keys` commands.

The tests above the divider need no database. The ones below skip themselves when
`JUENA_RAG_TEST_DSN` is unset.
"""

import os
from datetime import timedelta

import pytest

from juena_rag.service.cli import main
from juena_rag.store import (
    SchemaAlreadyApplied,
    SchemaError,
    apply_ddl,
    migrate_api_keys,
    migrate_definitions,
    read_ddl,
)
from juena_rag.store.keys import (
    KEY_PREFIX,
    IssuedKey,
    KeyRecord,
    authenticate,
    hash_key,
    issue_key,
    list_keys,
    revoke_key,
)


def test_the_fresh_ddl_creates_the_key_table():
    assert "CREATE TABLE api_keys" in read_ddl()


def test_the_digest_is_sha256_hex():
    assert hash_key("juena_k_x") == (
        "683f0090e67e3efbae8229addd2e7a916bddbee70d9741896ed94779239720fe"
    )


def test_an_issued_key_never_appears_in_its_repr():
    record = KeyRecord("id", "juena_k_abcd", "anna", "laptop", None, None, None, None)
    issued = IssuedKey(key="juena_k_secret-value", record=record)

    assert "secret-value" not in repr(issued)


def test_revoking_something_that_is_not_a_key_id_never_echoes_it(monkeypatch, capsys):
    """An operator who pastes the key itself must not see it printed back."""
    monkeypatch.delenv("JUENA_RAG_DSN", raising=False)
    secret = KEY_PREFIX + "Xq7v2N9" + "a" * 36

    assert main(["keys", "revoke", secret]) == 2
    output = capsys.readouterr()
    assert secret not in output.out + output.err
    assert "not a key id" in output.err


@pytest.mark.parametrize(
    "pasted",
    [
        ["Bearer", "{key}"],
        ["Authorization:", "Bearer", "{key}"],
        ["--owner", "{key}"],
    ],
)
def test_argument_errors_never_echo_a_key(monkeypatch, capsys, pasted):
    """argparse quotes unexpected arguments back; a key among them is redacted."""
    monkeypatch.delenv("JUENA_RAG_DSN", raising=False)
    secret = KEY_PREFIX + "Xq7v2N9" + "a" * 36

    with pytest.raises(SystemExit) as stopped:
        main(["keys", "revoke", *(part.format(key=secret) for part in pasted)])

    assert stopped.value.code == 2
    output = capsys.readouterr()
    assert "Xq7v2N9" not in output.out + output.err


@pytest.mark.parametrize("days", ["0", "366", "4000000", "ninety"])
def test_a_lifetime_outside_one_to_365_days_is_refused_before_anything_runs(
    monkeypatch, capsys, days
):
    monkeypatch.delenv("JUENA_RAG_DSN", raising=False)

    with pytest.raises(SystemExit) as stopped:
        main(["keys", "issue", "--owner", "a", "--name", "b", "--days", days])

    assert stopped.value.code == 2
    assert "--days" in capsys.readouterr().err


def test_keys_without_a_database_are_refused(monkeypatch, capsys):
    monkeypatch.delenv("JUENA_RAG_DSN", raising=False)

    assert main(["keys", "list"]) == 2
    assert "JUENA_RAG_DSN is not set" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Against a real database
# --------------------------------------------------------------------------- #


@pytest.fixture
def keyed(database):
    """The `database` connection with the full schema applied."""
    apply_ddl(database, dimension=8)
    return database


@pytest.fixture
def dsn(database):
    """A connection string onto the test's own namespace, for the CLI."""
    from psycopg.conninfo import make_conninfo

    namespace = database.execute("SELECT current_schema()").fetchone()[0]
    return make_conninfo(
        os.environ["JUENA_RAG_TEST_DSN"], options=f"-c search_path={namespace},public"
    )


def _two_table_corpus(database):
    """A database from before definitions and keys existed, with one chunk in it."""
    apply_ddl(database, dimension=8)
    database.execute("DROP TABLE definitions, api_keys")
    database.execute(
        "INSERT INTO sources (source_id, category, active_revision) "
        "VALUES ('s', 'code', 'v1')"
    )
    database.execute(
        """INSERT INTO chunks (chunk_id, source_id, source_revision, chunk_index,
               category, text, content_hash, embedding, embedding_model, schema_version)
           VALUES ('one', 's', 'v1', 0, 'code', 'preserved', 'hash',
                   '[1,2,3,4,5,6,7,8]', 'test', 1)"""
    )


def test_the_migration_keeps_the_corpus_and_refuses_a_second_run(database):
    with pytest.raises(SchemaError, match="sources and chunks"):
        migrate_api_keys(database)
    _two_table_corpus(database)

    migrate_api_keys(database)

    assert database.execute("SELECT text FROM chunks").fetchall() == [("preserved",)]
    assert database.execute("SELECT count(*) FROM api_keys").fetchone() == (0,)
    with pytest.raises(SchemaAlreadyApplied):
        migrate_api_keys(database)


@pytest.mark.parametrize("keys_first", [True, False])
def test_the_two_migrations_run_in_either_order(database, keys_first):
    _two_table_corpus(database)
    migrations = [migrate_api_keys, migrate_definitions]

    for migrate in migrations if keys_first else reversed(migrations):
        migrate(database)

    assert database.execute("SELECT to_regclass('definitions')").fetchone()[0]
    assert database.execute("SELECT to_regclass('api_keys')").fetchone()[0]


def test_only_the_digest_is_stored(keyed):
    issued = issue_key(keyed, owner="anna", name="laptop")

    assert issued.key.startswith(KEY_PREFIX)
    assert issued.record.display == issued.key[: len(KEY_PREFIX) + 4]
    stored = keyed.execute("SELECT * FROM api_keys").fetchall()
    assert issued.key not in str(stored)
    assert hash_key(issued.key) in str(stored)


def test_a_key_expires_after_its_lifetime(keyed):
    issued = issue_key(keyed, owner="anna", name="laptop", lifetime=timedelta(days=7))

    record = issued.record
    assert record.expires_at - record.created_at == timedelta(days=7)


@pytest.mark.parametrize(
    "fields",
    [
        {"owner": " ", "name": "laptop"},
        {"owner": "anna", "name": ""},
        {"owner": "anna", "name": "laptop", "lifetime": timedelta(0)},
        {"owner": "anna", "name": "laptop", "lifetime": timedelta(days=366)},
        {"owner": "anna", "name": "laptop", "lifetime": timedelta(days=4_000_000)},
        {"owner": "an\tna", "name": "laptop"},
        {"owner": "anna", "name": "lap\ntop"},
        {"owner": "anna", "name": "lap\x1btop"},
    ],
)
def test_an_incomplete_key_is_refused_and_leaves_no_row(keyed, fields):
    with pytest.raises(ValueError):
        issue_key(keyed, **fields)

    assert keyed.execute("SELECT count(*) FROM api_keys").fetchone() == (0,)


def test_an_active_key_authenticates_and_anything_else_does_not(keyed):
    issued = issue_key(keyed, owner="anna", name="laptop")

    assert authenticate(keyed, issued.key).key_id == issued.record.key_id
    assert authenticate(keyed, issued.key + "x") is None
    assert authenticate(keyed, "not-a-key") is None
    assert authenticate(keyed, KEY_PREFIX + "x" * 500) is None


def test_revoking_stops_the_next_call(keyed):
    issued = issue_key(keyed, owner="anna", name="laptop")
    assert authenticate(keyed, issued.key) is not None

    assert revoke_key(keyed, issued.record.key_id) is True

    assert authenticate(keyed, issued.key) is None
    assert revoke_key(keyed, issued.record.key_id) is False
    assert revoke_key(keyed, "no-such-key") is False


def test_an_expired_key_does_not_authenticate(keyed):
    issued = issue_key(keyed, owner="anna", name="laptop")
    keyed.execute(
        "UPDATE api_keys SET created_at = now() - interval '2 days', "
        "expires_at = now() - interval '1 day'"
    )

    assert authenticate(keyed, issued.key) is None
    [record] = list_keys(keyed)
    assert record.status(record.expires_at + timedelta(seconds=1)) == "expired"


def test_an_expired_key_cannot_be_revoked(keyed):
    issued = issue_key(keyed, owner="anna", name="laptop")
    keyed.execute(
        "UPDATE api_keys SET created_at = now() - interval '2 days', "
        "expires_at = now() - interval '1 day'"
    )

    assert revoke_key(keyed, issued.record.key_id) is False
    [record] = list_keys(keyed)
    assert record.revoked_at is None


def test_a_key_issued_late_in_an_open_transaction_gets_its_full_lifetime(keyed):
    """Issuing must not date a key from the transaction's start."""
    keyed.execute("SELECT pg_sleep(0.5)")

    issued = issue_key(
        keyed, owner="anna", name="laptop", lifetime=timedelta(seconds=0.4)
    )

    started_later = "SELECT created_at > now() FROM api_keys"
    assert keyed.execute(started_later).fetchone() == (True,)
    assert authenticate(keyed, issued.key) is not None


def test_a_key_that_expires_during_an_open_transaction_is_refused(keyed):
    """`now()` stays at the transaction's start; expiry must not."""
    issued = issue_key(keyed, owner="anna", name="laptop")
    keyed.execute(
        "UPDATE api_keys SET expires_at = statement_timestamp() + interval '50 ms'"
    )
    keyed.execute("SELECT pg_sleep(0.2)")

    expired = "SELECT expires_at < statement_timestamp() FROM api_keys"
    assert keyed.execute(expired).fetchone() == (True,)
    assert authenticate(keyed, issued.key) is None


def test_last_use_is_written_at_most_once_a_minute(keyed):
    issued = issue_key(keyed, owner="anna", name="laptop")

    def last_used():
        return keyed.execute("SELECT last_used_at FROM api_keys").fetchone()[0]

    authenticate(keyed, issued.key)
    first = last_used()
    assert first is not None
    keyed.execute("UPDATE api_keys SET last_used_at = last_used_at - interval '30 s'")
    authenticate(keyed, issued.key)
    assert last_used() == first - timedelta(seconds=30)
    keyed.execute("UPDATE api_keys SET last_used_at = last_used_at - interval '1 min'")
    authenticate(keyed, issued.key)
    assert last_used() > first


def test_listing_filters_by_owner_and_shows_no_digest(keyed):
    issue_key(keyed, owner="anna", name="laptop")
    issue_key(keyed, owner="ben", name="cluster")

    assert sorted(record.owner for record in list_keys(keyed)) == ["anna", "ben"]
    assert [record.name for record in list_keys(keyed, owner=" ben ")] == ["cluster"]
    assert not hasattr(list_keys(keyed)[0], "key_hash")


def test_the_commands_issue_list_and_revoke(keyed, dsn, monkeypatch, capsys):
    keyed.commit()
    monkeypatch.setenv("JUENA_RAG_DSN", dsn)

    assert main(["keys", "issue", "--owner", "anna", "--name", "laptop"]) == 0
    issued = capsys.readouterr()
    key = issued.out.strip()
    assert key.startswith(KEY_PREFIX)
    assert "only time" in issued.err
    key_id = issued.err.split()[1]

    assert main(["keys", "list", "--owner", "anna"]) == 0
    listed = capsys.readouterr().out
    assert key_id in listed and "active" in listed
    assert key not in listed

    assert main(["keys", "revoke", key_id]) == 0
    assert main(["keys", "revoke", key_id]) == 1
    capsys.readouterr()
    assert main(["keys", "list"]) == 0
    assert "revoked" in capsys.readouterr().out


def test_the_commands_need_the_migration_first(database, dsn, monkeypatch, capsys):
    _two_table_corpus(database)
    database.commit()
    monkeypatch.setenv("JUENA_RAG_DSN", dsn)

    assert main(["keys", "list"]) == 2
    assert "migrate_api_keys" in capsys.readouterr().err

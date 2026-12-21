-- Personal API keys for codes-mcp. Only the SHA-256 digest of a key is kept, so a
-- copy of this table cannot be used to call the service.
CREATE TABLE api_keys (
    key_id       text PRIMARY KEY,
    key_hash     text NOT NULL UNIQUE CHECK (key_hash ~ '^[0-9a-f]{64}$'),
    display      text NOT NULL,
    owner        text NOT NULL CHECK (owner <> ''),
    name         text NOT NULL CHECK (name <> ''),
    created_at   timestamptz NOT NULL DEFAULT statement_timestamp(),
    expires_at   timestamptz NOT NULL,
    last_used_at timestamptz,
    revoked_at   timestamptz,
    CHECK (expires_at > created_at)
);

CREATE INDEX api_keys_owner_idx ON api_keys (owner);

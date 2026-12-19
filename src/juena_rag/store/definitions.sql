-- One row per declaration, independent of how the file is split into chunks.
CREATE TABLE definitions (
    source_id       text NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    source_revision text NOT NULL,
    source_uri      text NOT NULL,
    language        text NOT NULL,
    dotted          text COLLATE "C" NOT NULL,
    name            text COLLATE "C" NOT NULL,
    start_line      int NOT NULL CHECK (start_line >= 1),
    end_line        int NOT NULL CHECK (end_line >= start_line),
    PRIMARY KEY (source_id, source_revision, source_uri, dotted, start_line, end_line)
);

CREATE INDEX definitions_name_idx ON definitions (name, source_id);
CREATE INDEX definitions_dotted_idx ON definitions (dotted, source_id);

"""juena-rag -- chunk schema, storage and retrieval for the JCNS knowledge base.

The package stores, versions, searches and cites chunks that are already
cleaned. Parsing and chunking stay with whoever knows the document format.

The base install is pydantic, plus tree-sitter for :mod:`juena_rag.parsers`;
storage needs the ``[store]`` extra, the web layer ``[serve]`` and the
code-repository pipeline ``[ingest]``.
"""

from juena_rag.schema import (
    CHUNK_COLUMNS,
    SCHEMA_VERSION,
    ArtifactFormat,
    BookChunk,
    Chunk,
    ChunkBatch,
    ChunkKind,
    ChunkRow,
    CodeChunk,
    CodeDefinition,
    DatasetChunk,
    DefinitionHit,
    DefinitionsRequest,
    Equation,
    LayoutChunk,
    ManualChunk,
    PageProvenance,
    PaperChunk,
    PresentationChunk,
    ReportChunk,
    SearchHit,
    SearchRequest,
    SearchResult,
    SourceMetadata,
    SourceRow,
    Table,
    WikiChunk,
    chunk_class,
    compute_content_hash,
    derive_chunk_id,
    parse_chunk,
    register_chunk_class,
    registered_categories,
)

__version__ = "0.0.1"

__all__ = [
    "CHUNK_COLUMNS",
    "SCHEMA_VERSION",
    "ArtifactFormat",
    "BookChunk",
    "Chunk",
    "ChunkBatch",
    "ChunkKind",
    "ChunkRow",
    "CodeChunk",
    "CodeDefinition",
    "DatasetChunk",
    "DefinitionHit",
    "DefinitionsRequest",
    "Equation",
    "LayoutChunk",
    "ManualChunk",
    "PageProvenance",
    "PaperChunk",
    "PresentationChunk",
    "ReportChunk",
    "SearchHit",
    "SearchRequest",
    "SearchResult",
    "SourceMetadata",
    "SourceRow",
    "Table",
    "WikiChunk",
    "__version__",
    "chunk_class",
    "compute_content_hash",
    "derive_chunk_id",
    "parse_chunk",
    "register_chunk_class",
    "registered_categories",
]

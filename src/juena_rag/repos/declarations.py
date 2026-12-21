"""Find where a name is declared, and check it in the file at the indexed commit.

Moved from juena-chatbot's ``juena/tools/source_definitions.py``. Two changes:
files are read through :class:`~juena_rag.repos.source.IndexedSource`, and a cap
that cuts candidates says so instead of cutting silently.
"""

import ast
import re
from collections.abc import Iterator
from pathlib import PurePosixPath

from juena_rag.parsers import Definition, outline
from juena_rag.repos.source import IndexedSource
from juena_rag.schema.models import DefinitionHit

LANGUAGES = {"python", "c", "cpp", "fortran"}

#: Short scientific names like ``Fq``, and C++ names like ``Sphere::volume``.
IDENTIFIER = re.compile(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*")

#: Most declaration records one answer carries.
MAX_DECLARATIONS = 32

#: Lines of a declaration shown, enough for a parameter list one per line.
_EXCERPT_LINES = 12
_EXCERPT_CHARS = 480
_PURPOSE_CHARS = 160


def citation_path(repo_id: str, path: str | PurePosixPath) -> str:
    """The path a caller hands back to ``read-file``: ``/repos/<repo_id>/<path>``."""
    return f"/repos/{repo_id}/{path}"


def lookup_names(question: str, requested: str) -> list[str]:
    """Names to look up. A supplied name stays alone, so other words cannot make it look unique."""
    if requested:
        if "::" in requested:
            # C++ methods may be defined inside their class or separately.
            return [requested, requested.replace("::", ".")]
        return [requested]
    words = [word for word in IDENTIFIER.findall(question) if 3 <= len(word) <= 512]
    names = list(dict.fromkeys(words))
    # Give Job.step priority over a common word like 'calculate'.
    ordered = sorted(names, key=lambda name: "." in name or "::" in name, reverse=True)
    return ordered[:8]


def _python_declarations(
    tree: ast.AST, parent: tuple[str, ...] = ()
) -> Iterator[tuple[Definition, str]]:
    """Keep the first line of the docstring to help tell similar methods apart."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            path = (*parent, node.name)
            declaration = Definition(node.lineno, node.end_lineno or node.lineno, path)
            description = (ast.get_docstring(node) or "").partition("\n")[0]
            yield declaration, description
            yield from _python_declarations(node, path)
        else:
            yield from _python_declarations(node, parent)


def _declarations(text: str, language: str) -> Iterator[tuple[Definition, str]]:
    if language == "python":
        try:
            yield from _python_declarations(ast.parse(text))
        except (SyntaxError, RecursionError, ValueError):
            return
    else:
        for declaration in outline(language, text):
            yield declaration, ""


def _matches_name(declaration: Definition, language: str, requested: str) -> bool:
    names = (declaration.dotted, declaration.name)
    if language == "fortran":
        return any(requested.casefold() == name.casefold() for name in names)
    if language == "cpp":
        wanted = requested.replace("::", ".")
        return any(wanted == name.replace("::", ".") for name in names)
    return requested in names


def definition_candidates(
    source: IndexedSource,
    repo_id: str,
    files: list[tuple[PurePosixPath, str]],
    question: str,
    requested: str,
) -> tuple[list[dict], bool]:
    """Read the declarations in ``files``. A search hit alone only says where to look.

    Args:
        source: The clone, at the indexed commit.
        repo_id: The repository, for the citation paths.
        files: Paths and their languages, in the order to read them.
        question: The caller's question, used to rank unnamed declarations.
        requested: An exact name, or empty to rank every declaration.

    Returns:
        The declaration records, and whether :data:`MAX_DECLARATIONS` cut them.
    """
    records = []
    for file, language in files:
        text = source.read(str(file))
        if not text:
            continue
        lines = text.split("\n")
        for declaration, purpose in _declarations(text, language):
            if requested and not _matches_name(declaration, language, requested):
                continue
            first = declaration.start_line
            last = declaration.end_line
            # A C declaration may start with "static" and list one parameter per
            # line. Keep a bounded excerpt, with the parameter list when it fits.
            shown = "\n".join(lines[first - 1 : min(last, first + _EXCERPT_LINES - 1)])
            records.append(
                {
                    "kind": "declaration",
                    "checked": "declaration",
                    "path": citation_path(repo_id, file),
                    "language": language,
                    "symbol": declaration.dotted,
                    "start_line": first,
                    "end_line": last,
                    "excerpt": shown[:_EXCERPT_CHARS],
                    "truncated": last - first + 1 > _EXCERPT_LINES
                    or len(shown) > _EXCERPT_CHARS,
                    "purpose": purpose[:_PURPOSE_CHARS],
                }
            )

    truncated = len(records) > MAX_DECLARATIONS
    if requested:
        # They all have the same name. Keep the order of the files.
        return records[:MAX_DECLARATIONS], truncated

    terms = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
    names = set(lookup_names(question, requested))

    def relevance(record: dict) -> tuple[bool, int]:
        symbol = record["symbol"]
        score = 0
        for term in terms:
            if term in symbol.lower():
                score += 2
            if term in record["purpose"].lower():
                score += 1
        return symbol in names, score

    ranked = sorted(records, key=relevance, reverse=True)
    return ranked[:MAX_DECLARATIONS], truncated


def confirmed_definition(
    repo_id: str, revision: str, hit: DefinitionHit, record: dict
) -> bool:
    """Both the definitions table and the file must name exactly the same declaration."""
    return (
        hit.revision == revision
        and citation_path(repo_id, PurePosixPath(hit.source_uri)) == record["path"]
        and hit.language == record["language"]
        and hit.dotted == record["symbol"]
        and hit.start_line == record["start_line"]
        and hit.end_line == record["end_line"]
    )

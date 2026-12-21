"""Follow one direct Python call from a named function to its imported definition.

For example, given ``from .lib import calculate as run``, follow ``run(q)`` to
``calculate`` in lib.py. Uncertain bindings and dynamic calls stay unresolved.

Moved from juena-chatbot's ``juena/tools/python_calls.py``. Two changes: files
are read through :class:`~juena_rag.repos.source.IndexedSource`, and a cap that
cuts candidates says so instead of cutting silently.
"""

import ast
import re
from collections.abc import Iterator
from pathlib import PurePosixPath

from juena_rag.repos.declarations import citation_path
from juena_rag.repos.source import IndexedSource

#: Most call records one answer carries.
MAX_CALLS = 8

#: Most imported files one request reads to find call targets.
MAX_TARGET_FILES = 5

#: Most distinct imports one request follows. Each costs git work -- package
#: checks, then a read -- before the file cap above can apply, so this bounds
#: the git processes a request starts.
MAX_IMPORT_LOOKUPS = 2 * MAX_TARGET_FILES

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_NEW_SCOPES = (
    *_FUNCTIONS,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)
_SHORT = 240
_PURPOSE_CHARS = 160

_Module = tuple[ast.Module, list[str]]


def _read_module(source: IndexedSource, file: PurePosixPath) -> _Module | None:
    text = source.read(str(file))
    if text is None:
        return None
    try:
        return ast.parse(text), text.split("\n")
    except (SyntaxError, RecursionError, ValueError):
        return None


def _direct_calls(node: ast.AST) -> Iterator[ast.Call]:
    """A call inside a nested function belongs to that function."""
    if isinstance(node, _NEW_SCOPES):
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _direct_calls(child)


def _imported_file(
    targets: "Targets",
    source: IndexedSource,
    file: PurePosixPath,
    statement: ast.ImportFrom,
) -> PurePosixPath | None:
    """Resolve sibling imports and imports rooted in the caller's own package."""
    if not statement.module:
        return None
    parts = statement.module.split(".")
    if statement.level == 1:
        parent = file.parent
    elif statement.level == 0:
        packages = [
            p
            for p in file.parents
            if p.name == parts[0] and targets.is_package(source, p)
        ]
        if len(packages) != 1:
            return None
        parent = packages[0].parent
    else:
        return None
    module = parent.joinpath(*parts)
    # Python imports a package before a module of the same name: with both
    # lib/__init__.py and lib.py, `from .lib import run` is the package's run.
    # Which one holds the target is then not checked here, so it stays unresolved.
    if targets.is_package(source, module):
        return None
    return module.with_suffix(".py")


def _other_binding(tree: ast.AST, name: str, original: ast.AST) -> bool:
    """Even a function parameter with the same name can hide an import."""
    for node in ast.walk(tree):
        if node is original:
            continue
        if isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) in (
            name,
            "*",
        ):
            return True
        if (
            isinstance(node, ast.Name)
            and node.id == name
            and not isinstance(node.ctx, ast.Load)
        ):
            return True
        if isinstance(node, ast.arg) and node.arg == name:
            return True
        if (
            isinstance(
                node,
                (
                    *_FUNCTIONS,
                    ast.ClassDef,
                    ast.ExceptHandler,
                    ast.MatchAs,
                    ast.MatchStar,
                ),
            )
            and node.name == name
        ):
            return True
        if isinstance(node, ast.MatchMapping) and node.rest == name:
            return True
    return False


def _callers(
    tree: ast.Module,
) -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    for node in tree.body:
        if isinstance(node, _FUNCTIONS):
            yield node.name, node
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, _FUNCTIONS):
                    yield f"{node.name}.{method.name}", method


def _imported_calls(
    tree: ast.Module, caller: ast.FunctionDef | ast.AsyncFunctionDef
) -> Iterator[tuple[ast.Call, ast.ImportFrom, str]]:
    """Pair calls such as ``run(q)`` with a single unambiguous import."""
    imports = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                imports[alias.asname or alias.name] = (statement, alias)

    for statement in caller.body:
        for call in _direct_calls(statement):
            name = call.func.id  # type: ignore[attr-defined]  # _direct_calls checks
            if name in imports:
                binding, alias = imports[name]
                if not _other_binding(tree, name, alias):
                    yield call, binding, alias.name


class Targets:
    """One request's imported files and package checks, each looked up once.

    Bounded: at most :data:`MAX_IMPORT_LOOKUPS` distinct imports are followed
    and :data:`MAX_TARGET_FILES` files read. Pass one instance to every
    :func:`call_candidates` call of a request so both passes share it.
    """

    def __init__(self) -> None:
        self.modules: dict[PurePosixPath, _Module | None] = {}
        self.packages: dict[PurePosixPath, bool] = {}
        self.imports: dict[
            tuple[PurePosixPath, str | None, int], PurePosixPath | None
        ] = {}
        self.cut = False

    def is_package(self, source: IndexedSource, directory: PurePosixPath) -> bool:
        """Whether ``directory`` holds an ``__init__.py``, asking git once per directory."""
        if directory not in self.packages:
            self.packages[directory] = (
                source.entry(str(directory / "__init__.py")) is not None
            )
        return self.packages[directory]

    def find(
        self,
        source: IndexedSource,
        file: PurePosixPath,
        binding: ast.ImportFrom,
        symbol: str,
    ) -> tuple[PurePosixPath, ast.FunctionDef | ast.AsyncFunctionDef, list[str]] | None:
        """Follow the import only when the other file has one clear definition."""
        # The same statement in the same directory resolves the same way.
        key = (file.parent, binding.module, binding.level)
        if key not in self.imports:
            if len(self.imports) >= MAX_IMPORT_LOOKUPS:
                self.cut = True
                return None
            self.imports[key] = _imported_file(self, source, file, binding)
        target = self.imports[key]
        if target is None or target == file:
            return None
        if target not in self.modules:
            if len(self.modules) >= MAX_TARGET_FILES:
                self.cut = True
                return None
            self.modules[target] = _read_module(source, target)
        found = self.modules[target]
        if found is None:
            return None

        module, lines = found
        functions = [
            node
            for node in module.body
            if isinstance(node, _FUNCTIONS) and node.name == symbol
        ]
        if len(functions) != 1:
            return None
        function = functions[0]
        if _other_binding(module, symbol, function):
            return None
        return target, function, lines


def call_candidates(
    source: IndexedSource,
    repo_id: str,
    files: list[tuple[PurePosixPath, str]],
    question: str,
    caller: str,
    targets: Targets | None = None,
) -> tuple[list[dict], bool]:
    """Check both ends of each direct call made by ``caller``.

    Args:
        source: The clone, at the indexed commit.
        repo_id: The repository, for the citation paths.
        files: Paths and their languages, in the order to read them.
        question: The caller's question; names a caller when ``caller`` is empty.
        caller: The calling function, e.g. ``Job.step``, or empty.
        targets: The request's lookups so far, shared across calls; a fresh
            one if None.

    Returns:
        The call records, and whether :data:`MAX_CALLS`,
        :data:`MAX_TARGET_FILES` or :data:`MAX_IMPORT_LOOKUPS` cut them.
    """
    if targets is None:
        targets = Targets()
    records = []
    for file, language in files:
        if language != "python" or file.suffix != ".py":
            continue
        module = _read_module(source, file)
        if not module:
            continue
        tree, lines = module
        for name, function in _callers(tree):
            if caller and name != caller:
                continue
            if not caller and not re.search(
                rf"(?<![\w.]){re.escape(name)}\b", question
            ):
                continue
            for call, binding, symbol in _imported_calls(tree, function):
                match = targets.find(source, file, binding, symbol)
                if match is None:
                    continue
                if len(records) == MAX_CALLS:
                    return records, True
                target, callee, target_lines = match
                records.append(
                    {
                        "kind": "call",
                        "checked": "call",
                        "finding": (
                            f"{name} directly calls {symbol} via "
                            f"{ast.unparse(call)[:200]}"
                        ),
                        "caller": name,
                        "caller_path": citation_path(repo_id, file),
                        "caller_line": function.lineno,
                        "import_line": binding.lineno,
                        "binding": ast.unparse(binding)[:_SHORT],
                        "call_line": call.lineno,
                        "call": lines[call.lineno - 1][:_SHORT],
                        "symbol": symbol,
                        "path": citation_path(repo_id, target),
                        "start_line": callee.lineno,
                        "end_line": callee.end_lineno or callee.lineno,
                        # The callee's first line only.
                        "excerpt": target_lines[callee.lineno - 1][:_SHORT],
                        "truncated": (callee.end_lineno or callee.lineno)
                        > callee.lineno
                        or len(target_lines[callee.lineno - 1]) > _SHORT,
                        "purpose": (ast.get_docstring(callee) or "").partition("\n")[0][
                            :_PURPOSE_CHARS
                        ],
                    }
                )
    return records, targets.cut

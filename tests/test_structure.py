"""The package's layering rules, checked by reading the source with ``ast``.

Layers, lowest first: ``config``/``models`` → ``persistence``/``providers`` →
``core`` → ``features`` → ``startup`` → ``ui``. A module imports only from its own
layer or lower; a feature never imports another feature; only ``ui/`` talks to the
terminal (``print``, ``input``, ``signal``, ``sys``'s streams); no modules import each
other in a circle; a source file has at most ``MAX_LINES`` lines.
"""
import ast
import subprocess
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "deep_agents_demo"

LAYERS = {"config": 0, "models": 0, "persistence": 1, "providers": 1, "core": 2,
          "features": 3, "startup": 4, "ui": 5}

ENTRY = {"__init__", "__main__"}

# Modules outside ui/ that may talk to the terminal, each with why.
TERMINAL_ALLOWED = {
    "features.pipelines.docs": "`python -m` on it rewrites the pipeline guides for a developer and says what changed",
}
STREAMS = {"stdin", "stdout", "stderr", "__stdin__", "__stdout__", "__stderr__"}

CIRCLES_ALLOWED: dict[tuple[str, ...], str] = {}  # the modules of the circle -> why it may stay

MAX_LINES = 600
TOO_LONG: dict[str, str] = {}  # module -> why it may be longer than MAX_LINES


def module_name(path: Path) -> str:
    """``core/feature.py`` → ``core.feature``; a package's ``__init__`` → the package."""
    parts = list(path.relative_to(PACKAGE).with_suffix("").parts)
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


def layer_of(module: str) -> int | None:
    """The layer of a module under the package, or None (entry, unknown)."""
    top = module.split(".")[0]
    if top in ENTRY:
        return None
    return LAYERS.get(top)


def from_module(node: ast.ImportFrom, package: list[str]) -> str:
    """The full name a ``from ... import`` reads from, in a module of ``package`` (relative parts)."""
    if not node.level:
        return node.module or ""
    base = package[:len(package) - node.level + 1]
    return ".".join(["deep_agents_demo", *base, *(node.module or "").split(".")]).rstrip(".")


def imports_of(path: Path) -> list[str]:
    """Every ``deep_agents_demo`` module this file imports, top level or inside
    functions, relative to the package (``core.feature``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    here = module_name(path).split(".")
    if path.name != "__init__.py":
        here = here[:-1]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = from_module(node, here)
            if mod == "deep_agents_demo":
                found += [f"deep_agents_demo.{a.name}" for a in node.names]
            else:
                found.append(mod)
    return [m.removeprefix("deep_agents_demo.") for m in found
            if m.startswith("deep_agents_demo.")]


def modules():
    for path in sorted(PACKAGE.rglob("*.py")):
        if "seed" in path.relative_to(PACKAGE).parts:
            continue
        yield path, module_name(path)


def feature_of(module: str) -> str | None:
    parts = module.split(".")
    return parts[1] if parts[0] == "features" and len(parts) > 1 else None


def load_time_imports(nodes):
    """The import statements that run when a module is loaded: not those inside a function,
    nor those under ``if TYPE_CHECKING:``."""
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        elif isinstance(node, ast.If) and ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
            yield from load_time_imports(node.orelse)
        else:
            yield from load_time_imports(ast.iter_child_nodes(node))


def import_graph(sources: dict[str, tuple[str, bool]]) -> dict[str, set[str]]:
    """Who imports whom at load time, from ``{module: (source, is a package)}``."""
    graph = {}
    for module, (source, is_package) in sources.items():
        package = module.split(".") if is_package else module.split(".")[:-1]
        found = []
        for node in load_time_imports(ast.parse(source).body):
            if isinstance(node, ast.Import):
                found += [a.name for a in node.names]
                continue
            base = from_module(node, package)
            for a in node.names:  # ``from x import y``: y is a module of x, or a name in x
                inner = f"{base}.{a.name}"
                found.append(inner if inner.removeprefix("deep_agents_demo.") in sources else base)
        graph[module] = {m.removeprefix("deep_agents_demo.") for m in found
                         if m.startswith("deep_agents_demo.")} & sources.keys()
    return graph


def cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """The groups of modules that reach each other (a module importing itself included)."""
    def reached(start):
        seen, todo = set(), list(graph[start])
        while todo:
            module = todo.pop()
            if module not in seen:
                seen.add(module)
                todo += graph[module]
        return seen

    reach = {module: reached(module) for module in graph}
    return sorted({tuple(sorted(m for m in reach[module] if module in reach[m]))
                   for module in graph if module in reach[module]})


def too_long(sources: dict[str, str], allowed=()) -> list[str]:
    """The modules over ``MAX_LINES`` lines that aren't allowed to be."""
    return [f"{module}: {len(text.splitlines())} lines" for module, text in sources.items()
            if len(text.splitlines()) > MAX_LINES and module not in allowed]


def terminal_io_uses(tree) -> list[tuple[int, str]]:
    """Where a parsed module reaches the terminal: ``print`` (called or passed on, e.g. ``say=print``),
    a call of ``input()``, ``signal.<x>``, or ``sys``'s standard streams. A field, attribute or keyword
    named ``input`` is data."""
    found = []
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (node.id == "print" or (node.id == "input" and id(node) in called)):
            found.append((node.lineno, node.id))
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "signal"):
            found.append((node.lineno, f"signal.{node.attr}"))
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "sys" and node.attr in STREAMS):
            found.append((node.lineno, f"sys.{node.attr}"))
        elif isinstance(node, ast.ImportFrom) and node.module == "sys" and not node.level:
            found += [(node.lineno, f"sys.{a.name}") for a in node.names if a.name in STREAMS]
    return found


class LayerTests(unittest.TestCase):
    def test_layers_only_import_downward(self):
        wrong = []
        for path, module in modules():
            mine = layer_of(module)
            if mine is None:
                continue
            for target in imports_of(path):
                theirs = layer_of(target)
                if theirs is not None and theirs > mine:
                    wrong.append(f"{module} imports {target}")
        self.assertEqual(wrong, [])

    def test_features_do_not_import_each_other(self):
        wrong = []
        for path, module in modules():
            mine = feature_of(module)
            if mine is None:
                continue
            for target in imports_of(path):
                theirs = feature_of(target)
                if theirs is not None and theirs != mine:
                    wrong.append(f"{module} imports {target}")
        self.assertEqual(wrong, [])

    def test_input_check_flags_calls_not_fields(self):
        source = ("from dataclasses import dataclass\ndataclass\nclass Row:\n    input: object\n"
                  "def f(row, input):\n    g(input=input)\n    return row.input\n")
        self.assertEqual(terminal_io_uses(ast.parse(source)), [])
        self.assertEqual(terminal_io_uses(ast.parse(source + "def h():\n    return input('?')\n")),
                         [(9, "input")])
        self.assertEqual(terminal_io_uses(ast.parse("print('x')")), [(1, "print")])

    def test_terminal_io_only_in_ui(self):
        wrong = []
        for path, module in modules():
            top = module.split(".")[0]
            if layer_of(module) is None or top == "ui" or module in TERMINAL_ALLOWED:
                continue
            wrong += [f"{module}:{line} uses {what}"
                      for line, what in terminal_io_uses(ast.parse(path.read_text(encoding="utf-8")))]
        self.assertEqual(wrong, [])

    def test_stream_check_flags_the_streams_of_sys(self):
        source = "import sys\nfrom sys import stderr\ndef f():\n    sys.stdout.write('x')\n    sys.exit(sys.argv)\n"
        self.assertEqual(sorted(terminal_io_uses(ast.parse(source))), [(2, "sys.stderr"), (4, "sys.stdout")])

    def test_allowed_terminal_modules_still_need_it(self):
        uses = {module: terminal_io_uses(ast.parse(path.read_text(encoding="utf-8")))
                for path, module in modules() if module in TERMINAL_ALLOWED}
        self.assertEqual({m for m in TERMINAL_ALLOWED if not uses.get(m)}, set(), "take it off the list")

    def test_no_modules_import_each_other_in_a_circle(self):
        sources = {module: (path.read_text(encoding="utf-8"), path.name == "__init__.py")
                   for path, module in modules()}
        found = cycles(import_graph(sources))
        self.assertEqual([c for c in found if c not in CIRCLES_ALLOWED], [])
        self.assertEqual([c for c in CIRCLES_ALLOWED if c not in found], [], "take it off the list")

    def test_circle_check_finds_load_time_circles_only(self):
        sources = {"core": ("", True),
                   "core.a": ("from deep_agents_demo.core import b\n", False),
                   "core.b": ("try:\n    from .c import thing\nexcept ImportError:\n    pass\n", False),
                   "core.c": ("import deep_agents_demo.core.a\n", False),
                   "core.d": ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .e import E\n", False),
                   "core.e": ("from .d import D\ndef f():\n    from .f import g\n", False),
                   "core.f": ("from .e import E\n", False)}
        self.assertEqual(cycles(import_graph(sources)), [("core.a", "core.b", "core.c")])

    def test_no_source_file_is_too_long(self):
        sources = {module: path.read_text(encoding="utf-8") for path, module in modules()}
        self.assertEqual(too_long(sources, TOO_LONG), [])
        self.assertEqual({m for m in TOO_LONG if len(sources.get(m, "").splitlines()) <= MAX_LINES}, set(),
                         "short enough now, or gone: take it off the list")

    def test_length_check_flags_a_long_file(self):
        sources = {"a": "x = 1\n" * MAX_LINES, "b": "x = 1\n" * (MAX_LINES + 1)}
        self.assertEqual(too_long(sources), [f"b: {MAX_LINES + 1} lines"])
        self.assertEqual(too_long(sources, {"b": "why"}), [])

    def test_every_flat_module_is_accounted_for(self):
        flat = {p.stem for p in PACKAGE.glob("*.py")} - ENTRY - {"config"}
        self.assertEqual(flat, set(), "a new flat module: put it in a layer")

    def test_entry_point(self):
        import importlib
        import tomllib
        project = tomllib.loads((PACKAGE.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
        target = project["project"]["scripts"]["deep-agents-demo"]
        self.assertEqual(target, "deep_agents_demo.ui.cli.main:main")
        module, _, name = target.partition(":")
        self.assertTrue(callable(getattr(importlib.import_module(module), name)))
        self.assertIn("from deep_agents_demo.ui.cli.main import main",
                      (PACKAGE / "__main__.py").read_text(encoding="utf-8"))

    def test_removed_modules_are_not_imported(self):
        import re
        removed = ["agent", "agent_files", "agent_manager", "agent_registry", "app", "approvals",
                   "catalog", "chat", "cli", "commands", "embeddings", "guardrails", "images", "memory",
                   "memory_policy", "openshell_backend", "orchestration", "rag", "rooms", "sandbox",
                   "skill_manager", "skill_store", "threads", "tools", "workspace"]
        names = "|".join(removed)
        # \b: "deep_agents_demo.agent" must not match "deep_agents_demo.agents"; a patch
        # target like "deep_agents_demo.images.MAX_BYTES" still matches.
        dotted = re.compile(rf"deep_agents_demo\.({names})\b")
        bare = re.compile(rf"from deep_agents_demo import ({names})\b")
        found = []
        root = PACKAGE.parents[1]
        for folder in ("src", "tests", "evals"):
            for path in (root / folder).rglob("*.py"):
                if path == Path(__file__).resolve():
                    continue  # this file names them on purpose
                text = path.read_text(encoding="utf-8")
                for pattern in (dotted, bare):
                    found += [f"{path.relative_to(root)}: {m.group(0)}" for m in pattern.finditer(text)]
        self.assertEqual(found, [])

    def test_core_imports_no_feature(self):
        # Assembling an agent once imported orchestration, which imported the chat, which
        # imported the app, which imported the agent: core must stand alone.
        code = ("import sys, deep_agents_demo.core.assembly, deep_agents_demo.core.turns; "
                "print(any(m.startswith('deep_agents_demo.features') for m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()

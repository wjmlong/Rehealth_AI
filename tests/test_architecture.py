"""Static contracts for the two independently usable Python runtimes."""

import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module_imports(path):
    module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    package = module.rpartition(".")[0]
    imports = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            imports.add(base)
            imports.update(f"{base}.{alias.name}" for alias in node.names)
    return module.removesuffix(".__init__"), imports


def test_runtime_dependency_direction_and_cycles():
    graph = dict(
        module_imports(path)
        for root in ("bodyup_cloud", "bodyup_edge_sdk")
        for path in (ROOT / root).rglob("*.py")
    )
    for module, imports in graph.items():
        forbidden = ["train"]
        if module.startswith("bodyup_cloud"):
            forbidden.append("bodyup_edge_sdk")
        else:
            forbidden.append("bodyup_cloud")
        if module.startswith(("bodyup_cloud.db", "bodyup_cloud.config", "bodyup_cloud.engine", "bodyup_cloud.data_sources")):
            forbidden.extend(["bodyup_cloud.app", "fastapi"])
        if module.startswith(("bodyup_cloud.engine", "bodyup_cloud.data_sources")):
            forbidden.extend(["bodyup_cloud.db", "sqlalchemy"])
        for prefix in forbidden:
            violations = sorted(name for name in imports if name == prefix or name.startswith(prefix + "."))
            assert not violations, (module, violations)
    internal = {module: (imports & graph.keys()) - {module} for module, imports in graph.items()}
    tuple(TopologicalSorter(internal).static_order())


def test_route_queries_belong_to_repositories():
    for path in (ROOT / "bodyup_cloud/app/routers").glob("*.py"):
        _, imports = module_imports(path)
        sqlalchemy = {name for name in imports if name.startswith("sqlalchemy")}
        assert sqlalchemy <= {"sqlalchemy.ext.asyncio", "sqlalchemy.ext.asyncio.AsyncSession"}, path.name

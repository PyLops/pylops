"""Consistency checks between PyLops, formal/inventory.toml and formal/.

These tests do not verify any operator or solver: they make sure that every
exported operator and solver has an entry in the verification inventory, that
the entries point to existing tests and Lean modules, and that the Lean layers
respect their dependency rules (see formal/README.md).
"""

import importlib
import inspect
import re
from pathlib import Path

import pytest

from pylops import LinearOperator
from pylops.optimization import cls_basic, cls_leastsquares, cls_sparsity
from pylops.optimization.basesolver import Solver

tomllib = pytest.importorskip("tomllib")

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
LEAN = FORMAL / "PylopsFormal"
STATUSES = {"todo", "tested", "proved", "user"}
SUBPACKAGES = [
    "basicoperators",
    "signalprocessing",
    "avo",
    "waveeqprocessing",
    "medical",
]
# allowed imports between Lean layers (Foundations is always allowed)
LAYERS = {
    "Foundations": set(),
    "Operators": set(),
    "Problems": {"Prox"},
    "Prox": set(),
    "Solvers": {"Problems", "Prox"},
}

with open(FORMAL / "inventory.toml", "rb") as f:
    inventory = tomllib.load(f)
entries = [
    (kind, name, entry)
    for kind, group in inventory.items()
    for name, entry in group.items()
]


def _module_path(module):
    """Path of a Lean module (e.g., PylopsFormal.Problems.Lasso)"""
    return FORMAL / (module.replace(".", "/") + ".lean")


def _lean_imports(path):
    """Imported PylopsFormal modules of a Lean file"""
    return re.findall(
        r"^(?:public )?import (PylopsFormal\.\S+)", path.read_text(), re.MULTILINE
    )


def test_inventory_operators():
    """Every exported operator and application is in the inventory"""
    listed = set(inventory["operator"]) | set(inventory["application"])
    for sp in SUBPACKAGES:
        missing = set(importlib.import_module(f"pylops.{sp}").__all__) - listed
        assert not missing, f"pylops.{sp}: {sorted(missing)} missing in inventory.toml"


def test_inventory_solvers():
    """Every solver class is in the inventory"""
    solvers = {
        name
        for module in (cls_basic, cls_leastsquares, cls_sparsity)
        for name, cls in inspect.getmembers(module, inspect.isclass)
        if issubclass(cls, Solver) and cls.__module__ == module.__name__
    }
    missing = solvers - set(inventory["solver"])
    assert not missing, f"{sorted(missing)} missing in inventory.toml"


@pytest.mark.parametrize(
    "kind,name,entry", entries, ids=[f"{k}.{n}" for k, n, _ in entries]
)
def test_inventory_entry(kind, name, entry):
    """Entry has valid statuses, existing test files, and Lean modules and
    theorems for proved obligations"""
    if "python" in entry and kind in ("operator", "solver", "application"):
        module, attr = entry["python"].rsplit(".", 1)
        obj = getattr(importlib.import_module(module), attr)
        if kind == "operator" and inspect.isclass(obj):
            assert issubclass(obj, LinearOperator)
    for path in entry.get("tests", []):
        assert (ROOT / path).is_file(), f"{path} does not exist"
    obligations = entry.get("obligations", {})
    assert set(obligations.values()) <= STATUSES
    if "proved" in obligations.values():
        # solver obligations can be proved at the problem level (e.g., the
        # certificate of ISTA is a property of the lasso problem)
        modules = [entry["lean"], entry.get("problem", entry["lean"])]
        assert any(_module_path(m).is_file() for m in modules), (
            f"none of {modules} exists"
        )
        assert entry.get("theorems"), "proved obligations must list theorems"
        axiom_check = (FORMAL / "AxiomCheck.lean").read_text()
        for theorem in entry["theorems"]:
            assert f"#print axioms {theorem}" in axiom_check


@pytest.mark.parametrize("layer", list(LAYERS))
def test_lean_layers(layer):
    """Lean files only import the layers they are allowed to"""
    allowed = LAYERS[layer] | {"Foundations", layer}
    for path in (LEAN / layer).rglob("*.lean"):
        for module in _lean_imports(path):
            imported = module.split(".")[1]
            assert imported in allowed, f"{path.name} must not import {module}"


def test_lean_root_imports():
    """Every Lean module is imported by PylopsFormal.lean, so lake builds it"""
    imported = set(_lean_imports(FORMAL / "PylopsFormal.lean"))
    for path in LEAN.rglob("*.lean"):
        module = ".".join(path.relative_to(FORMAL).with_suffix("").parts)
        assert module in imported, f"{module} not imported in PylopsFormal.lean"

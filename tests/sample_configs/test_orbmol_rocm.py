"""Tests for the ROCm orbmol env: vendor defaults and the periodic PME guard.

orbmol-v2's CoulombModule evaluates fully periodic systems with Particle Mesh
Ewald from nvalchemi-toolkit-ops, which has only Warp/CUDA kernels; on ROCm it
dies inside Warp with an IndexError. The AMD env refuses such structures up
front with a RuntimeError that names the cause, and only for models that have
a CoulombModule.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from ase import Atoms

_CONFIG = (
    Path(__file__).parent.parent.parent
    / "sample_model_configurations"
    / "amd_configs"
    / "orbmol.py"
)


def _load_env_module():
    spec = importlib.util.spec_from_file_location("orbmol_rocm_env", _CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _OrbFF:
    def __init__(self, coulomb):
        self.coulomb_module = object() if coulomb else None


@pytest.fixture
def stubbed(monkeypatch):
    captured: dict = {"calculated": []}

    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip="6.4.0", cuda=None)
    torch.device = lambda spec: f"device({spec})"

    def loader(has_coulomb):
        def load(weights_path=None, device=None, precision=None, compile=None):
            captured["load"] = {"weights_path": weights_path, "compile": compile}
            return _OrbFF(has_coulomb), "adapter"

        return load

    pretrained = types.ModuleType("orb_models.forcefield.pretrained")
    pretrained.orbmol_v2 = loader(True)
    pretrained.orbmol_v1_conservative = loader(False)

    class ORBCalculator:
        def __init__(self, orbff, atoms_adapter, device=None, edge_method=None, **kwargs):
            captured["calculator"] = {"edge_method": edge_method, **kwargs}

        def calculate(self, atoms=None, properties=None, system_changes=None):
            captured["calculated"].append(dict(atoms.info))

    inference_calculator = types.ModuleType("orb_models.forcefield.inference.calculator")
    inference_calculator.ORBCalculator = ORBCalculator

    for name, module in {
        "torch": torch,
        "orb_models": types.ModuleType("orb_models"),
        "orb_models.forcefield": types.ModuleType("orb_models.forcefield"),
        "orb_models.forcefield.pretrained": pretrained,
        "orb_models.forcefield.inference": types.ModuleType("orb_models.forcefield.inference"),
        "orb_models.forcefield.inference.calculator": inference_calculator,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["orb_models.forcefield"].pretrained = pretrained
    captured["torch"] = torch
    return captured


def _water(pbc):
    return Atoms(
        "OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], cell=[10] * 3, pbc=pbc
    )


def test_rocm_v2_refuses_periodic_structures(stubbed):
    calc = _load_env_module().setup_from_path("/w.ckpt", device="cuda", arch="orbmol-v2")
    with pytest.raises(RuntimeError, match="Particle Mesh Ewald"):
        calc.calculate(_water(pbc=True))
    assert stubbed["calculated"] == []


def test_rocm_v2_runs_molecules_with_neutral_singlet_default(stubbed):
    calc = _load_env_module().setup_from_path("/w.ckpt", device="cuda", arch="orbmol-v2")
    calc.calculate(_water(pbc=False))
    assert stubbed["calculated"] == [{"charge": 0, "spin": 1}]


def test_rocm_v1_has_no_coulomb_module_and_runs_periodic(stubbed):
    calc = _load_env_module().setup_from_path(
        "/w.ckpt", device="cuda", arch="orbmol-v1-conservative"
    )
    calc.calculate(_water(pbc=True))
    assert len(stubbed["calculated"]) == 1


def test_cuda_torch_leaves_periodic_v2_alone(stubbed):
    stubbed["torch"].version = types.SimpleNamespace(hip=None, cuda="12.8")
    calc = _load_env_module().setup_from_path("/w.ckpt", device="cuda", arch="orbmol-v2")
    calc.calculate(_water(pbc=True))
    assert len(stubbed["calculated"]) == 1


def test_vendor_defaults_brute_force_neighbors_and_no_compile(stubbed):
    _load_env_module().setup_from_path("/w.ckpt", device="cuda")
    assert stubbed["calculator"]["edge_method"] == "knn_brute_force"
    assert stubbed["load"]["compile"] is False


def test_explicit_overrides_pass_through(stubbed):
    _load_env_module().setup_from_path(
        "/w.ckpt", device="cuda", compile=True, edge_method="knn_alchemi"
    )
    assert stubbed["calculator"]["edge_method"] == "knn_alchemi"
    assert stubbed["load"]["compile"] is True

"""Tests for the ROCm pet env's CPU neighbor-list override.

ROCm torch reports AMD GPUs as device type "cuda", so metatomic-ase would hand
GPU systems to vesin's NVRTC (CUDA-only) search. On ROCm, setup() wraps the
vesin step so every system is searched on the CPU and moved back afterwards;
on CUDA torch it leaves the function alone.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_CONFIG = (
    Path(__file__).parent.parent.parent / "sample_model_configurations" / "amd_configs" / "pet.py"
)


def _load_env_module():
    spec = importlib.util.spec_from_file_location("pet_rocm_env", _CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _System:
    """Stand-in for a metatomic System: records the devices it is moved to."""

    def __init__(self, device, trail):
        self.device = device
        self._trail = trail

    def to(self, device):
        self._trail.append(device)
        return _System(device, self._trail)


@pytest.fixture
def stubbed(monkeypatch):
    captured = {"seen_devices": []}

    def original(systems, calculators):
        captured["seen_devices"].append([s.device for s in systems])
        return systems

    neighbors = types.ModuleType("metatomic_ase._neighbors")
    neighbors.HAS_NVALCHEMIOPS = True
    neighbors._compute_requested_neighbors_vesin = original
    metatomic_ase = types.ModuleType("metatomic_ase")
    metatomic_ase._neighbors = neighbors

    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip="6.4.0", cuda=None)

    hf = types.ModuleType("huggingface_hub")
    hf.hf_hub_download = lambda **kwargs: "/cache/models/stub.ckpt"
    upet = types.ModuleType("upet")
    upet_ase = types.ModuleType("upet.ase")

    class UPETCalculator:
        def __init__(self, **kwargs):
            captured["calculator"] = kwargs

    upet_ase.UPETCalculator = UPETCalculator
    upet.ase = upet_ase

    for name, module in {
        "metatomic_ase": metatomic_ase,
        "metatomic_ase._neighbors": neighbors,
        "torch": torch,
        "huggingface_hub": hf,
        "upet": upet,
        "upet.ase": upet_ase,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    captured.update(neighbors=neighbors, torch=torch, original=original)
    return captured


def test_rocm_searches_on_cpu_and_restores_device(stubbed):
    env = _load_env_module()
    env.setup("pet-omol-s", device="cuda")
    neighbors = stubbed["neighbors"]
    assert neighbors.HAS_NVALCHEMIOPS is False

    trail = []
    out = neighbors._compute_requested_neighbors_vesin([_System("cuda", trail)], calculators=[])
    assert stubbed["seen_devices"] == [["cpu"]]
    assert [s.device for s in out] == ["cuda"]
    assert trail == ["cpu", "cuda"]


def test_override_is_installed_once(stubbed):
    env = _load_env_module()
    env.setup("pet-omol-s", device="cuda")
    wrapped = stubbed["neighbors"]._compute_requested_neighbors_vesin
    env.setup("pet-omol-m", device="cuda")
    assert stubbed["neighbors"]._compute_requested_neighbors_vesin is wrapped


def test_cuda_torch_keeps_gpu_search(stubbed):
    stubbed["torch"].version = types.SimpleNamespace(hip=None, cuda="12.8")
    env = _load_env_module()
    env.setup("pet-oam-xl", device="cuda")
    assert stubbed["neighbors"]._compute_requested_neighbors_vesin is stubbed["original"]
    assert stubbed["neighbors"].HAS_NVALCHEMIOPS is False


def test_missing_private_function_fails_loudly(stubbed):
    del stubbed["neighbors"]._compute_requested_neighbors_vesin
    env = _load_env_module()
    with pytest.raises(RuntimeError, match="_compute_requested_neighbors_vesin"):
        env.setup("pet-omol-l", device="cuda")


def test_setup_passes_pinned_checkpoint_path(stubbed):
    env = _load_env_module()
    env.setup("pet-omol-l", device="cuda")
    assert stubbed["calculator"] == {
        "checkpoint_path": "/cache/models/stub.ckpt",
        "device": "cuda",
    }

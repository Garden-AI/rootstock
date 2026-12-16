"""Tests for the ROCm deepmd env's adjustments to deepmd-kit.

ROCm torch reports AMD GPUs as device type "cuda", so deepmd would hand GPU
coordinates to vesin's NVRTC (CUDA-only) neighbor search. On ROCm, setup()
wraps deepmd's vesin search so it runs on a CPU copy and returns its indices
on the original device, pins the CUDA-source fused kernels off, and loads the
custom-op library ahead of deepmd so a failed load falls back to deepmd's
pure-PyTorch ops instead of raising. On CUDA torch it changes nothing.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

_SAMPLES = Path(__file__).parent.parent.parent / "sample_model_configurations"
_CONFIG = _SAMPLES / "amd_configs" / "deepmd.py"


def _load_env_module():
    spec = importlib.util.spec_from_file_location("deepmd_rocm_env", _CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Device:
    def __init__(self, type_: str):
        self.type = type_


class _Tensor:
    """Stand-in for a torch tensor: records the devices it is copied to."""

    def __init__(self, device: str, trail: list):
        self.device = _Device(device)
        self._trail = trail

    def detach(self):
        return self

    def cpu(self):
        return self.to("cpu")

    def to(self, device):
        device = getattr(device, "type", device)  # a device object or its name
        self._trail.append(device)
        return _Tensor(device, self._trail)


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    captured: dict = {"seen": [], "loaded": [], "cdll": []}

    class VesinNeighborSearch:
        def compute(self, positions, cell, rcut, *, frame=0, return_vectors=False):
            captured["seen"].append(
                {
                    "positions": positions.device.type,
                    "cell": None if cell is None else cell.device.type,
                    "rcut": rcut,
                    "frame": frame,
                    "return_vectors": return_vectors,
                }
            )
            trail = []
            device = positions.device.type
            return _Tensor(device, trail), _Tensor(device, trail), _Tensor(device, trail)

    original_compute = VesinNeighborSearch.compute
    vesin_search = types.ModuleType("deepmd.pt_expt.utils.vesin_search")
    vesin_search.VesinNeighborSearch = VesinNeighborSearch

    lib_dir = tmp_path / "deepmd" / "lib"
    lib_dir.mkdir(parents=True)
    (lib_dir / "libdeepmd_op_pt.so").write_bytes(b"")
    deepmd_env = types.ModuleType("deepmd.env")
    deepmd_env.SHARED_LIB_DIR = lib_dir

    def load_library(path):
        captured["loaded"].append(path)
        if captured.get("load_error"):
            raise captured["load_error"]

    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip="7.2.0", cuda=None)
    torch.ops = types.SimpleNamespace(loaded_libraries=set(), load_library=load_library)

    class DP:
        def __init__(self, model, head=None, **kwargs):
            captured["calculator"] = {"model": model, "head": head, **kwargs}
            self.dp = types.SimpleNamespace(
                get_dim_fparam=lambda: 0, has_chg_spin_ebd=lambda: False
            )

    calculator = types.ModuleType("deepmd.calculator")
    calculator.DP = DP
    download = types.ModuleType("deepmd.pretrained.download")
    download.resolve_model_path = lambda name, *, cache_dir=None: Path(cache_dir) / f"{name}.pt"
    registry = types.ModuleType("deepmd.pretrained.registry")
    registry.MODEL_REGISTRY = {}

    deepmd = types.ModuleType("deepmd")
    pt_expt = types.ModuleType("deepmd.pt_expt")
    utils = types.ModuleType("deepmd.pt_expt.utils")
    deepmd.env = deepmd_env
    pt_expt.utils = utils
    utils.vesin_search = vesin_search
    for name, module in {
        "torch": torch,
        "deepmd": deepmd,
        "deepmd.env": deepmd_env,
        "deepmd.pt_expt": pt_expt,
        "deepmd.pt_expt.utils": utils,
        "deepmd.pt_expt.utils.vesin_search": vesin_search,
        "deepmd.calculator": calculator,
        "deepmd.pretrained": types.ModuleType("deepmd.pretrained"),
        "deepmd.pretrained.download": download,
        "deepmd.pretrained.registry": registry,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    class _Entry:
        def __init__(self, rel: str):
            self._path = Path(rel)

        def match(self, pattern: str) -> bool:
            return self._path.match(pattern)

        def locate(self) -> Path:
            return Path("/env/lib/python3.12/site-packages") / self._path

    captured["mpich_files"] = [_Entry("../../libmpi.so.12"), _Entry("../../mpich/libfabric.so.1")]
    monkeypatch.setattr(
        "importlib.metadata.files",
        lambda dist: captured["mpich_files"] if dist == "mpich" else None,
    )
    monkeypatch.setattr("ctypes.CDLL", lambda path, mode=None: captured["cdll"].append(path))
    monkeypatch.setenv("XDG_CACHE_HOME", "/shared/root/cache")
    monkeypatch.delenv("DP_CUDA_INFER", raising=False)
    monkeypatch.delenv("DEVICE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    captured.update(
        search=VesinNeighborSearch,
        original_compute=original_compute,
        torch=torch,
        deepmd_env=deepmd_env,
        lib=(lib_dir / "libdeepmd_op_pt.so").resolve(),
    )
    return captured


# ---------- neighbor search -----------------------------------------------------


def test_gpu_search_runs_on_cpu_and_returns_to_gpu(stubbed):
    _load_env_module().setup("dpa4-air-omat24", device="cuda")

    trail = []
    out = stubbed["search"]().compute(
        _Tensor("cuda", trail), _Tensor("cuda", trail), 6.0, frame=3, return_vectors=True
    )
    assert stubbed["seen"] == [
        {"positions": "cpu", "cell": "cpu", "rcut": 6.0, "frame": 3, "return_vectors": True}
    ]
    assert [tensor.device.type for tensor in out] == ["cuda", "cuda", "cuda"]


def test_non_periodic_search_keeps_cell_none(stubbed):
    _load_env_module().setup("dpa4-plus-omat24", device="cuda")
    stubbed["search"]().compute(_Tensor("cuda", []), None, 6.0)
    assert stubbed["seen"][0]["cell"] is None
    assert stubbed["seen"][0]["positions"] == "cpu"


def test_cpu_inputs_are_searched_in_place(stubbed):
    _load_env_module().setup("dpa-3.1-3m", device="cpu", head="Omat24")
    trail = []
    out = stubbed["search"]().compute(_Tensor("cpu", trail), None, 6.0)
    assert trail == [], "CPU inputs need no copies"
    assert [tensor.device.type for tensor in out] == ["cpu", "cpu", "cpu"]


def test_override_is_installed_once(stubbed):
    module = _load_env_module()
    module.setup("dpa4-nano-omat24", device="cuda")
    wrapped = stubbed["search"].compute
    module.setup_from_path("/scratch/me/ft.pt", device="cuda")
    assert stubbed["search"].compute is wrapped
    assert wrapped.__wrapped__ is stubbed["original_compute"]


def test_missing_search_class_fails_loudly(stubbed):
    del sys.modules["deepmd.pt_expt.utils.vesin_search"].VesinNeighborSearch
    with pytest.raises(RuntimeError, match="VesinNeighborSearch"):
        _load_env_module().setup("dpa4-mini-omat24", device="cuda")


# ---------- fused kernels ---------------------------------------------------------


def test_cuda_fused_kernels_are_pinned_off(stubbed, monkeypatch):
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    _load_env_module().setup("dpa4-neo-omat24", device="cuda")
    assert os.environ["DP_CUDA_INFER"] == "0"


# ---------- custom-op library ---------------------------------------------------


def test_op_library_is_loaded_ahead_of_deepmd(stubbed):
    _load_env_module().setup("dpa3-omol-large", device="cuda")
    assert stubbed["loaded"] == [str(stubbed["lib"])]
    assert stubbed["cdll"][-1] == "/env/lib/python3.12/site-packages/../../libmpi.so.12"
    assert stubbed["deepmd_env"].SHARED_LIB_DIR == stubbed["lib"].parent


def test_failed_op_library_load_falls_back_to_pytorch_ops(stubbed):
    stubbed["load_error"] = OSError("undefined symbol: _ZN3c10...")
    with pytest.warns(RuntimeWarning, match="pure-PyTorch fallbacks"):
        _load_env_module().setup("dpa-2.4-7m", device="cuda", head="Omat24")
    redirected = stubbed["deepmd_env"].SHARED_LIB_DIR
    assert not (redirected / "libdeepmd_op_pt.so").exists()
    assert stubbed["calculator"]["head"] == "Omat24"


def test_already_loaded_op_library_is_not_reloaded(stubbed):
    stubbed["torch"].ops.loaded_libraries.add(str(stubbed["lib"]))
    _load_env_module().setup("dpa4-air-omat24", device="cuda")
    assert stubbed["loaded"] == []


# ---------- CUDA torch -------------------------------------------------------------


def test_cuda_torch_leaves_deepmd_alone(stubbed):
    stubbed["torch"].version = types.SimpleNamespace(hip=None, cuda="12.8")
    _load_env_module().setup("dpa4-air-omat24", device="cuda")
    assert stubbed["search"].compute is stubbed["original_compute"]
    assert stubbed["loaded"] == []
    assert "DP_CUDA_INFER" not in os.environ

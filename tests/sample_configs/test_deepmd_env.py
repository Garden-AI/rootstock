"""Tests for the deepmd env's loading contract.

deepmd-kit resolves its built-in pretrained models by registry name and
fixes its PyTorch device at first import from the environment; the env file
routes both through Rootstock's conventions — weights into the shared cache
via XDG_CACHE_HOME, the device from the ``device`` argument, an explicit
``head`` for multitask checkpoints, and charge/spin read from the
``atoms.info`` keys the other OMol-trained envs use. Checkpoints the
installed deepmd-kit's registry lacks are added to it by the env file.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from ase import Atoms

from rootstock.environment import parse_verify_kwargs

_SAMPLES = Path(__file__).parent.parent.parent / "sample_model_configurations"
# The ROCm copy shares this contract; with torch reporting a CUDA build (as
# stubbed here) its ROCm adjustments are skipped. test_deepmd_rocm.py covers them.
_CONFIGS = [_SAMPLES / "nvidia_configs" / "deepmd.py", _SAMPLES / "amd_configs" / "deepmd.py"]
_IDS = ["nvidia", "amd"]
_DPA4_SIZES = ("Nano", "Mini", "Neo", "Air", "Plus")


def _load_env_module(config: Path):
    spec = importlib.util.spec_from_file_location(f"deepmd_env_{config.parent.name}", config)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeDeepPot:
    def __init__(self, dim_fparam: int, chg_spin_ebd: bool):
        self._dim_fparam = dim_fparam
        self._chg_spin_ebd = chg_spin_ebd

    def get_dim_fparam(self) -> int:
        return self._dim_fparam

    def has_chg_spin_ebd(self) -> bool:
        return self._chg_spin_ebd


@pytest.fixture(params=_CONFIGS, ids=_IDS)
def stubbed_deepmd(request, monkeypatch):
    """Stub deepmd in sys.modules; capture what setup() passes to each piece."""
    captured: dict = {"model_traits": (0, False), "config": request.param}

    class DP:
        def __init__(self, model, head=None, **kwargs):
            captured["calculator"] = {"model": model, "head": head, **kwargs}
            self.dp = _FakeDeepPot(*captured["model_traits"])
            self.results = {}

        def calculate(self, atoms=None, properties=None, system_changes=None):
            # deepmd 3.2.1 reads these keys from atoms.info and calls .reshape
            # on them (charge_spin unconverted), so a list fails here as it
            # does in deepmd.
            info = dict(atoms.info)
            for key, width in (("fparam", self.dp.get_dim_fparam()), ("charge_spin", 2)):
                if key in info:
                    info[key] = info[key].reshape(1, width).tolist()
            captured["calc_info"] = info

    # deepmd 3.2.1's registry, as far as these tests read it: resolving a
    # name it does not list is an error, as in deepmd.
    captured["registry"] = {
        name: {"urls": [], "filename": f"{name}.pt", "sha256": "0" * 64}
        for name in (
            "DPA-3.3-1M",
            "DPA-3.2-5M",
            "DPA-3.1-3M",
            "DPA-2.4-7M",
            "DPA3-Omol-Large",
            *(f"DPA4-{size}-OMat24-v20260805" for size in _DPA4_SIZES),
        )
    }

    def resolve_model_path(name, *, cache_dir=None):
        if name not in captured["registry"]:
            raise ValueError(f"Unknown model: {name}")
        captured["resolve"] = {"name": name, "cache_dir": cache_dir}
        return Path(cache_dir) / captured["registry"][name]["filename"]

    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip=None, cuda="12.8")
    deepmd = types.ModuleType("deepmd")
    calculator = types.ModuleType("deepmd.calculator")
    calculator.DP = DP
    pretrained = types.ModuleType("deepmd.pretrained")
    download = types.ModuleType("deepmd.pretrained.download")
    download.resolve_model_path = resolve_model_path
    registry = types.ModuleType("deepmd.pretrained.registry")
    registry.MODEL_REGISTRY = captured["registry"]
    for name, module in {
        "torch": torch,
        "deepmd": deepmd,
        "deepmd.calculator": calculator,
        "deepmd.pretrained": pretrained,
        "deepmd.pretrained.download": download,
        "deepmd.pretrained.registry": registry,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setenv("XDG_CACHE_HOME", "/shared/root/cache")
    monkeypatch.delenv("DEVICE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    # The mpich wheel's bundled libfabric, as importlib.metadata reports it
    # (RECORD paths are site-packages-relative), and the ctypes load call.
    class _Entry:
        def __init__(self, rel: str):
            self._path = Path(rel)

        def match(self, pattern: str) -> bool:
            return self._path.match(pattern)

        def locate(self) -> Path:
            return Path("/shared/root/envs/deepmd/lib/python3.11/site-packages") / self._path

    captured["mpich_files"] = [_Entry("../../libmpi.so.12"), _Entry("../../mpich/libfabric.so.1")]
    monkeypatch.setattr(
        "importlib.metadata.files",
        lambda dist: captured["mpich_files"] if dist == "mpich" else None,
    )
    captured["cdll"] = []
    monkeypatch.setattr(
        "ctypes.CDLL", lambda path, mode=None: captured["cdll"].append((path, mode))
    )
    return captured


# ---------- registry resolution + head selection --------------------------------


def test_setup_resolves_registry_name_into_shared_cache(stubbed_deepmd):
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa-3.2-5m", device="cuda", head="OMat24")

    assert stubbed_deepmd["resolve"] == {
        "name": "DPA-3.2-5M",
        "cache_dir": Path("/shared/root/cache/deepmd/pretrained/models"),
    }
    assert stubbed_deepmd["calculator"] == {
        "model": "/shared/root/cache/deepmd/pretrained/models/DPA-3.2-5M.pt",
        "head": "OMat24",
    }


def test_multitask_checkpoint_requires_head(stubbed_deepmd):
    module = _load_env_module(stubbed_deepmd["config"])
    with pytest.raises(ValueError, match="OMat24"):
        module.setup("dpa-3.2-5m", device="cuda")
    assert "resolve" not in stubbed_deepmd, "must fail before touching the cache"


def test_single_task_checkpoint_takes_no_head(stubbed_deepmd):
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa3-omol-large", device="cuda")
    assert stubbed_deepmd["calculator"]["head"] is None


def test_extra_kwargs_reach_the_calculator(stubbed_deepmd):
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa4-mini-omat24", device="cuda", nlist_backend="ase")
    assert stubbed_deepmd["calculator"]["nlist_backend"] == "ase"


@pytest.mark.parametrize("config", _CONFIGS, ids=_IDS)
def test_every_multitask_id_has_a_verify_head(config):
    module = _load_env_module(config)
    verify = parse_verify_kwargs(config)
    for ckpt, heads in module.HEADS.items():
        assert ckpt in module.CHECKPOINTS
        head = verify[ckpt]["head"]
        assert head.lower() in {h.lower() for h in heads}
    for ckpt in module.CHECKPOINTS:
        if ckpt not in module.HEADS and ckpt != "dpa:custom":
            assert ckpt not in verify, f"{ckpt} is single-task and needs no verify head"


# ---------- checkpoints outside deepmd's registry --------------------------------


def test_omol25_checkpoint_is_registered_then_resolved(stubbed_deepmd):
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa4-air-omol25", device="cuda")

    name = "DPA4-Air-OMol25-100M-v20260820"
    assert stubbed_deepmd["registry"][name] == {
        "urls": [
            "https://huggingface.co/deepmodelingcommunity/DPA4-OMol/resolve/main/"
            "DPA4-Air-OMol25-100M-v20260820.pt?download=true"
        ],
        "filename": "DPA4-Air-OMol25-100M-v20260820.pt",
        "sha256": "7967e59eb0e9454f595a2116bec5daf6672b420c08c9d4d88a665ee363b9a1b6",
    }
    assert stubbed_deepmd["resolve"]["name"] == name
    assert stubbed_deepmd["calculator"] == {
        "model": f"/shared/root/cache/deepmd/pretrained/models/{name}.pt",
        "head": None,
    }


def test_a_name_deepmd_already_lists_keeps_its_entry(stubbed_deepmd):
    """A later deepmd-kit that ships these names brings its own sources."""
    upstream = {"urls": ["https://mirror"], "filename": "upstream.pt", "sha256": "1" * 64}
    stubbed_deepmd["registry"]["DPA4-Air-OMol25-100M-v20260820"] = upstream
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa4-air-omol25", device="cuda")

    assert stubbed_deepmd["registry"]["DPA4-Air-OMol25-100M-v20260820"] is upstream
    assert stubbed_deepmd["calculator"]["model"].endswith("/upstream.pt")


@pytest.mark.parametrize("config", _CONFIGS, ids=_IDS)
def test_every_upstream_name_resolves(config, stubbed_deepmd):
    """Each shipped id maps to a name deepmd lists or one the env adds."""
    module = _load_env_module(config)
    known = set(stubbed_deepmd["registry"]) | set(module.HF_CHECKPOINTS)
    shipped = {name for name in module.CHECKPOINTS.values() if name is not None}
    assert shipped <= known
    assert set(module.HF_CHECKPOINTS) <= shipped, "an added name no id uses"
    for repo, sha256 in module.HF_CHECKPOINTS.values():
        assert repo and "/" not in repo
        assert len(sha256) == 64 and set(sha256) <= set("0123456789abcdef")


# ---------- device selection ----------------------------------------------------


def test_indexed_cuda_device_sets_local_rank(stubbed_deepmd, monkeypatch):
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa3-omol-large", device="cuda:2")
    import os

    assert os.environ["LOCAL_RANK"] == "2"
    assert "DEVICE" not in os.environ


def test_cpu_device_sets_deepmd_device_env(stubbed_deepmd):
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa3-omol-large", device="cpu")
    import os

    assert os.environ["DEVICE"] == "cpu"


# ---------- libfabric preload -----------------------------------------------------


def test_bundled_libfabric_is_preloaded_globally_before_deepmd(stubbed_deepmd):
    import ctypes

    module = _load_env_module(stubbed_deepmd["config"])
    module.setup("dpa3-omol-large", device="cpu")
    assert stubbed_deepmd["cdll"] == [
        ("/shared/root/envs/deepmd/lib/mpich/libfabric.so.1", ctypes.RTLD_GLOBAL)
    ]


def test_libfabric_preload_is_skipped_when_mpich_ships_none(stubbed_deepmd, monkeypatch):
    stubbed_deepmd["mpich_files"] = []
    monkeypatch.setattr("sys.prefix", "/nonexistent/prefix")
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup_from_path("/scratch/me/ft.pt", device="cpu")
    assert stubbed_deepmd["cdll"] == []
    assert stubbed_deepmd["calculator"]["model"] == "/scratch/me/ft.pt"


# ---------- custom weights -------------------------------------------------------


def test_setup_from_path_loads_the_file_directly(stubbed_deepmd):
    module = _load_env_module(stubbed_deepmd["config"])
    module.setup_from_path("/scratch/me/ft.pt", device="cpu", head="MyHead")
    assert "resolve" not in stubbed_deepmd
    assert stubbed_deepmd["calculator"] == {"model": "/scratch/me/ft.pt", "head": "MyHead"}


# ---------- charge/spin translation --------------------------------------------


def _water():
    atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [0.24, 0.93, 0]])
    atoms.info["charge"] = 1
    atoms.info["spin"] = 2
    return atoms


def test_charge_spin_become_fparam_for_fparam_models(stubbed_deepmd):
    stubbed_deepmd["model_traits"] = (2, False)
    module = _load_env_module(stubbed_deepmd["config"])
    calc = module.setup("dpa3-omol-large", device="cpu")
    atoms = _water()
    calc.calculate(atoms)

    assert stubbed_deepmd["calc_info"]["fparam"] == [[1.0, 2.0]]
    assert "charge_spin" not in stubbed_deepmd["calc_info"]
    assert "fparam" not in atoms.info, "the caller's atoms must not be mutated"


def test_charge_spin_become_charge_spin_for_embedding_models(stubbed_deepmd):
    stubbed_deepmd["model_traits"] = (0, True)
    module = _load_env_module(stubbed_deepmd["config"])
    calc = module.setup("dpa-3.3-1m", device="cpu", head="OMat24")
    calc.calculate(_water())

    assert stubbed_deepmd["calc_info"]["charge_spin"] == [[1.0, 2.0]]
    assert "fparam" not in stubbed_deepmd["calc_info"]


def test_explicit_fparam_wins_over_charge_spin(stubbed_deepmd):
    stubbed_deepmd["model_traits"] = (2, False)
    module = _load_env_module(stubbed_deepmd["config"])
    calc = module.setup("dpa3-omol-large", device="cpu")
    atoms = _water()
    atoms.info["fparam"] = [0.0, 1.0]
    calc.calculate(atoms)
    assert stubbed_deepmd["calc_info"]["fparam"] == [[0.0, 1.0]]


def test_models_with_both_inputs_get_charge_spin_in_both(stubbed_deepmd):
    """DPA3-Omol-Large and DPA-3.3-1M declare two frame parameters and the
    charge/spin embedding; deepmd needs arrays for both."""
    stubbed_deepmd["model_traits"] = (2, True)
    module = _load_env_module(stubbed_deepmd["config"])
    calc = module.setup("dpa3-omol-large", device="cpu")
    calc.calculate(_water())

    assert stubbed_deepmd["calc_info"]["fparam"] == [[1.0, 2.0]]
    assert stubbed_deepmd["calc_info"]["charge_spin"] == [[1.0, 2.0]]


def test_forwarded_charge_spin_list_is_converted(stubbed_deepmd):
    """atoms.info crosses to the worker as JSON, so a caller's charge_spin
    array arrives as a list."""
    stubbed_deepmd["model_traits"] = (0, True)
    module = _load_env_module(stubbed_deepmd["config"])
    calc = module.setup("dpa-3.3-1m", device="cpu", head="OMol25")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
    atoms.info["charge_spin"] = [0, 3]
    calc.calculate(atoms)

    assert stubbed_deepmd["calc_info"]["charge_spin"] == [[0.0, 3.0]]
    assert atoms.info["charge_spin"] == [0, 3], "the caller's atoms must not be mutated"


def test_models_without_charge_spin_inputs_are_left_alone(stubbed_deepmd):
    stubbed_deepmd["model_traits"] = (0, False)
    module = _load_env_module(stubbed_deepmd["config"])
    calc = module.setup("dpa4-mini-omat24", device="cpu")
    calc.calculate(_water())
    assert "fparam" not in stubbed_deepmd["calc_info"]
    assert "charge_spin" not in stubbed_deepmd["calc_info"]


def test_atoms_without_charge_spin_pass_through_untouched(stubbed_deepmd):
    stubbed_deepmd["model_traits"] = (2, True)
    module = _load_env_module(stubbed_deepmd["config"])
    calc = module.setup("dpa3-omol-large", device="cpu")
    calc.calculate(Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]))
    assert stubbed_deepmd["calc_info"] == {}


# ---------- vendor parity ---------------------------------------------------------


def test_vendor_copies_host_the_same_checkpoints():
    nvidia, amd = (_load_env_module(config) for config in _CONFIGS)
    assert amd.CHECKPOINTS == nvidia.CHECKPOINTS
    assert amd.HEADS == nvidia.HEADS
    assert amd.HF_CHECKPOINTS == nvidia.HF_CHECKPOINTS
    assert parse_verify_kwargs(_CONFIGS[1]) == parse_verify_kwargs(_CONFIGS[0])

"""Tests for the sample configs' ``setup_from_path`` hooks (custom checkpoints).

The envs shipped for both vendors (present in nvidia_configs *and*
amd_configs) are the canonical set for ``:custom`` checkpoints (user-supplied
weights via ``weights=`` / ``--weights``): both copies must declare the hook,
with the contract signature
``setup_from_path(path, device="cuda", **extras-with-defaults)``, and the
signatures must not drift between vendor copies.

The env files' module level is stdlib-only, so they import without torch or
the model packages installed; the orb functional tests stub those modules.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from rootstock.environment import declares_setup_from_path, parse_custom_checkpoint_ids

_SAMPLES = Path(__file__).parent.parent.parent / "sample_model_configurations"
_NVIDIA = _SAMPLES / "nvidia_configs"
_AMD = _SAMPLES / "amd_configs"

_DUAL_VENDOR_ENVS = sorted(p.stem for p in _AMD.glob("*.py") if (_NVIDIA / p.name).exists())

# Dual-vendor envs that knowingly ship without custom-checkpoint support.
# pet: upet's UPETCalculator(checkpoint_path=) parses model/size/version out
# of the filename, so an arbitrarily named fine-tune can't load through it;
# custom PET weights need a different loader first.
_NO_CUSTOM_WEIGHTS = frozenset({"pet"})

_HOOKED_DUAL_VENDOR_ENVS = [env for env in _DUAL_VENDOR_ENVS if env not in _NO_CUSTOM_WEIGHTS]

# Every config that declares the hook, in either vendor dir — all of them
# must honor the signature contract, dual-vendor or not.
_HOOK_DECLARING_CONFIGS = sorted(
    (p for vendor in (_NVIDIA, _AMD) for p in vendor.glob("*.py") if declares_setup_from_path(p)),
    key=lambda p: (p.parent.name, p.name),
)


def _fn_args(config: Path, fn_name: str) -> ast.arguments | None:
    tree = ast.parse(config.read_text(), filename=str(config))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return node.args
    return None


def _hook_args(config: Path) -> ast.arguments | None:
    return _fn_args(config, "setup_from_path")


# ---------- parity + signature contract --------------------------------------


def test_dual_vendor_set_is_nonempty():
    """Guard against the glob silently matching nothing after a reorg."""
    assert _DUAL_VENDOR_ENVS


@pytest.mark.parametrize("vendor_dir", [_NVIDIA, _AMD], ids=["nvidia", "amd"])
@pytest.mark.parametrize("env", _HOOKED_DUAL_VENDOR_ENVS)
def test_dual_vendor_envs_declare_hook(env, vendor_dir):
    assert declares_setup_from_path(vendor_dir / f"{env}.py"), (
        f"{vendor_dir.name}/{env}.py must declare setup_from_path — every "
        f"dual-vendor env supports custom checkpoints"
    )


@pytest.mark.parametrize("vendor_dir", [_NVIDIA, _AMD], ids=["nvidia", "amd"])
@pytest.mark.parametrize("env", sorted(_NO_CUSTOM_WEIGHTS))
def test_exempt_envs_are_still_exempt(env, vendor_dir):
    """An exemption must name a dual-vendor env that still lacks the hook in
    both copies; drop it from _NO_CUSTOM_WEIGHTS once the hook lands."""
    assert env in _DUAL_VENDOR_ENVS, f"{env} is no longer a dual-vendor env"
    assert not declares_setup_from_path(vendor_dir / f"{env}.py"), (
        f"{vendor_dir.name}/{env}.py now declares setup_from_path — remove "
        f"{env!r} from _NO_CUSTOM_WEIGHTS"
    )


@pytest.mark.parametrize(
    "config",
    _HOOK_DECLARING_CONFIGS,
    ids=[f"{p.parent.name}/{p.stem}" for p in _HOOK_DECLARING_CONFIGS],
)
def test_hook_signature_contract(config):
    """First param `path`, then `device` with a default, extras all defaulted
    — so a `:custom` checkpoint without setup_kwargs works for every env."""
    args = _hook_args(config)
    names = [a.arg for a in args.args]
    assert names[:2] == ["path", "device"]
    # Everything after `path` has a default.
    assert len(args.defaults) == len(args.args) - 1


@pytest.mark.parametrize("env", _HOOKED_DUAL_VENDOR_ENVS)
def test_hook_signature_matches_across_vendors(env):
    nvidia = _hook_args(_NVIDIA / f"{env}.py")
    amd = _hook_args(_AMD / f"{env}.py")
    assert ast.dump(nvidia) == ast.dump(amd), (
        f"setup_from_path signature drifted between nvidia_configs/{env}.py "
        f"and amd_configs/{env}.py"
    )


# ---------- ':custom' entries <-> hook -----------------------------------------

_ALL_CONFIGS = sorted(
    (p for vendor in (_NVIDIA, _AMD) for p in vendor.glob("*.py")),
    key=lambda p: (p.parent.name, p.name),
)


@pytest.mark.parametrize(
    "config", _ALL_CONFIGS, ids=[f"{p.parent.name}/{p.stem}" for p in _ALL_CONFIGS]
)
def test_setup_hooks_accept_arbitrary_kwargs(config):
    """Every setup/setup_from_path takes **kwargs and forwards them to the
    calculator constructor — the user escape hatch (setup_kwargs= / --kwarg)
    for constructor knobs the config doesn't name explicitly."""
    for fn_name in ("setup", "setup_from_path"):
        args = _fn_args(config, fn_name)
        if args is None:
            continue
        assert args.kwarg is not None, (
            f"{config.parent.name}/{config.name}: {fn_name} must declare a "
            f"**kwargs catch-all forwarded to the calculator constructor"
        )


@pytest.mark.parametrize(
    "config", _ALL_CONFIGS, ids=[f"{p.parent.name}/{p.stem}" for p in _ALL_CONFIGS]
)
def test_custom_entries_iff_hook(config):
    """'<family>:custom' CHECKPOINTS entries and the setup_from_path hook
    only work together: an entry without the hook would resolve (and be
    listed) but always fail to load, and a hook without an entry is
    invisible to users."""
    custom_ids = parse_custom_checkpoint_ids(config)
    if declares_setup_from_path(config):
        assert custom_ids, (
            f"{config.parent.name}/{config.name} declares setup_from_path "
            f"but no '<family>:custom' CHECKPOINTS entry"
        )
    else:
        assert not custom_ids, (
            f"{config.parent.name}/{config.name} declares {custom_ids} "
            f"without a setup_from_path hook"
        )


@pytest.mark.parametrize("env", _DUAL_VENDOR_ENVS)
def test_custom_entries_match_across_vendors(env):
    nvidia = parse_custom_checkpoint_ids(_NVIDIA / f"{env}.py")
    amd = parse_custom_checkpoint_ids(_AMD / f"{env}.py")
    assert nvidia == amd, (
        f"':custom' entries drifted between nvidia_configs/{env}.py and amd_configs/{env}.py"
    )


# ---------- orb: the one hook with logic (arch routing) -----------------------


def _load_env_module(configs_dir: Path, name: str):
    spec = importlib.util.spec_from_file_location(
        f"{configs_dir.name}_{name}", configs_dir / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_orb_models(monkeypatch, calls: dict):
    """Stub torch + orb_models in sys.modules so the hook runs without them."""
    torch = types.ModuleType("torch")
    torch.device = lambda spec: f"device({spec})"

    pretrained = types.ModuleType("orb_models.forcefield.pretrained")

    def orb_v2(weights_path=None, device=None):
        calls["weights_path"] = weights_path
        calls["load_device"] = device
        return "orbff"

    pretrained.orb_v2 = orb_v2

    class ORBCalculator:
        def __init__(self, orbff, device=None):
            calls["calculator"] = (orbff, device)

    calculator = types.ModuleType("orb_models.forcefield.calculator")
    calculator.ORBCalculator = ORBCalculator
    forcefield = types.ModuleType("orb_models.forcefield")
    forcefield.pretrained = pretrained
    orb_models = types.ModuleType("orb_models")

    for name, module in {
        "torch": torch,
        "orb_models": orb_models,
        "orb_models.forcefield": forcefield,
        "orb_models.forcefield.pretrained": pretrained,
        "orb_models.forcefield.calculator": calculator,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture(params=[_NVIDIA, _AMD], ids=["nvidia", "amd"])
def orb_env(request, monkeypatch):
    calls: dict = {}
    _install_fake_orb_models(monkeypatch, calls)
    return _load_env_module(request.param, "orb"), calls


def test_orb_hook_loads_file_via_arch_loader(orb_env):
    module, calls = orb_env
    module.setup_from_path("/scratch/me/ft.ckpt", device="cpu")
    assert calls["weights_path"] == "/scratch/me/ft.ckpt"
    assert calls["load_device"] == "device(cpu)"
    assert calls["calculator"] == ("orbff", "device(cpu)")


def test_orb_hook_default_arch_is_orb_v2(orb_env):
    module, calls = orb_env
    module.setup_from_path("/scratch/me/ft.ckpt", device="cpu", arch="orb-v2")
    default_calls = dict(calls)
    module.setup_from_path("/scratch/me/ft.ckpt", device="cpu")
    assert calls == default_calls


def test_orb_hook_rejects_unknown_arch(orb_env):
    module, _ = orb_env
    with pytest.raises(ValueError, match="unknown orb architecture"):
        module.setup_from_path("/scratch/me/ft.ckpt", device="cpu", arch="not-a-model")

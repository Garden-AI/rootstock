# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "deepmd-kit[torch]>=3.2.0",
#     "ase>=3.23",
#     # deepmd-kit's torch extra pins torch==2.11.0.*. Listed here too so the
#     # explicit cu128 index below routes it: an `explicit` index is only
#     # consulted for packages named in `dependencies`, and PyPI's torch 2.11
#     # wheels bundle CUDA 13, which needs a newer driver than most clusters run.
#     "torch>=2.11,<2.12",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""DeePMD-kit env — hosts the DPA foundation models built into deepmd-kit.

The upstream strings are the names deepmd-kit's own pretrained-model registry
knows (the same ones ``dp pretrained download`` accepts). Weights are fetched
from Hugging Face with sha256 verification into the shared model cache and
loaded from that local file, so serving needs no network.

The DPA4 OMol25 checkpoints are published in the same Hugging Face
organization but are not in the registry of deepmd-kit 3.2. setup() adds
them to it (see HF_CHECKPOINTS), named after their files as the registry's
own DPA4 entries are, so they download and verify the same way.

Multitask checkpoints (the OpenLAM DPA-2.4 / DPA-3.x models) carry one
fitting head per training dataset and require ``head=`` selecting one —
``setup_kwargs={"head": "OMat24"}`` on RootstockCalculator, or
``--kwarg head=OMat24`` for ``rootstock add``. Valid heads per checkpoint
are listed in HEADS; pick the dataset closest to your system and check it
covers your elements. Single-task checkpoints take no head.

Charge and spin: checkpoints trained with charge/spin inputs
(DPA3-Omol-Large, DPA-3.2-5M, DPA-3.3-1M, the DPA4 OMol25 models) read
them from ``atoms.info["charge"]`` and ``atoms.info["spin"]`` (spin =
multiplicity 2S+1), the convention the other OMol-trained envs use.
Without them the model's trained-in default (neutral singlet) applies.
deepmd's native ``fparam`` / ``charge_spin`` info keys still work and take
precedence.

Device: deepmd's PyTorch backend fixes its device at first import from the
environment (``DEVICE=cpu`` for CPU, otherwise ``cuda:{LOCAL_RANK}``), so
setup() sets those variables before importing deepmd.

MPI: the deepmd-kit wheel preloads ``libmpi.so.12`` from the ``mpich`` wheel
at import (its custom-op library links MPI, used only by the LAMMPS
plugin). That libmpi needs the libfabric bundled next to it under
``lib/mpich/``; on Cray systems the module environment puts the system
libfabric on ``LD_LIBRARY_PATH``, which outranks the wheel's RUNPATH and
lacks the ``FABRIC_1.9`` symbol version libmpi wants. setup() therefore
loads the bundled libfabric by absolute path first, so the dynamic linker
reuses it when libmpi asks for ``libfabric.so.1``.

Licenses: the DPA-2 / DPA-3 checkpoints are CC-BY-4.0; the DPA4 checkpoints
are CC-BY-NC-4.0 (non-commercial).
"""

import ctypes
import os
import sys
from importlib import metadata
from pathlib import Path

CHECKPOINTS = {
    # Single-task checkpoints: no head selection.
    "dpa3-omol-large": "DPA3-Omol-Large",
    "dpa4-nano-omat24": "DPA4-Nano-OMat24-v20260805",
    "dpa4-mini-omat24": "DPA4-Mini-OMat24-v20260805",
    "dpa4-neo-omat24": "DPA4-Neo-OMat24-v20260805",
    "dpa4-air-omat24": "DPA4-Air-OMat24-v20260805",
    "dpa4-plus-omat24": "DPA4-Plus-OMat24-v20260805",
    # Molecular models trained on the OMol25 100M split; they take charge
    # and spin (see the module docstring).
    "dpa4-nano-omol25": "DPA4-Nano-OMol25-100M-v20260820",
    "dpa4-mini-omol25": "DPA4-Mini-OMol25-100M-v20260820",
    "dpa4-neo-omol25": "DPA4-Neo-OMol25-100M-v20260820",
    "dpa4-air-omol25": "DPA4-Air-OMol25-100M-v20260820",
    "dpa4-plus-omol25": "DPA4-Plus-OMol25-100M-v20260820",
    # Multitask OpenLAM checkpoints: head= required (see HEADS).
    "dpa-3.3-1m": "DPA-3.3-1M",
    "dpa-3.2-5m": "DPA-3.2-5M",
    "dpa-3.1-3m": "DPA-3.1-3M",
    "dpa-2.4-7m": "DPA-2.4-7M",
    # Your own DeePMD-kit model — a training checkpoint (.pt) or frozen model
    # (.pth): pair with weights= (loaded via setup_from_path).
    "dpa:custom": None,
}

# Fitting heads of the multitask checkpoints (the upstream `model-branch`
# names). Aliases such as "Default" or "materials" are accepted too, and
# matching is case-insensitive.
_OPENLAM_V2_HEADS = (
    "OMat24",
    "OMol25",
    "MPTrj",
    "OC20M",
    "OC22",
    "ODAC23",
    "Alex2D",
    "MPGen_OpenCSP",
    "Domains_Alloy",
    "Domains_Anode",
    "Domains_Cluster",
    "Domains_FerroEle",
    "Domains_SSE_PBE",
    "Domains_SemiCond",
    "H2O_H2O_PD",
    "Metals_AlMgCu",
    "Metals_AgAu_PBED3",
    "Others_In2Se3",
    "Alloy_APEX",
    "SSE_ABACUS",
    "Hybrid_Perovskite",
    "Electrolyte",
    "Organic_Reactions",
)
_OPENLAM_V1_HEADS = (
    "Omat24",
    "MP_traj_v024_alldata_mixu",
    "OC20M",
    "OC22",
    "ODAC23",
    "Alex2D",
    "SPICE2",
    "Domains_Alloy",
    "Domains_Anode",
    "Domains_Cluster",
    "Domains_Drug",
    "Domains_FerroEle",
    "Domains_SSE_PBE",
    "Domains_SSE_PBESol",
    "Domains_SemiCond",
    "Domains_Transition1x",
    "H2O_H2O_PD",
    "Metals_AlMgCu",
    "Metals_Sn",
    "Metals_Ti",
    "Metals_V",
    "Metals_W",
    "Metals_AgAu_PBED3",
    "Others_HfO2",
    "Others_In2Se3",
    "Alloy_tongqi",
    "SSE_ABACUS",
    "Hybrid_Perovskite",
    "solvated_protein_fragments",
    "Electrolyte",
    "Organic_Reactions",
)
HEADS = {
    "dpa-3.3-1m": _OPENLAM_V2_HEADS,
    "dpa-3.2-5m": _OPENLAM_V2_HEADS,
    "dpa-3.1-3m": _OPENLAM_V1_HEADS,
    "dpa-2.4-7m": _OPENLAM_V1_HEADS,
}

# Head used when verification runs with no user selection. Users still select
# explicitly. The custom entry's value is forwarded to whichever shipped
# checkpoint the weights= leg borrows: single-task checkpoints ignore it.
VERIFY_KWARGS = {
    "dpa-3.3-1m": {"head": "OMat24"},
    "dpa-3.2-5m": {"head": "OMat24"},
    "dpa-3.1-3m": {"head": "Omat24"},
    "dpa-2.4-7m": {"head": "Omat24"},
    "dpa:custom": {"head": "OMat24"},
}

# Checkpoints deepmd-kit's registry does not list: upstream name ->
# (Hugging Face repository under deepmodelingcommunity, sha256 of the .pt).
HF_CHECKPOINTS = {
    "DPA4-Nano-OMol25-100M-v20260820": (
        "DPA4-OMol",
        "cf47f6e407f2c7e57408d72bc7c23f8940c9016fcd744e9dbf2c07783fff84c0",
    ),
    "DPA4-Mini-OMol25-100M-v20260820": (
        "DPA4-OMol",
        "ae8c2574df58b527f84b5eac4631bd2f5722d99dc62c2b826bea365b02df033c",
    ),
    "DPA4-Neo-OMol25-100M-v20260820": (
        "DPA4-OMol",
        "cea42bb756ff4397005a4fe5b001069f016ed5440661a0e0fb281b2362419fb4",
    ),
    "DPA4-Air-OMol25-100M-v20260820": (
        "DPA4-OMol",
        "7967e59eb0e9454f595a2116bec5daf6672b420c08c9d4d88a665ee363b9a1b6",
    ),
    "DPA4-Plus-OMol25-100M-v20260820": (
        "DPA4-OMol",
        "79167a61dedefb6d0c242377369856e45acfb4ee76a9268ce74d1baae88bb67a",
    ),
}


def _register_hf_checkpoints() -> None:
    """Add HF_CHECKPOINTS to deepmd's pretrained-model registry.

    A name the installed deepmd-kit already lists keeps deepmd's own entry.
    """
    from deepmd.pretrained.registry import MODEL_REGISTRY

    for name, (repo, sha256) in HF_CHECKPOINTS.items():
        url = (
            f"https://huggingface.co/deepmodelingcommunity/{repo}"
            f"/resolve/main/{name}.pt?download=true"
        )
        MODEL_REGISTRY.setdefault(name, {"urls": [url], "filename": f"{name}.pt", "sha256": sha256})


def _cache_dir() -> Path:
    """Where the registry downloads land: deepmd's default layout, relocated
    into the shared model cache."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "deepmd" / "pretrained" / "models"


def _select_device(device: str) -> None:
    """Point deepmd's PyTorch backend at ``device``.

    The backend reads its device once, when ``deepmd.pt.utils.env`` is first
    imported: ``DEVICE=cpu`` forces CPU, otherwise it uses
    ``cuda:{LOCAL_RANK}`` (LOCAL_RANK defaulting to 0). There is no per-call
    device argument, so this must run before the first deepmd import.
    """
    if device == "cpu":
        os.environ["DEVICE"] = "cpu"
    elif device.startswith("cuda:"):
        os.environ["LOCAL_RANK"] = device.split(":", 1)[1]


def _bundled_libfabric() -> Path | None:
    """The libfabric shipped inside the ``mpich`` wheel, if installed."""
    try:
        files = metadata.files("mpich") or []
    except metadata.PackageNotFoundError:
        files = []
    for entry in files:
        if entry.match("mpich/libfabric.so.1"):
            return Path(entry.locate()).resolve()
    fallback = Path(sys.prefix) / "lib" / "mpich" / "libfabric.so.1"
    return fallback if fallback.is_file() else None


def _preload_bundled_libfabric() -> None:
    """Load the wheel's own libfabric before deepmd pulls in libmpi.

    Must run before the first deepmd import: once ``libmpi.so.12`` has
    resolved ``libfabric.so.1`` against whatever LD_LIBRARY_PATH offered
    (the Cray system copy, on Delta), the choice is fixed for the process.
    A library already loaded under that soname is reused instead.
    """
    lib = _bundled_libfabric()
    if lib is not None:
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


def _calculator_class():
    """deepmd's ASE calculator, reading charge/spin the way the other envs do."""
    from ase.calculators.calculator import all_changes
    from deepmd.calculator import DP

    class RootstockDP(DP):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # A DPA model takes charge/spin as its two frame parameters
            # (DPA-3.2-5M), through a dedicated charge/spin embedding (DPA4
            # OMol25), or both (DPA3-Omol-Large, DPA-3.3-1M); each declared
            # input gets them.
            self._charge_spin_as_fparam = self.dp.get_dim_fparam() == 2
            self._charge_spin_embedded = self.dp.has_chg_spin_ebd()

        def calculate(
            self,
            atoms=None,
            properties=("energy", "forces", "virial"),
            system_changes=all_changes,
        ):
            keys = ("charge", "spin", "fparam", "charge_spin")
            if atoms is not None and any(key in atoms.info for key in keys):
                import numpy as np

                atoms = atoms.copy()
                info = atoms.info
                charge_spin = [float(info.get("charge", 0)), float(info.get("spin", 1))]
                if self._charge_spin_as_fparam:
                    info.setdefault("fparam", charge_spin)
                if self._charge_spin_embedded:
                    info.setdefault("charge_spin", charge_spin)
                # deepmd calls .reshape on charge_spin as given, and atoms.info
                # values forwarded from the client arrive as plain lists.
                for key in ("fparam", "charge_spin"):
                    if key in info:
                        info[key] = np.asarray(info[key], dtype=float)
            super().calculate(atoms, list(properties), system_changes)

    return RootstockDP


def setup(checkpoint: str, device: str = "cuda", head: str | None = None, **kwargs):
    """
    Load a DeePMD-kit calculator for a built-in pretrained model.

    Args:
        checkpoint: Canonical checkpoint id, must be a key of CHECKPOINTS.
        device: PyTorch device string (e.g., "cuda", "cuda:0", "cpu").
        head: Fitting head of a multitask checkpoint (see HEADS). Required
            for those; ignored by single-task checkpoints.

    Returns:
        ASE-compatible calculator.
    """
    if checkpoint in HEADS and head is None:
        raise ValueError(
            f"{checkpoint} is multitask and has no default head - select one "
            f'with setup_kwargs={{"head": ...}}: one of {", ".join(HEADS[checkpoint])}'
        )
    _select_device(device)
    _preload_bundled_libfabric()

    from deepmd.pretrained.download import resolve_model_path

    _register_hf_checkpoints()
    # Resolves the registry name to a sha256-verified local file, downloading
    # only when it is missing from the cache (at `rootstock add` time).
    weights = resolve_model_path(CHECKPOINTS[checkpoint], cache_dir=_cache_dir())
    return _calculator_class()(model=str(weights), head=head, **kwargs)


def setup_from_path(path: str, device: str = "cuda", head: str | None = None, **kwargs):
    # Custom checkpoints (`:custom` ids with user weights): DP loads a training
    # checkpoint (.pt) or a frozen model (.pth) straight from a path. A
    # multitask fine-tune needs its head (setup_kwargs={"head": ...} /
    # --kwarg head=...) unless it declares a default; single-task ones
    # take none.
    _select_device(device)
    _preload_bundled_libfabric()
    return _calculator_class()(model=path, head=head, **kwargs)

# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     # 0.3.1 is the first release whose model registry includes PET-OMol.
#     "upet>=0.3.1",
#     # The ROCm neighbor-list override in setup() replaces a private function
#     # of this package, checked against 0.1.4 and 0.1.5.
#     "metatomic-ase>=0.1.4,<0.2",
#     "ase>=3.22",
#     # upet pulls nvalchemi-toolkit-ops, whose 0.4+ releases need torch>=2.8
#     # at runtime. 2.9 is the newest torch on the ROCm 6.4 index.
#     "torch>=2.8,<2.10",
#     # torch's ROCm wheels depend on this; it lives only on the ROCm
#     # index, so it must be a direct dep for [tool.uv.sources] to route it.
#     "pytorch-triton-rocm",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-rocm" }
# pytorch-triton-rocm = { index = "pytorch-rocm" }
#
# [[tool.uv.index]]
# name = "pytorch-rocm"
# url = "https://download.pytorch.org/whl/rocm6.4"
# explicit = true
# ///
"""PET env (ROCm) - lab-cosmo's UPET foundation checkpoints on AMD GPUs.

The upstream string encodes model@version; versions are pinned rather than
"latest" so rebuilds serve the same weights. pet-omatpes-l is trained at the
r2SCAN level of theory, so its energies are not comparable to the PBE-level
pet-oam models. The pet-omol models are trained on OMol25 (wB97M-V) for
molecules, metal complexes and electrolytes.

Charge and spin: the pet-omol models condition on the total charge and spin
multiplicity, read from ``atoms.info["charge"]`` and ``atoms.info["spin"]``
(spin = multiplicity 2S+1; ``atoms.info["spin_multiplicity"]`` takes
precedence). When they are missing the model silently assumes a neutral
singlet, which is wrong for ions and radicals: set both on every structure
that is not a neutral singlet.

ROCm: upet and metatomic-ase install pure-Python wheels for two neighbor-list
backends that only have NVIDIA GPU code paths: nvalchemi-toolkit-ops (Warp
CUDA kernels) and vesin's GPU search (kernels compiled at runtime with
NVRTC). ROCm torch reports AMD GPUs as device type "cuda", so both would be
selected and fail on an AMD GPU. setup() disables the nvalchemi path and runs
vesin's search on the CPU, moving each system back to the GPU afterwards. The
model itself, including the forces, runs on the GPU.

Performance on AMD GPUs: every evaluation copies the structure to the CPU for
the neighbor search and copies the neighbor list back. The cost is negligible
for molecules and small cells but grows with the number of atoms, so large
systems (tens of thousands of atoms and up) take longer per step than on an
NVIDIA GPU, where the search stays on the device.
"""

CHECKPOINTS = {
    "pet-oam-xl": "pet-oam-xl@1.0.0",
    "pet-omatpes-l": "pet-omatpes-l@0.1.0",
    "pet-omol-s": "pet-omol-s@1.0.0",
    "pet-omol-m": "pet-omol-m@1.0.0",
    "pet-omol-l": "pet-omol-l@1.0.0",
}


def _cpu_neighbor_lists():
    """Route metatomic-ase's neighbor-list search to the CPU on ROCm."""
    import metatomic_ase._neighbors as _neighbors

    # The nvalchemi path is taken whenever its import succeeds and the systems
    # are on a "cuda" device. On CUDA it also fails for cutoffs above
    # 128**(1/3) = 5.04 A (metatomic-ase computes max_neighbors as a float and
    # passes it to torch.full), so it stays off on every platform. The flag is
    # read at call time, so setting it after import works.
    _neighbors.HAS_NVALCHEMIOPS = False

    import torch

    if torch.version.hip is None:
        return
    original = getattr(_neighbors, "_compute_requested_neighbors_vesin", None)
    if original is None:
        raise RuntimeError(
            "metatomic_ase._neighbors has no _compute_requested_neighbors_vesin; "
            "update the ROCm neighbor-list override in this env file for the "
            "installed metatomic-ase"
        )
    if getattr(original, "_runs_on_cpu", False):
        return

    def on_cpu(systems, calculators):
        devices = [system.device for system in systems]
        systems = original([system.to(device="cpu") for system in systems], calculators)
        return [system.to(device=device) for system, device in zip(systems, devices, strict=True)]

    on_cpu._runs_on_cpu = True
    _neighbors._compute_requested_neighbors_vesin = on_cpu


def setup(checkpoint: str, device: str = "cuda", **kwargs):
    from huggingface_hub import hf_hub_download
    from upet.ase import UPETCalculator

    _cpu_neighbor_lists()

    # Passing model=/version= makes UPETCalculator resolve the name by listing
    # the hub repo, an uncached API call that fails on workers, which run
    # with HF_HUB_OFFLINE=1 (and on any node without internet). Fetch the
    # pinned file ourselves (a cache hit needs no network even offline) and
    # hand it over as checkpoint_path, which skips the resolve entirely.
    model, version = CHECKPOINTS[checkpoint].split("@", 1)
    path = hf_hub_download(
        repo_id="lab-cosmo/upet",
        filename=f"{model}-v{version}.ckpt",
        subfolder="models",
    )
    return UPETCalculator(checkpoint_path=path, device=device, **kwargs)

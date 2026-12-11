# /// script
# requires-python = ">=3.11"
# dependencies = [
#     # 2.22 is the first release with uma-s-1p2p1 in the registry. 2.23 makes
#     # nvalchemi-toolkit-ops (NVIDIA Warp/CUDA kernels) a hard dependency and
#     # 2.24 adds cuda-python and nvidia-cutlass-dsl for its CUDA-only fast
#     # inference path; 2.22 keeps nvalchemiops optional, so nothing CUDA-only
#     # is installed and the pure-torch graph code runs on ROCm.
#     "fairchem-core>=2.22,<2.23",
#     "ase>=3.22",
#     # fairchem-core 2.22 pins torch~=2.13.0, which the ROCm 6.x indexes do
#     # not carry (rocm6.4 stops at torch 2.9.1).
#     "torch~=2.13.0",
#     # torch's ROCm 7 wheels depend on this; it lives only on the ROCm
#     # index, so it must be a direct dep for [tool.uv.sources] to route it.
#     # (The ROCm 6.x wheels named it pytorch-triton-rocm.)
#     "triton-rocm",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-rocm" }
# triton-rocm = { index = "pytorch-rocm" }
#
# [[tool.uv.index]]
# name = "pytorch-rocm"
# url = "https://download.pytorch.org/whl/rocm7.2"
# explicit = true
# ///
"""UMA env (ROCm) - Meta's UMA foundation model via FAIRChem on AMD GPUs.

fairchem-core v2 is a plain PyPI install (no torch-geometric/pyg-find-links),
so the ROCm changes are the torch wheel index and the fairchem-core version
cap above. The torch wheels come from the ROCm 7.2 index, which needs a GPU
driver from the ROCm 7.x series. Requires HF_TOKEN for the gated facebook/UMA
checkpoints.

UMA is multi-task: setup() requires an explicit `task`
(setup_kwargs={"task": ...} / --kwarg task=...) and errors without one.
Verification picks its own head via VERIFY_KWARGS below.
"""

CHECKPOINTS = {
    "uma-s-1p1": "uma-s-1p1",
    # uma-s-1p2 had a known major bug; uma-s-1p2p1 is the fixed,
    # upstream-recommended small model and replaces it here.
    "uma-s-1p2p1": "uma-s-1p2p1",
    "uma-m-1p1": "uma-m-1p1",
    # Your own fine-tuned weights: pair with weights= (loaded via setup_from_path).
    "uma:custom": None,
}

UMA_TASKS = ("omat", "omol", "oc20", "odac", "omc")

# Verification-only head selection: smoke-test and a bare `rootstock add`
# verify with these (setup() itself has no default task).
VERIFY_KWARGS = {
    "uma-s-1p1": {"task": "omat"},
    "uma-s-1p2p1": {"task": "omat"},
    "uma-m-1p1": {"task": "omat"},
    "uma:custom": {"task": "omat"},
}


def _require_task(task, checkpoint):
    if task is None:
        raise ValueError(
            f"{checkpoint} is multi-task and has no default head - select one "
            f'with setup_kwargs={{"task": ...}} (or --kwarg task=...): '
            f"one of {', '.join(UMA_TASKS)}"
        )
    if task not in UMA_TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {', '.join(UMA_TASKS)}")
    return task


def _fairchem_device(device: str) -> str:
    """Translate an indexed device ("cuda:2") into what fairchem v2 accepts.

    MLIPPredictUnit._setup_device asserts `device in ["cpu", "cuda"]` and then
    resolves the real GPU itself via get_device_for_local_rank(), which returns
    f"cuda:{torch.cuda.current_device()}". So an index has to travel through
    torch's current-device state, not the argument. Verifying several
    checkpoints at once on a multi-GPU node hands each worker "cuda:N" — that
    killed all 8 fairchem-v2 checkpoints on the 2026-08-06 Polaris sync
    (4x A100, VERIFY_JOBS=4), while single-GPU Sophia never hit it. ROCm torch
    exposes the same torch.cuda API and "cuda:N" strings, so this applies
    unchanged on AMD.
    """
    if device.startswith("cuda:"):
        import torch

        torch.cuda.set_device(int(device.split(":", 1)[1]))
        return "cuda"
    return device


def setup(checkpoint: str, device: str = "cuda", task: str | None = None, **kwargs):
    task = _require_task(task, checkpoint)
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    predictor = pretrained_mlip.get_predict_unit(
        CHECKPOINTS[checkpoint], device=_fairchem_device(device)
    )
    return FAIRChemCalculator(predictor, task_name=task, **kwargs)


def setup_from_path(path: str, device: str = "cuda", task: str | None = None, **kwargs):
    # Custom checkpoints (`:custom` ids with user weights): a weights *file* loads through
    # load_predict_unit, not the registry-name lookup setup() uses.
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    predictor = load_predict_unit(path, device=_fairchem_device(device))
    return FAIRChemCalculator(predictor, task_name=task, **kwargs)

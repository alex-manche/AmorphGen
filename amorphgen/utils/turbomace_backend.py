"""
amorphgen.utils.turbomace_backend
---------------------------------
TurboMACE (https://github.com/SMTG-Bham/TurboMACE), a standalone C++/CUDA
inference engine for mace-torch models, as an accelerator:

    amorphgen POSCAR --model mace-mpa-0 --accelerator turbomace

:mod:`amorphgen.utils.accelerator` exports the model once to a ``.tmace``
file in the model store and checks it against MACE. This module loads that
file as an ASE calculator (default engine) or as TurboMACE's own torch-sim
model (``--engine torchsim``).

TurboMACE is not on PyPI; install it from GitHub with
``pip install git+https://github.com/SMTG-Bham/TurboMACE.git`` (builds the
C++ engine, with CUDA when ``nvcc`` is found). Exporting a model also needs
mace-torch. Imported only when TurboMACE is requested.
"""

from __future__ import annotations

import os


def engine_device(device: str | None, options: dict) -> str:
    """AmorphGen device -> TurboMACE device (``metal`` with the metal option)."""
    if options.get("metal"):
        return "metal"
    device = str(device or "cpu").split(":")[0]
    return "cpu" if device == "mps" else device


def precision(dtype: str | None) -> str:
    """AmorphGen dtype -> TurboMACE precision."""
    return "fp32" if str(dtype) == "float32" else "fp64"


def load_engine(tmace_path, *, device: str | None, dtype: str | None, options: dict | None = None):
    """The TurboMACE engine for a stored ``.tmace`` file."""
    import turbomace
    options = dict(options or {})
    kwargs = {"device": engine_device(device, options), "precision": precision(dtype),
              "radial": options.get("radial", "spline")}
    if kwargs["device"] == "cpu" and options.get("num_threads"):
        kwargs["num_threads"] = int(options["num_threads"])
    print(f"[TurboMACE] Loading {os.path.basename(str(tmace_path))} on {kwargs['device']} "
          f"({kwargs['precision']}, radial {kwargs['radial']})")
    return turbomace.load(str(tmace_path), **kwargs)


def ase_calculator(tmace_path, *, device: str | None, dtype: str | None,
                   options: dict | None = None):
    """TurboMACE ASE calculator for the default (ASE) engine."""
    options = dict(options or {})
    engine = load_engine(tmace_path, device=device, dtype=dtype, options=options)
    calc = _calculator_class()(engine, skin=options.get("skin", "auto"))
    calc.tmace_file = str(tmace_path)
    return calc


def _calculator_class():
    from turbomace.ase import TurboMACECalculator

    class SharedTurboMACECalculator(TurboMACECalculator):
        """``TurboMACECalculator`` that the pipeline stages can share.

        The stages deep-copy their input Atoms with the attached calculator,
        which would copy the C++ engine; the stages then attach the shared
        calculator anyway.
        """

        def __deepcopy__(self, memo):
            return self

    return SharedTurboMACECalculator


def torchsim_model(calc, device, torch_dtype, *, options: dict | None = None,
                   batch: int, batch_atoms: int | None = None):
    """TurboMACE's torch-sim model on the engine of the ASE calculator *calc*.

    The check against MACE that waits for the first structure
    (``accelerator._validate_on_first_use``) is hooked on ``calc.calculate``,
    which torch-sim never calls, so the first batch triggers it here. The
    model names its batch size, as the Symmetrix-XL one does: TurboMACE's GPU
    memory is its own, so probing PyTorch's says nothing about it.
    """
    import torch_sim as ts
    from turbomace.torchsim import TorchSimModel
    from .torchsim_symmetrix import run_pending_check

    options = dict(options or {})
    model = TorchSimModel(calc.model, device=device, dtype=torch_dtype, compute_forces=True,
                          compute_stress=True, skin=options.get("skin", "auto"))
    evaluate = model.forward

    def forward(state, **kwargs):
        if "calculate" in vars(calc):
            run_pending_check(calc, ts.io.state_to_atoms(state)[0])
        return evaluate(state, **kwargs)

    model.forward = forward
    model.calculator = calc
    model.amorphgen_batch = int(batch)
    model.amorphgen_batch_atoms = batch_atoms
    model.evaluation = "TurboMACE torch-sim model"
    return model

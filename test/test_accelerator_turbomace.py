"""
test/test_accelerator_turbomace.py
----------------------------------
--accelerator turbomace: package selection, options, the store (export
command, file names, the exporter hash), loading, the check against MACE and
the torch-sim model. TurboMACE, mace-torch and torch-sim are stand-ins except
in the tests marked ``mace`` (``--run-mace``), which export MACE-MPA-0 and
check it against mace-torch for real.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import amorphgen.utils.accelerator as acc
import amorphgen.utils.turbomace_backend as tm
from amorphgen.utils.accelerator import (
    AcceleratorError, AcceleratorSettings, check_options, prepare,
    require_accelerator, resolve_flavour, stored_name,
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "store"
    monkeypatch.setenv("AMORPHGEN_MODEL_STORE", str(path))
    return path


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "my_finetuned.model"
    path.write_bytes(b"fake mace weights v1")
    return path


@pytest.fixture
def installed(monkeypatch):
    def set_(**flavours):
        monkeypatch.setattr(acc, "installed_flavours",
                            lambda: {k.replace("_", "-"): v for k, v in flavours.items()})
    return set_


@pytest.fixture
def exporter(monkeypatch):
    """Replace the TurboMACE export subprocess and the exporter hash; record each call."""
    calls = []

    def fake_run(command, capture_output, text):
        calls.append(command)
        source, output, head = command[-3:]
        Path(output).write_text(json.dumps({"exported_from": source, "head": head}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(acc, "turbomace_exporter_digest", lambda: "0123abcd")
    return calls


class TestResolve:

    def test_by_name(self, installed):
        installed(turbomace="0.1.0")
        assert resolve_flavour("turbomace") == ("turbomace", "0.1.0")

    def test_by_name_not_installed(self, installed):
        installed(symmetrix_xl="0.2.0")
        with pytest.raises(AcceleratorError, match="turbomace is not installed") as err:
            resolve_flavour("turbomace")
        assert "github.com/SMTG-Bham/TurboMACE" in str(err.value)

    def test_auto_uses_turbomace_without_symmetrix_xl(self, installed):
        installed(turbomace="0.1.0")
        assert resolve_flavour("auto") == ("turbomace", "0.1.0")

    def test_auto_keeps_symmetrix_xl_first(self, installed):
        installed(symmetrix_xl="0.2.0", turbomace="0.1.0")
        assert resolve_flavour("auto") == ("symmetrix-xl", "0.2.0")

    def test_original_symmetrix_does_not_block_turbomace(self, installed):
        installed(symmetrix="1.0", turbomace="0.1.0")
        assert resolve_flavour("turbomace") == ("turbomace", "0.1.0")
        assert resolve_flavour("auto") == ("turbomace", "0.1.0")

    def test_settings_accept_the_name(self):
        assert AcceleratorSettings.from_config("TurboMACE").engine == "turbomace"


class TestOptions:

    def test_accepted(self):
        check_options("turbomace", {"radial": "exact", "skin": 0.5, "num_threads": 8}, "float64")
        check_options("turbomace", {"skin": "auto"}, "float64")

    @pytest.mark.parametrize("options, match", [
        ({"radial": "cubic"}, "spline or exact"),
        ({"skin": -1}, "length in Angstrom"),
        ({"skin": True}, "length in Angstrom"),
        ({"num_threads": 0}, "whole number"),
        ({"num_threads": 2.5}, "whole number"),
        ({"execution_profile": "speed"}, "Unknown accelerator option"),
        ({"use_kokkos": False}, "Unknown accelerator option"),
    ])
    def test_refused(self, options, match):
        with pytest.raises(AcceleratorError, match=match):
            check_options("turbomace", options, "float64")

    def test_metal_needs_float32(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        with pytest.raises(AcceleratorError, match="float32 only"):
            check_options("turbomace", {"metal": True}, "float64")
        check_options("turbomace", {"metal": True}, "float32")

    def test_cli_gate(self, installed):
        installed(turbomace="0.1.0")
        kwargs = dict(backend="mace", model="mace-mpa-0", model_path=None, default_dtype=None)
        require_accelerator("turbomace", **kwargs)
        with pytest.raises(AcceleratorError, match="spline or exact"):
            require_accelerator({"engine": "turbomace", "options": {"radial": "x"}}, **kwargs)
        with pytest.raises(AcceleratorError, match="accelerates MACE models"):
            require_accelerator("turbomace", backend="chgnet", model="chgnet",
                                model_path=None, default_dtype=None)

    def test_cli_choice(self):
        from amorphgen.cli import _get_parser
        args = _get_parser().parse_args(["POSCAR", "--accelerator", "turbomace",
                                           "--accelerator-option", "radial=exact"])
        assert args.accelerator == "turbomace"


class TestStore:

    def test_stored_name(self):
        assert stored_name("mace-mpa-0", "abcdef0123456789", 1024, None, "turbomace") \
            == "mace-mpa-0__abcdef012345.tmace"
        assert stored_name("m", "abcdef0123456789", 256, "omat_pbe", "turbomace") \
            == "m__abcdef012345__omat_pbe.tmace"
        assert stored_name("m", "abcdef0123456789", 256, None) == "m__abcdef012345__256.json"

    def test_export_then_reuse(self, store, model_file, exporter, capsys):
        path = prepare(model_path=str(model_file), flavour="turbomace", version="0.1.0")
        assert path.parent == store / "turbomace-0.1.0-x0123abcd"
        assert path.name.startswith("my_finetuned__") and path.suffix == ".tmace"
        command = exporter[0]
        assert command[0] == sys.executable and "export_model_file" in command[2]
        assert command[3] == str(model_file.resolve()) and command[-1] == ""
        entry = json.loads((store / "index.json").read_text())[
            f"turbomace-0.1.0-x0123abcd/{path.name}"]
        assert entry["flavour"] == "turbomace" and entry["spline_points"] is None
        assert prepare(model_path=str(model_file), flavour="turbomace", version="0.1.0") == path
        assert len(exporter) == 1 and "Using stored model" in capsys.readouterr().out

    def test_head_goes_to_the_exporter(self, store, model_file, exporter):
        path = prepare("mace-mh-1:omat_pbe", model_path=str(model_file),
                       flavour="turbomace", version="0.1.0")
        assert exporter[0][-1] == "omat_pbe" and path.name.endswith("__omat_pbe.tmace")

    def test_spline_points_do_not_matter(self, store, model_file, exporter):
        first = prepare(model_path=str(model_file), flavour="turbomace", version="0.1.0")
        second = prepare(model_path=str(model_file), flavour="turbomace", version="0.1.0",
                         spline_points=4096)
        assert first == second and len(exporter) == 1

    def test_changed_exporter_exports_again(self, store, model_file, exporter, monkeypatch):
        first = prepare(model_path=str(model_file), flavour="turbomace", version="0.1.0")
        monkeypatch.setattr(acc, "turbomace_exporter_digest", lambda: "ffff0000")
        second = prepare(model_path=str(model_file), flavour="turbomace", version="0.1.0")
        assert first != second and len(exporter) == 2

    def test_exporter_digest_without_importing(self, tmp_path, monkeypatch):
        package = tmp_path / "turbomace"
        (package / "export").mkdir(parents=True)
        (package / "__init__.py").write_text("raise ImportError('libcuda.so.1')\n")
        (package / "export" / "a.py").write_text("x = 1\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "turbomace", raising=False)
        first = acc.turbomace_exporter_digest()
        assert len(first) == 8 and first != "unknown"
        (package / "export" / "a.py").write_text("x = 2\n")
        assert acc.turbomace_exporter_digest() != first


class _FakeCalc:
    """ASE calculator with a fixed potential and a ``model`` attribute, as TurboMACE's."""

    def __new__(cls, offset=0.0):
        from ase.calculators.calculator import Calculator, all_changes

        class Fake(Calculator):
            implemented_properties = ["energy", "forces", "stress"]

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                x = self.atoms.positions
                self.results = {"energy": float((x ** 2).sum()) * 1e-3 + offset,
                                "forces": -2e-3 * x + offset,
                                "stress": np.zeros(6)}
        calc = Fake()
        calc.model = SimpleNamespace(precision="fp64", device="cpu")
        return calc


class TestLoad:

    @pytest.fixture
    def stored(self, store, monkeypatch):
        path = store / "turbomace-0.1.0-x0123abcd" / "m__abc.tmace"
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        monkeypatch.setattr(acc, "prepare", lambda *a, **k: path)
        monkeypatch.setattr(acc, "turbomace_exporter_digest", lambda: "0123abcd")
        import importlib.metadata as metadata
        real = metadata.version
        monkeypatch.setattr(metadata, "version",
                            lambda name: "0.1.0" if name == "turbomace" else real(name))
        return path

    def test_checked_against_mace(self, store, stored, installed, monkeypatch, capsys):
        import amorphgen.utils.calculators as calc_mod
        installed(turbomace="0.1.0")
        seen = {}

        def fake_ase(path, *, device, dtype, options):
            seen.update(path=path, device=device, dtype=dtype, options=options)
            return _FakeCalc()
        monkeypatch.setattr(tm, "ase_calculator", fake_ase)
        monkeypatch.setattr(calc_mod, "_load_mace", lambda *a, **k: _FakeCalc())
        settings = AcceleratorSettings.from_config(
            {"engine": "turbomace", "elements": ["Na", "Cl"], "options": {"radial": "exact"}})
        calc = acc.load_accelerated(settings, model="mace-mpa-0", model_path=None,
                                    dtype="float32", device="cuda")
        assert seen == {"path": stored, "device": "cuda", "dtype": "float32",
                        "options": {"radial": "exact"}}
        info = calc.amorphgen_accelerator
        assert (info["flavour"], info["version"], info["spline_points"]) == ("turbomace", "0.1.0", None)
        entry = json.loads((store / "index.json").read_text())[f"{stored.parent.name}/{stored.name}"]
        check = [v for k, v in entry.items() if k.startswith("check_float32_Na-Cl")]
        assert len(check) == 1 and check[0]["passed"]
        assert check[0]["runtime"] == {"device": "cuda", "packages": {"turbomace": "0.1.0"}}
        assert "Check vs MACE" in capsys.readouterr().out

    def test_a_failed_check_refuses(self, store, stored, installed, monkeypatch):
        import amorphgen.utils.calculators as calc_mod
        installed(turbomace="0.1.0")
        monkeypatch.setattr(tm, "ase_calculator", lambda *a, **k: _FakeCalc(offset=0.01))
        monkeypatch.setattr(calc_mod, "_load_mace", lambda *a, **k: _FakeCalc())
        settings = AcceleratorSettings.from_config({"engine": "turbomace", "elements": ["Si"]})
        with pytest.raises(AcceleratorError, match="differs from MACE"):
            acc.load_accelerated(settings, model="mace-mpa-0", model_path=None,
                                 dtype="float64", device="cpu")

    def test_get_calculator_routes_turbomace(self, store, stored, installed, monkeypatch):
        import amorphgen.utils.calculators as calc_mod
        installed(turbomace="0.1.0")
        fake = _FakeCalc()
        monkeypatch.setattr(tm, "ase_calculator", lambda *a, **k: fake)
        monkeypatch.setattr(calc_mod, "_load_mace", lambda *a, **k: _FakeCalc())
        calc = calc_mod.get_calculator(
            "mace-mpa-0", device="cpu",
            accelerator={"engine": "turbomace", "elements": ["Si"]})
        assert calc is fake and calc.amorphgen_accelerator["flavour"] == "turbomace"


class TestTorchSim:

    @pytest.fixture
    def fake_modules(self, monkeypatch):
        """torch_sim and turbomace.torchsim stand-ins."""
        from ase.build import bulk
        torch_sim = ModuleType("torch_sim")
        torch_sim.io = SimpleNamespace(state_to_atoms=lambda state: [bulk("Si")])
        monkeypatch.setitem(sys.modules, "torch_sim", torch_sim)

        class TorchSimModel:
            def __init__(self, model, **kwargs):
                self.model, self.kwargs, self.calls = model, kwargs, 0

            def forward(self, state, **kwargs):
                self.calls += 1
                return {"energy": 0.0}
        module = ModuleType("turbomace.torchsim")
        module.TorchSimModel = TorchSimModel
        monkeypatch.setitem(sys.modules, "turbomace.torchsim", module)

    def test_model_on_the_calculators_engine(self, fake_modules):
        calc = _FakeCalc()
        model = tm.torchsim_model(calc, "cuda", "float64", options={"skin": 0.3},
                                  batch=32, batch_atoms=5000)
        assert model.model is calc.model and model.kwargs["skin"] == 0.3
        assert model.kwargs["compute_stress"] is True
        assert (model.amorphgen_batch, model.amorphgen_batch_atoms) == (32, 5000)
        assert model.forward(object()) == {"energy": 0.0}

    def test_pending_check_runs_on_the_first_batch(self, fake_modules):
        calc = _FakeCalc()
        checked = []
        original = calc.calculate

        def hooked(atoms=None, *args, **kwargs):     # as accelerator._validate_on_first_use
            checked.append(len(atoms))
            del calc.calculate
            return original(atoms, *args, **kwargs)
        calc.calculate = hooked
        model = tm.torchsim_model(calc, "cpu", "float64", batch=8)
        model.forward(object())
        model.forward(object())
        assert checked == [2] and "calculate" not in vars(calc)

    def test_accelerator_routes_to_turbomace(self, store, installed, monkeypatch, fake_modules):
        installed(turbomace="0.1.0")
        calc = _FakeCalc()
        calc.amorphgen_accelerator = {"flavour": "turbomace"}
        monkeypatch.setattr(acc, "load_accelerated", lambda settings, **kw: calc)
        model = acc.torchsim_model({"engine": "turbomace", "batch_max_atoms": 4000},
                                   model="mace-mpa-0", model_path=None, dtype="float64",
                                   device="cpu", torch_dtype="float64")
        assert model.model is calc.model and model.amorphgen_batch_atoms == 4000
        assert model.amorphgen_accelerator == {"flavour": "turbomace"}


class TestDevice:

    @pytest.mark.parametrize("device, options, expected", [
        ("cuda", {}, "cuda"), ("cuda:1", {}, "cuda"), ("mps", {}, "cpu"), (None, {}, "cpu"),
        ("cpu", {"metal": True}, "metal"),
    ])
    def test_engine_device(self, device, options, expected):
        assert tm.engine_device(device, options) == expected

    def test_precision(self):
        assert (tm.precision("float32"), tm.precision("float64"), tm.precision(None)) \
            == ("fp32", "fp64", "fp64")

    def test_provenance_reads_precision(self):
        from amorphgen.utils.run_provenance import _settings
        engine = SimpleNamespace(precision="fp32", device="cuda")
        assert _settings(SimpleNamespace(), [engine]) == ("float32", "cuda")


def _mpa0():
    path = Path(os.path.expanduser("~/.cache/mace/macempa0mediummodel"))
    if not path.is_file():
        pytest.skip("MACE-MPA-0 medium is not in mace-torch's cache (no download in the suite)")
    return path


@pytest.fixture(scope="module")
def shared_store(tmp_path_factory):
    """One store for the real tests: exporting MACE-MPA-0 takes minutes on a CPU."""
    return tmp_path_factory.mktemp("turbomace_store")


@pytest.mark.mace
class TestReal:

    @pytest.mark.parametrize("dtype, max_df", [("float64", 1e-3), ("float32", 0.5)])
    def test_export_load_and_check(self, shared_store, dtype, max_df, capsys):
        pytest.importorskip("turbomace")
        pytest.importorskip("mace")
        model = _mpa0()
        settings = AcceleratorSettings.from_config(
            {"engine": "turbomace", "elements": ["Na", "Cl"], "store": str(shared_store)})
        calc = acc.load_accelerated(settings, model=None, model_path=str(model),
                                    dtype=dtype, device="cpu")
        out = capsys.readouterr().out
        assert "[OK]" in out
        index = json.loads((shared_store / "index.json").read_text())
        (entry,) = index.values()
        (check,) = [v for k, v in entry.items() if k.startswith(f"check_{dtype}")]
        assert check["max_dF_meV_per_A"] < max_df
        from ase.build import bulk
        atoms = bulk("NaCl", "rocksalt", a=5.64).repeat(2)
        atoms.rattle(0.02, seed=1)
        atoms.calc = calc
        assert np.isfinite(atoms.get_potential_energy())
        again = acc.load_accelerated(settings, model=None, model_path=str(model),
                                     dtype=dtype, device="cpu")
        assert again.amorphgen_accelerator["model_file"] == calc.amorphgen_accelerator["model_file"]
        assert "Converting" not in capsys.readouterr().out

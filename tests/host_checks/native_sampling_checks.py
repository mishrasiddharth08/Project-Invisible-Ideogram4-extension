import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

EXT = Path(os.environ['PI_IDEOGRAM_TEST_EXTENSION'])
FORGE = Path(os.environ['PI_IDEOGRAM_TEST_FORGE'])
sys.argv[:] = [sys.argv[0]]
sys.path[:0] = [str(EXT), str(FORGE), str(FORGE / "modules_forge/packages")]

from modules_forge import shared as forge_shared  # register Forge's preset CLI options first
from modules import shared, options, shared_options
shared.options_templates = shared_options.options_templates
shared.opts = options.Options(shared_options.options_templates, shared_options.restricted_opts)
from modules import processing, sd_samplers, sd_schedulers  # noqa: F401,E402

from pi_ideogram_lib.native_sampling import build_sigmas, resolve_request, run_sampler
from test_native_spectrum_pipeline import sample, tiny_pipeline


@pytest.fixture(scope="module", autouse=True)
def installed_extension_registry():
    root = FORGE / "extensions/project-invisible-samplerscheduler/lib"
    register = None
    if root.exists():
        spec = importlib.util.spec_from_file_location("pi_samplerscheduler_lib", root / "__init__.py",
                                                      submodule_search_locations=[str(root)])
        lib = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = lib
        spec.loader.exec_module(lib)
        from pi_samplerscheduler_lib import register
        register.register_samplers()
        register.register_schedulers()
    yield
    if register:
        register.unregister_all()


def p(sampler, scheduler="Automatic", **kw):
    return SimpleNamespace(sampler_name=sampler, scheduler=scheduler, eta=None, **kw)


OFFICIAL = torch.tensor([8103.0, 300.0, 30.0, 3.0, 0.3, 0.03, 0.00055, 0.0])
RUN_SIGMAS = torch.tensor([8.0, 2.0, 0.5, 0.1, 0.0])


@pytest.mark.parametrize("name,function", [("Euler", "sample_euler"), ("Heun", "sample_heun"),
                                             ("DPM++ 2M", "sample_dpmpp_2m")])
def test_actual_registry_resolves_native_callable(name, function):
    request = resolve_request(p(name))
    assert request["sampler_name"] == name
    assert request["function_name"] == function
    assert callable(request["function"])


def test_special_timestep_samplers_are_honestly_rejected():
    for name in ("DDIM", "PLMS"):
        with pytest.raises(ValueError, match="special timestep"):
            resolve_request(p(name))


def test_automatic_preserves_official_schedule_exactly():
    request = resolve_request(p("Euler"))
    assert torch.equal(build_sigmas(request, OFFICIAL, 1024, 1024, "cpu"), OFFICIAL)


def test_real_image_failed_pair_refuses_before_loading_weights():
    if not any(s.name == 'DPM++ 2M SDE Heun' for s in sd_samplers.all_samplers):
        pytest.skip('SDE Heun is not installed')
    with pytest.raises(ValueError, match='failed real Ideogram image validation'):
        resolve_request(p('DPM++ 2M SDE Heun', 'Exponential'))


def test_schedule_validation_rejects_multidimensional_input_before_flattening():
    request = resolve_request(p("Euler"))
    with pytest.raises(ValueError, match="one-dimensional"):
        build_sigmas(request, torch.tensor([[8.0, 1.0, 0.0]]), 512, 512, "cpu")


@pytest.mark.parametrize("scheduler", ["Karras", "Exponential", "Normal", "Flux2"])
def test_native_schedules_are_strict_bounded_ve(scheduler):
    request = resolve_request(p("Euler", scheduler))
    sigmas = build_sigmas(request, OFFICIAL, 1024, 768, "cpu")
    assert len(sigmas) == len(OFFICIAL) and sigmas[-1] == 0
    assert torch.isfinite(sigmas).all() and (sigmas[:-1] > sigmas[1:]).all()
    assert sigmas[0] <= OFFICIAL[0] * 1.00001 and sigmas[-2] >= OFFICIAL[-2] * 0.99999


def test_kl_optimal_positive_endpoint_gets_explicit_terminal_step():
    request = resolve_request(p("Euler", "KL Optimal"))
    sigmas = build_sigmas(request, OFFICIAL, 512, 512, "cpu")
    assert len(sigmas) == len(OFFICIAL) + 1 and sigmas[-1] == 0
    assert "appended terminal zero" in request["options"]["schedule_adjustment"]


def test_single_step_proxy_is_safe():
    request = resolve_request(p("Euler", "Normal"))
    sigmas = build_sigmas(request, torch.tensor([8.0, 0.0]), 512, 512, "cpu")
    assert torch.equal(sigmas, torch.tensor([8.0, 0.0]))


@pytest.mark.parametrize("name", ["UniPC", "Euler CFG++"])
def test_special_model_contracts_reject_preweights_when_installed(name):
    if not any(s.name == name for s in sd_samplers.all_samplers):
        pytest.skip(f"{name} not installed")
    with pytest.raises(ValueError, match="unsupported Forge model/CFG contract"):
        resolve_request(p(name))


@pytest.mark.parametrize("name", [
    "Euler a", "DPM++ SDE", "DPM++ 2M SDE", "DPM++ 3M SDE", "LCM", "ER SDE"])
def test_standard_predictor_dependent_ve_samplers_run(name):
    request = resolve_request(p(name))
    x = torch.ones(1, 4, 2, 2)
    result = run_sampler(request, lambda value, sigma, **kw: torch.zeros_like(value),
                         x, RUN_SIGMAS, callback=None, seed=9)
    assert torch.isfinite(result).all()


def test_registry_solver_type_option_is_preserved_and_forwarded():
    entry = next((s for s in sd_samplers.all_samplers
                  if "solver_type" in dict(s.options)), None)
    if entry is None:
        pytest.skip("No installed sampler registers solver_type")
    expected = dict(entry.options)["solver_type"]
    request = resolve_request(p(entry.name))
    assert request["options"]["sampler_kwargs"]["solver_type"] == expected

    captured = {}

    def recorder(model, x, sigmas, solver_type=None, **kwargs):
        captured["solver_type"] = solver_type
        return x

    request["function"] = recorder
    result = run_sampler(request, lambda value, sigma, **kw: torch.zeros_like(value),
                         torch.ones(1, 1, 2, 2), RUN_SIGMAS, callback=None, seed=9)
    assert captured["solver_type"] == expected
    assert torch.isfinite(result).all()


def test_bounded_rf_sampler_is_not_allowed_on_ve_sigmas():
    with pytest.raises(ValueError, match="not verified"):
        resolve_request(p("DPM++ 2s a RF"))


def test_endpoint_only_solver_refuses_ignored_scheduler():
    automatic = resolve_request(p("DPM fast", "Automatic"))
    assert automatic["options"]["schedule_contract"] == "solver_owned_endpoints"
    with pytest.raises(ValueError, match="cannot honor"):
        resolve_request(p("DPM fast", "Karras"))


@pytest.mark.parametrize("name", ["Euler", "Heun", "DPM++ 2M"])
def test_actual_native_sampler_runs_and_preserves_rng(name):
    request = resolve_request(p(name))
    before = torch.random.get_rng_state().clone()
    x = torch.randn(1, 2, 3, 3)
    state_after_x = torch.random.get_rng_state().clone()
    denoiser = lambda value, sigma, **kw: torch.zeros_like(value)
    result = run_sampler(request, denoiser, x, RUN_SIGMAS, callback=None, seed=123)
    assert result.shape == x.shape and torch.isfinite(result).all()
    assert torch.equal(torch.random.get_rng_state(), state_after_x)
    assert not torch.equal(before, state_after_x)


def test_ipndm_callable_closure_runs_when_extension_is_installed():
    if not any(s.name == "iPNDM" for s in sd_samplers.all_samplers):
        pytest.skip("iPNDM extension is not installed/loaded")
    request = resolve_request(p("iPNDM"))
    assert request["function_name"] == "sample_ipndm"
    x = torch.ones(1, 1, 2, 2)
    result = run_sampler(request, lambda value, sigma, **kw: torch.zeros_like(value),
                         x, RUN_SIGMAS, callback=None, seed=None)
    assert torch.isfinite(result).all()


def test_live_target_ipndm_sgm_uniform_combo():
    if not any(s.name == "iPNDM" for s in sd_samplers.all_samplers):
        pytest.skip("iPNDM extension is not installed/loaded")
    request = resolve_request(p("iPNDM", "SGM Uniform"))
    sigmas = build_sigmas(request, OFFICIAL, 1024, 1024, "cpu")
    x = torch.ones(1, 4, 2, 2)
    result = run_sampler(request, lambda value, sigma, **kw: torch.zeros_like(value),
                         x, sigmas, callback=None, seed=7)
    assert request["sampler_name"] == "iPNDM"
    assert request["scheduler_name"] == "SGM Uniform"
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("sampler,scheduler", [
    ("iPNDM", "SGM Uniform"), ("Heun", "Karras"), ("Euler", "Simple")])
def test_real_tiny_ideogram_pipeline_native_combinations(sampler, scheduler):
    if not any(s.name == sampler for s in sd_samplers.all_samplers):
        pytest.skip(f"{sampler} not installed")
    pipe = tiny_pipeline()
    try:
        request = resolve_request(p(sampler, scheduler))
        result = sample(pipe, sampler_request=request)
        assert torch.isfinite(result).all()
        assert request["sampler_name"] == sampler and request["scheduler_name"] == scheduler
        accelerated = sample(pipe, options={}, sampler_request=request)
        assert torch.isfinite(accelerated).all()
        stats = pipe._native_spectrum_stats
        if sampler == "Heun":
            assert stats["forecast_calls"] == 0
            assert "exact evaluations" in stats["notice"]
            torch.testing.assert_close(accelerated, result, rtol=0, atol=0)
        elif sampler == "iPNDM":
            assert stats["forecast_calls"] > 0
    finally:
        pipe.uncond_adapter.remove()


def test_actual_registry_pair_audit_reports_without_substitution():
    def nonlinear(value, sigma, **kw):
        sigma = sigma.reshape(sigma.shape + (1,) * (value.ndim - sigma.ndim))
        return value / (1 + sigma.square())

    sampler_results = {}
    for entry in sd_samplers.all_samplers:
        try:
            request = resolve_request(p(entry.name))
            x = torch.ones(1, 4, 2, 2)
            result = run_sampler(request, nonlinear,
                                 x, RUN_SIGMAS, callback=None, seed=3)
            sampler_results[entry.name] = {"function": request["function_name"],
                                           "run": "PASS", "finite": bool(torch.isfinite(result).all())}
            assert request["sampler_name"] == entry.name
        except Exception as exc:
            sampler_results[entry.name] = {"run": "REFUSED" if isinstance(exc, ValueError) else "FAIL",
                                           "error": f"{type(exc).__name__}: {exc}"}
    scheduler_results = {}
    for scheduler in sd_schedulers.schedulers:
        try:
            request = resolve_request(p("Euler", scheduler.label))
            built = build_sigmas(request, OFFICIAL, 1024, 1024, "cpu")
            scheduler_results[scheduler.label] = {"build": "PASS", "steps": len(built) - 1,
                                                  "sigma_max": float(built[0]),
                                                  "sigma_min": float(built[-2])}
        except Exception as exc:
            scheduler_results[scheduler.label] = {"build": "REFUSED", "error": f"{type(exc).__name__}: {exc}"}
    supported_samplers = sum(x["run"] == "PASS" for x in sampler_results.values())
    supported_schedulers = sum(x["build"] == "PASS" for x in scheduler_results.values())
    pair_results = []
    for sampler_name, sampler_status in sampler_results.items():
        if sampler_status["run"] != "PASS":
            continue
        for scheduler_name, scheduler_status in scheduler_results.items():
            if scheduler_status["build"] != "PASS":
                continue
            try:
                request = resolve_request(p(sampler_name, scheduler_name))
                built = build_sigmas(request, OFFICIAL, 1024, 1024, "cpu")
                x = torch.ones(1, 4, 2, 2)
                result = run_sampler(request, nonlinear, x, built, callback=None, seed=5)
                if not torch.isfinite(result).all():
                    raise ValueError("non-finite result")
                pair_results.append({"sampler": sampler_name, "scheduler": scheduler_name,
                                     "smoke": "PASS", "steps": len(built) - 1})
            except Exception as exc:
                status = "REFUSED" if isinstance(exc, ValueError) else "FAIL"
                pair_results.append({"sampler": sampler_name, "scheduler": scheduler_name,
                                     "smoke": status, "error": f"{type(exc).__name__}: {exc}"})
    pair_passes = sum(x["smoke"] == "PASS" for x in pair_results)
    pair_refusals = sum(x["smoke"] == "REFUSED" for x in pair_results)
    pair_failures = sum(x["smoke"] == "FAIL" for x in pair_results)
    report = {"samplers": sampler_results, "schedulers": scheduler_results,
              "tested_pair_count": len(pair_results), "smoke_pass_pair_count": pair_passes,
              "preflight_refused_pair_count": pair_refusals, "smoke_fail_pair_count": pair_failures,
              "pair_smoke": pair_results,
              "scope": "Tiny CPU BCHW nonlinear-denoiser smoke; not full-weight image-quality validation."}
    report_path = os.environ.get("PI_NATIVE_SAMPLING_REPORT")
    if report_path:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"native pair audit: {supported_samplers}/{len(sampler_results)} samplers, "
          f"{supported_schedulers}/{len(scheduler_results)} schedulers; "
          f"honest refusals={len(sampler_results)-supported_samplers + len(scheduler_results)-supported_schedulers}")
    assert sampler_results["Euler"]["run"] == "PASS"
    assert scheduler_results["Automatic"]["steps"] == len(OFFICIAL) - 1
    assert not any(x["run"] == "FAIL" for x in sampler_results.values())
    assert pair_failures == 0, [x for x in pair_results if x["smoke"] == "FAIL"]

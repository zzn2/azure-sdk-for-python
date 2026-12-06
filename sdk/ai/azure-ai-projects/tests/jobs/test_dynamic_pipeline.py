# pylint: disable=protected-access
# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------
"""Offline tests for @dynamic authoring and its runtime subgraph executor."""

import base64
import importlib
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest

from azure.ai.projects import _dynamic_executor
from azure.ai.projects.dsl import Output, dynamic, pipeline

_COMPUTE = "/subscriptions/test/resourceGroups/test/providers/Microsoft.MachineLearningServices/virtualClusters/vc"
_IDENTITY = "/subscriptions/test/identities/dynamic"
_IMAGE = "example.azurecr.io/dynamic:latest"
_SETTINGS = {"compute_id": _COMPUTE, "identity": _IDENTITY, "image": _IMAGE, "instance_type": "Singularity.D4_v3"}

_FLOW = f"""
from azure.ai.projects.dsl import component, dynamic, pipeline


@component(code=".")
def train(shard: int) -> None:
    print(shard)


@dynamic
def fan_out(shards: int) -> None:
    for shard in range(shards.result()):
        train(shard=shard)


@dynamic
def forward(shards: int) -> None:
    train(shard=shards)


@dynamic
def returns_value(shards: int):
    train(shard=shards)
    return {{"shards": shards}}


@dynamic
def creates_nothing(shards: int) -> None:
    pass


@pipeline(
    compute_id={_COMPUTE!r},
    environment_image_reference={_IMAGE!r},
    user_assigned_identity_id={_IDENTITY!r},
    instance_type="Singularity.D4_v3",
)
def workflow(shards: int):
    fan_out(shards=shards)
"""


@pytest.fixture
def flow(tmp_path: Path) -> Iterator[types.ModuleType]:
    (tmp_path / "dynamic_flow.py").write_text(_FLOW, encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    sys.modules.pop("dynamic_flow", None)
    try:
        yield importlib.import_module("dynamic_flow")
    finally:
        sys.modules.pop("dynamic_flow", None)
        sys.path.remove(str(tmp_path))


def _compile(flow: types.ModuleType, name: str, value: str) -> Dict[str, Any]:
    function = getattr(flow, name).__wrapped__
    ports, _ = _dynamic_executor._component_ports(function)
    spec, context = _dynamic_executor._compile(function, ports, [value], _SETTINGS)
    for directory in context.code_dirs:
        directory.cleanup()
    return spec


def test_dynamic_node_runs_executor_with_inherited_settings_and_marker(flow: types.ModuleType) -> None:
    job = flow.workflow(shards=3)
    try:
        node = job.jobs["fan_out"]
        assert node["component"]["properties"] == {"azureml.pipelines.dynamic": "true"}
        assert node["inputs"] == {"shards": {"job_input_type": "literal", "value": "${{parent.inputs.shards}}"}}
        assert node["component"]["inputs"] == {"shards": {"type": "integer"}}
        assert node["component"]["outputs"] == {}
        prefix, settings, module, function, argument = node["component"]["command"].rsplit(" ", 4)
        assert prefix == "python -m azure.ai.projects._dynamic_executor"
        assert (module, function, argument) == ("dynamic_flow", "fan_out", '"${{inputs.shards}}"')
        assert _dynamic_executor._decode_settings(settings) == _SETTINGS
        assert (Path(node["component"]["code"]) / "dynamic_flow.py").is_file()
    finally:
        for directory in job._component_code_dirs:
            directory.cleanup()


def test_dynamic_rejects_outputs_and_calls_outside_pipeline(flow: types.ModuleType) -> None:
    with pytest.raises(TypeError, match="cannot declare outputs"):

        @dynamic
        def with_output(result: Output(type="uri_file")) -> None:
            pass

    with pytest.raises(RuntimeError, match="inside a @pipeline"):
        flow.fan_out(shards=2)


def test_executor_fans_out_from_resolved_input(flow: types.ModuleType) -> None:
    spec = _compile(flow, "fan_out", "3")
    assert spec["type"] == "pipeline"
    assert spec["inputs"] == {"shards": {"type": "integer"}}
    assert sorted(spec["jobs"]) == ["train", "train_2", "train_3"]
    for shard, name in enumerate(["train", "train_2", "train_3"]):
        leaf = spec["jobs"][name]
        assert leaf["inputs"]["shard"]["value"] == str(shard)
        assert leaf["component"]["environment"] == {"image": _IMAGE}
        assert leaf["identity"] == {"type": "managed", "msi_resource_id": _IDENTITY}
        assert "properties" not in leaf["component"]


def test_executor_restages_staged_snapshot_containing_runner(flow: types.ModuleType, tmp_path: Path) -> None:
    runner = Path(_dynamic_executor.__file__).with_name("_component_runner.py")
    (tmp_path / "__foundry_component_runner__.py").write_bytes(runner.read_bytes())
    assert sorted(_compile(flow, "fan_out", "1")["jobs"]) == ["train"]

    (tmp_path / "__foundry_component_runner__.py").write_text("print('user file')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reserved runner name"):
        _compile(flow, "fan_out", "1")


def test_executor_binds_dynamic_inputs_to_generated_pipeline_inputs(flow: types.ModuleType) -> None:
    spec = _compile(flow, "forward", "7")
    assert spec["jobs"]["train"]["inputs"]["shard"]["value"] == "${{parent.inputs.shards}}"


@pytest.mark.parametrize(
    ("name", "error", "message"),
    [("returns_value", TypeError, "cannot return outputs"), ("creates_nothing", ValueError, "did not create")],
)
def test_executor_rejects_unsupported_results(flow: types.ModuleType, name: str, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        _compile(flow, name, "1")


def test_executor_offline_prints_spec_without_aml_sdk(
    flow: types.ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AZUREML_RUN_ID", raising=False)
    settings = base64.urlsafe_b64encode(json.dumps(_SETTINGS).encode("utf-8")).decode("ascii")
    _dynamic_executor.main([settings, "dynamic_flow", "fan_out", "2"])
    assert sorted(json.loads(capsys.readouterr().out)["jobs"]) == ["train", "train_2"]
    assert "mldesigner" not in sys.modules
    assert "azure.ai.ml" not in sys.modules


def test_project_endpoint_from_foundry_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZUREML_ARM_WORKSPACE_NAME", "my-account@my project@AML")
    assert _dynamic_executor._project_endpoint() == "https://my-account.services.ai.azure.com/api/projects/my%20project"
    monkeypatch.setenv("AZUREML_ARM_WORKSPACE_NAME", "classic-workspace")
    with pytest.raises(RuntimeError, match="Foundry project job"):
        _dynamic_executor._project_endpoint()


class _Registration:
    def __init__(self, component_id: str = "") -> None:
        self.component_id = component_id
        self.calls: List[Dict[str, Any]] = []

    def _register_command_component(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        return {"id": self.component_id or f"/x/components/{kwargs['name']}/versions/1"}


def test_register_uses_service_name_and_preview_header() -> None:
    spec = {"type": "pipeline", "inputs": {}, "jobs": {"a": {"type": "command"}}}
    operations = types.SimpleNamespace(_component_registration=_Registration())
    component_id = _dynamic_executor._register(operations, spec, "Dynamic-Compiler-42")
    call = operations._component_registration.calls[0]
    assert component_id == "/x/components/Dynamic-Compiler-42/versions/1"
    assert call["name"] == "Dynamic-Compiler-42"
    assert call["version"] == "1"
    assert call["headers"] == {"Foundry-Features": "Jobs=V1Preview"}
    assert call["component"] == {
        "properties": {"componentSpec": {**spec, "name": "Dynamic-Compiler-42", "version": "1"}}
    }


def test_register_rejects_unexpected_component_id() -> None:
    operations = types.SimpleNamespace(_component_registration=_Registration("/x/components/other/versions/1"))
    with pytest.raises(RuntimeError, match="invalid component ID"):
        _dynamic_executor._register(operations, {"type": "pipeline", "jobs": {}}, "dynamic-compiler")


def test_executor_registers_without_run_history_environment(
    flow: types.ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AZUREML_RUN_ID", "run-1")
    monkeypatch.setenv("AZUREML_DYNAMIC_SUBPIPELINE_COMPONENT_NAME", "dynamic-compiler")
    for name in (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_TOKEN",
        "MLFLOW_EXPERIMENT_ID",
        "MLFLOW_RUN_ID",
        "AZUREML_RUN_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)

    registrations = _Registration()
    uploads: List[str] = []

    def resolve_code(name: str, jobs: Dict[str, Any], directories: List[Any]) -> None:
        uploads.append(name)
        for node in jobs.values():
            node["component"]["code"] = "azureml://datastores/test/paths/uploaded/"
        for directory in directories:
            directory.cleanup()
        directories.clear()

    jobs = types.SimpleNamespace(_component_registration=registrations, _resolve_graph_code=resolve_code)
    client = types.SimpleNamespace(beta=types.SimpleNamespace(jobs=jobs))
    monkeypatch.setattr(_dynamic_executor, "_create_client", lambda: nullcontext(client))
    settings = base64.urlsafe_b64encode(json.dumps(_SETTINGS).encode("utf-8")).decode("ascii")
    _dynamic_executor.main([settings, "dynamic_flow", "fan_out", "2"])

    assert uploads == ["fan_out-dynamic"]
    [registration] = registrations.calls
    spec = registration["component"]["properties"]["componentSpec"]
    assert (registration["name"], registration["version"]) == ("dynamic-compiler", "1")
    assert sorted(spec["jobs"]) == ["train", "train_2"]
    for node in spec["jobs"].values():
        assert node["component"]["code"] == "azureml://datastores/test/paths/uploaded/"
        assert node["component"]["version"] == "1"
    assert "Registered dynamic subgraph component: /x/components/dynamic-compiler/versions/1" in capsys.readouterr().out


@pytest.mark.parametrize("component_name", [None, ""])
def test_executor_requires_service_component_name(
    flow: types.ModuleType, monkeypatch: pytest.MonkeyPatch, component_name: Optional[str]
) -> None:
    monkeypatch.setenv("AZUREML_RUN_ID", "run-1")
    if component_name is None:
        monkeypatch.delenv("AZUREML_DYNAMIC_SUBPIPELINE_COMPONENT_NAME", raising=False)
    else:
        monkeypatch.setenv("AZUREML_DYNAMIC_SUBPIPELINE_COMPONENT_NAME", component_name)
    settings = base64.urlsafe_b64encode(json.dumps(_SETTINGS).encode("utf-8")).decode("ascii")
    with pytest.raises(RuntimeError, match="AZUREML_DYNAMIC_SUBPIPELINE_COMPONENT_NAME"):
        _dynamic_executor.main([settings, "dynamic_flow", "fan_out", "2"])

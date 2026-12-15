# pylint: disable=protected-access
# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------

import pytest

from azure.ai.projects.dsl import Output, component, condition, pipeline

_RUNTIME = {
    "default_compute": "/subscriptions/test/resourceGroups/test/providers/Microsoft.MachineLearningServices/virtualClusters/vc",
    "user_assigned_identity_id": "/subscriptions/test/identities/condition",
}


@component
def check(value: str) -> Output(type="boolean", is_control=True):
    return bool(value)


@component
def plain_check(value: str) -> Output(type="boolean"):
    return bool(value)


@component
def select(value: str) -> Output(type="string"):
    return value


def test_condition_serializes_control_output_and_branch_bindings():
    @pipeline(**_RUNTIME)
    def flow():
        predicate = check(value="run")
        true_step = select(value="yes")
        false_step = select(value="no")
        condition(predicate.outputs.output, true_step, false_step)

    jobs = flow().as_dict()["jobs"]
    assert jobs["if_else"] == {
        "type": "if_else",
        "condition": "${{parent.jobs.check.outputs.output}}",
        "true_block": "${{parent.jobs.select}}",
        "false_block": "${{parent.jobs.select_2}}",
    }


def test_condition_serializes_pipeline_input_and_static_boolean_exactly():
    @pipeline(**_RUNTIME)
    def flow(enabled: bool):
        condition(enabled, select(value="input-true"), select(value="input-false"))
        condition(False, select(value="static-true"), select(value="static-false"))

    jobs = flow(enabled=True).jobs
    assert jobs["if_else"] == {
        "type": "if_else",
        "condition": "${{parent.inputs.enabled}}",
        "true_block": "${{parent.jobs.select}}",
        "false_block": "${{parent.jobs.select_2}}",
    }
    assert jobs["if_else_2"] == {
        "type": "if_else",
        "condition": False,
        "true_block": "${{parent.jobs.select_3}}",
        "false_block": "${{parent.jobs.select_4}}",
    }


@pytest.mark.parametrize("invalid", ["static", "pipeline_input", "non_control_output"])
def test_condition_rejects_invalid_conditions(invalid):
    @pipeline(**_RUNTIME)
    def flow(count: int):
        true_step = select(value="yes")
        false_step = select(value="no")
        if invalid == "static":
            predicate = "true"
        elif invalid == "pipeline_input":
            predicate = count
        else:
            predicate = plain_check(value="run").outputs.output
        condition(predicate, true_step, false_step)

    with pytest.raises(ValueError, match="static bool.*boolean pipeline input.*boolean control output"):
        flow(count=1)


def test_condition_rejects_blocks_outside_the_current_pipeline():
    captured = []

    @pipeline(**_RUNTIME)
    def other():
        captured.append(select(value="other"))

    other()

    @pipeline(**_RUNTIME)
    def flow():
        local = select(value="local")
        condition(True, captured[0], local)

    with pytest.raises(ValueError, match="true_block.*current pipeline"):
        flow()


def test_condition_rejects_calls_outside_pipeline():
    with pytest.raises(RuntimeError, match="inside a @pipeline"):
        condition(True, object(), object())

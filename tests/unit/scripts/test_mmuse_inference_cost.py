"""The meta cost trace follows the same selector and anchor paths as inference."""

import pytest

from scripts.debug.mmuse_inference_cost import assumed_config, trace_reference


@pytest.mark.parametrize("feedback", [True, False])
@pytest.mark.parametrize("mode", ["static", "corrected"])
def test_cost_trace_reserved_anchor_selector_and_feedback(mode, feedback):
    config = assumed_config()
    config.sample_from_anchor = False
    config.selector_correction_feedback = mode
    config.correction_logit_feedback = feedback
    trace = trace_reference(
        config, context_length=8, new_context_tokens=2, batch_size=2
    )
    selector_ops = trace["groups"]["selector"]["aten_operations"]
    expected_topk = 1 if mode == "static" else config.block_size - 1
    assert selector_ops["aten.topk.default"] == expected_topk
    assert ("feedback" in trace["groups"]) == feedback


def test_cost_trace_global_selector_records_lattice_and_membership_check():
    config = assumed_config()
    config.selector_correction_feedback = "static"
    config.dflash2_selector_search_mode = "global"
    trace = trace_reference(
        config, context_length=8, new_context_tokens=2, batch_size=1
    )
    operations = trace["groups"]["selector"]["aten_operations"]
    assert operations["aten._local_scalar_dense.default"] == 1
    assert operations["aten._log_softmax.default"] == config.block_size

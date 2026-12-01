"""Bounded latent readout across anchors and compatibility with loss backends."""

import copy

import pytest
import torch

from speculators.models.leagle import chunked_loss
from speculators.models.metrics import resolve_training_loss

from .test_leagle import make_model
from .test_leagle_optimizations import run
from .test_leagle_training_diagnostics import packed_batch


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(352)


@pytest.mark.parametrize(
    ("low_rank", "joint_candidate", "options"),
    [
        (False, False, {}),
        (True, False, {"leagle_shared_loss_normalization": True}),
        (False, False, {"leagle_masked_head": True, "leagle_teacher_cache": True}),
        (False, False, {"leagle_stream_main_loss": True}),
        (False, True, {"leagle_candidate_backward_recompute": True}),
    ],
)
@pytest.mark.parametrize("anchors", ["sampled", "empty", "short"])
def test_bounded_latent_backends_match_dense_loss_metrics_and_gradients(
    low_rank, joint_candidate, options, anchors
):
    model = make_model(
        layers=1,
        loops=1,
        attention="sdpa",
        reduced=True,
        candidate_head=low_rank or joint_candidate,
        candidate_rerank=not low_rank,
    )
    model.config.latent_rollout = True
    inputs = packed_batch()
    if anchors == "empty":
        inputs["loss_mask"].zero_()
    if anchors == "short":
        inputs = {key: value[:, :3] for key, value in inputs.items()}
    flags = {
        "max_anchors": None if anchors == "short" else 3,
        "return_predictions": anchors != "empty",
    }
    loss_fn = '{"ce": 0.1, "tv": 0.9}'
    torch.manual_seed(66)
    expected = run(copy.deepcopy(model), inputs, flags, loss_fn)
    torch.manual_seed(66)
    actual = run(
        model,
        inputs,
        dict(flags, leagle_chunked_loss=True, leagle_loss_chunk_size=3, **options),
        loss_fn,
    )
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=5e-4)


def test_chunked_latent_head_batches_horizons_with_a_fixed_row_limit(monkeypatch):
    model = make_model(layers=1, loops=1, attention="sdpa").eval()
    model.config.latent_rollout = True
    states, rows, teacher, saved = [], [], [], []
    project = chunked_loss.project_output

    def record_projection(hidden, *args):
        assert len(states) == 7
        assert hidden.shape[1] <= 9
        rows.append(hidden.detach().clone())
        return project(hidden, *args)

    monkeypatch.setattr(chunked_loss, "project_output", record_projection)
    hooks = [
        model.norm.register_forward_hook(
            lambda _module, _args, output: states.append(output.detach().clone())
        ),
        model.verifier_norm.register_forward_hook(
            lambda _module, _args, output: teacher.append(output.data_ptr())
        ),
    ]

    def record_saved_tensor(tensor):
        saved.append(tensor.data_ptr())
        return tensor

    try:
        with torch.autograd.graph.saved_tensors_hooks(record_saved_tensor, lambda x: x):
            predictions, _, _ = model(
                **packed_batch(),
                ttt_steps=7,
                max_anchors=3,
                leagle_chunked_loss=True,
                leagle_loss_chunk_size=9,
                loss_config=resolve_training_loss(
                    "kl_div", loss_implementation="eager"
                ),
                collect_metrics=False,
                return_predictions=False,
            )
    finally:
        for hook in hooks:
            hook.remove()
    assert not predictions
    assert [x.shape[1] for x in rows] == [9, 9, 3]
    assert len(teacher) == 1
    assert saved.count(teacher[0]) == len(rows)
    torch.testing.assert_close(
        torch.cat(rows, dim=1), torch.stack(states, 2).flatten(1, 2)
    )

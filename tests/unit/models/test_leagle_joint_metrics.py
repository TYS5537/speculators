"""Position-level LEAGLE supervision in staged and joint decoder training."""

import copy

import pytest
import torch

from speculators.losses import resolve_loss_config
from speculators.models.sparse_teacher import SparseTeacher
from speculators.train.utils import normalize_counted_metrics

from .test_leagle import batch, forward_logits, make_model
from .test_leagle_step_decoders import grow
from .test_leagle_training_diagnostics import packed_batch


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(81)
    torch.set_num_threads(1)


@pytest.mark.parametrize(
    ("head", "sparse"),
    [
        ("dense", False),
        ("chunked", False),
        ("masked", False),
        ("chunked", True),
        ("masked", True),
    ],
)
def test_position_losses_match_the_shared_model_prefix_differences(head, sparse):
    shared = make_model(layers=1, loops=1)
    draft = grow(copy.deepcopy(shared), fusion=True)
    inputs = packed_batch()
    if sparse:
        inputs["verifier_last_hidden_states"] = SparseTeacher(
            offsets=torch.arange(10),
            ids=torch.arange(9),
            probs=torch.full((9,), 0.9),
            tail=torch.full((9,), 0.1),
            vocab_size=24,
        )
    options = {
        "loss_config": resolve_loss_config(
            '{"ce": 0.1, "tv": 0.9}', implementation="eager"
        ),
        "ttt_step_loss_decay": 0.8,
        "leagle_chunked_loss": head == "chunked",
        "leagle_masked_head": head == "masked",
        "leagle_loss_chunk_size": 2,
        "max_anchors": 5 if head == "masked" else 0,
        "return_predictions": False,
    }
    # Identical weights let the shared model provide an independent reference
    # for each contribution, including decay, packed masks and sampled starts.
    expected = []
    previous = 0.0
    with torch.no_grad():
        for steps in range(1, 4):
            _, total, counts = shared(**inputs, **options, ttt_steps=steps)
            assert "mean_position_loss_sum" not in counts
            expected.append(total - previous)
            previous = total
    for joint in (False, True):
        draft.prepare_step_decoder_training(joint=joint)
        _, loss, counts = draft(**inputs, **options)
        torch.testing.assert_close(loss, total if joint else expected[-1])
        valid = [5, 2, 1] if head == "masked" else [5, 3, 2]
        assert counts["supervision_total"] == (sum(valid) if joint else valid[-1])
        assert all(not value.requires_grad for value in counts.values())
        # Simulate the trainer's SUM reduction over two identical ranks.
        metrics = normalize_counted_metrics(
            {key: 2 * value.item() for key, value in counts.items()}, world_size=2
        )
        for step, value in enumerate(expected):
            assert metrics[f"position_{step}_loss"] == pytest.approx(value.item())
        assert metrics["mean_position_loss"] == pytest.approx(total.item() / 3)
        assert "supervision_total" not in metrics


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("fusion", [False, True])
def test_logging_does_not_change_gradients_or_require_frozen_heads(joint, fusion):
    draft = grow(make_model(layers=1, loops=1), fusion=fusion)
    draft.prepare_step_decoder_training(joint=joint)
    inputs = packed_batch()
    results = []
    for collect in (False, True):
        draft.zero_grad(set_to_none=True)
        scores, (_, loss, counts) = forward_logits(
            draft,
            inputs,
            collect_metrics=collect,
            return_predictions=False,
            loss_config=resolve_loss_config("kl_div", implementation="eager"),
        )
        assert scores.shape[1] == (3 if collect or joint else 1)
        if not collect:
            assert set(counts) == {"loss_sum", "loss_total", "supervision_total"}
        loss.backward()
        gradients = {
            name: param.grad.clone()
            for name, param in draft.named_parameters()
            if param.requires_grad
        }
        assert any(name.startswith("layers.") for name in gradients) is joint
        results.append((loss.detach(), gradients, counts["supervision_total"]))
    torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("collect", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("heads", [False, True])
def test_short_packs_keep_all_metric_keys_and_distributed_gradients(
    joint, collect, masked, heads
):
    draft = grow(
        make_model(layers=1, loops=1, candidate_head=heads, candidate_rerank=False),
        steps=7,
        fusion=True,
        heads=heads,
    )
    draft.prepare_step_decoder_training(joint=joint)
    _, loss, counts = draft(
        **batch(length=2),
        verifier_last_hidden_states=torch.randn(1, 2, 16),
        loss_mask=torch.full((1, 2), not masked),
        leagle_masked_head=True,
        loss_config=resolve_loss_config("kl_div", implementation="eager"),
        return_predictions=False,
        collect_metrics=collect,
    )
    # The last five positions are beyond the local sequence. The first two
    # still provide three valid targets to a joint update.
    assert counts["supervision_total"] == (3 if joint and not masked else 0)
    assert (loss.item() > 0) == (joint and not masked)
    loss.backward()
    assert all(p.grad is not None for p in draft.parameters() if p.requires_grad)
    if collect:
        assert counts["mean_position_loss_total"] == (0 if masked else 2)
        for step in range(7):
            supervised = not masked and step < 2
            assert counts[f"position_{step}_loss_total"] == int(supervised)
            assert (counts[f"position_{step}_loss_sum"].item() > 0) == supervised
        if joint:
            torch.testing.assert_close(counts["mean_position_loss_sum"], loss.detach())

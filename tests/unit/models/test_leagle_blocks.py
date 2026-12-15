"""LEAGLE block recurrence, per-token supervision and proposal equivalence."""

import copy

import pytest
import torch

from speculators.models.leagle.sparse_candidates import SparseCandidateLogits
from speculators.models.metrics import resolve_training_loss

from .test_leagle import batch, make_model
from .test_leagle_training_diagnostics import packed_batch


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(42)
    torch.set_num_threads(1)


@pytest.mark.parametrize(("width", "steps"), [(2, 7), (3, 7), (4, 15), (7, 7)])
@pytest.mark.parametrize("window", [None, 4])
def test_parallel_trajectories_match_proposals_at_block_boundaries(
    width, steps, window
):
    model = make_model(layers=1, attention="sdpa", reduced=True).eval()
    model.layers[0].self_attn.sliding_window = window
    model.enable_block_training(width)
    inputs = batch()
    blocks = []
    with model.lm_head.register_forward_hook(
        lambda _m, _args, output: blocks.append(output.unflatten(1, (-1, 6)))
    ):
        predictions = model(**inputs, ttt_steps=steps)
    assert [part.shape[1] for part in blocks] == [
        min(width, steps - start) for start in range(0, steps, width)
    ]
    for anchor in (0, 2, 5):
        ids, logits = model.propose(
            inputs["hidden_states"][:, : anchor + 1],
            inputs["input_ids"][:, anchor : anchor + 1],
            num_tokens=steps,
        )
        torch.testing.assert_close(ids, torch.stack(predictions, dim=1)[:, :, anchor])
        torch.testing.assert_close(
            logits, torch.cat(blocks, dim=1)[:, :, anchor], rtol=2e-5, atol=2e-6
        )


def test_teacher_only_feeds_completed_blocks_and_respects_token_order():
    model = make_model(layers=1, loops=1).eval()
    model.enable_block_training(3)
    inputs = batch(9)
    inputs["input_ids"] = torch.arange(9).unsqueeze(0)
    seen, scores = [], []
    with (
        model.embed_tokens.register_forward_pre_hook(
            lambda _m, args: seen.append(args[0].clone())
        ),
        model.lm_head.register_forward_hook(
            lambda _m, _args, output: scores.append(output.detach())
        ),
    ):
        model(**inputs, ttt_steps=7, teacher_forcing=True)
        # Change token 1 inside the first block. Anchor zero must not see it
        # until the second call. All three block tokens affect the next input.
        inputs["input_ids"][0, 1] = 15
        model(**inputs, ttt_steps=7, teacher_forcing=True)
    assert seen[1][0, 0].tolist() == [1, 2, 3]
    assert seen[2][0, 0].tolist() == [4, 5, 6]
    torch.testing.assert_close(scores[0][:, ::9], scores[3][:, ::9])
    assert not torch.allclose(scores[1][:, 0], scores[4][:, 0])


@pytest.mark.parametrize("teacher_forcing", [True, False])
@pytest.mark.parametrize("candidate", [True, False])
def test_block_loss_and_gradients_match_chunked_sparse_training(
    teacher_forcing, candidate
):
    base = make_model(layers=1, loops=2, attention="sdpa", candidate_head=candidate)
    base.enable_block_training(3)
    data = packed_batch()
    results = []
    for optimized in (False, True):
        model = copy.deepcopy(base).train()
        model.set_activation_checkpointing(optimized)
        torch.manual_seed(34)
        predictions, loss, metrics = model(
            **data,
            ttt_steps=7,
            max_anchors=4,
            teacher_forcing=teacher_forcing,
            ttt_step_loss_decay=0.8,
            loss_config=resolve_training_loss(
                '{"ce": 0.1, "tv": 0.9}', loss_implementation="legacy"
            ),
            leagle_chunked_loss=optimized,
            leagle_loss_chunk_size=2,
            leagle_sparse_attention=optimized,
            leagle_attn_chunk_size=2,
            leagle_reuse_training_kv=optimized,
            leagle_cache_attention_masks=optimized,
        )
        loss.backward()
        assert len(predictions) == 7
        grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
        assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
        assert grads["block_head.up.weight"].abs().sum() > 0
        results.append((predictions, loss.detach(), metrics, grads))
    torch.testing.assert_close(*results, atol=2e-5, rtol=2e-4)


def test_ar_override_and_sparse_sampling_preserve_token_budget():
    draft = make_model(layers=1, loops=1, candidate_head=True, reduced=True).eval()
    data = batch()
    args = (data["hidden_states"], data["input_ids"][:, -1:])
    expected = draft.propose(*args)
    draft.enable_block_training(3)
    draft.set_inference_block_size(1)
    torch.testing.assert_close(draft.propose(*args), expected, atol=0, rtol=0)
    assert draft.config.leagle_block_size == 3
    with pytest.raises(ValueError, match="block size"):
        draft.set_inference_block_size(4)
    draft.set_inference_block_size(None)
    draft.set_inference_optimizations(sparse_candidates=True, static_kv=True)
    for count in (1, 2, 3, 4, 7):
        tokens, scores = draft.propose(*args, num_tokens=count, temperature=1.0)
        assert isinstance(scores, SparseCandidateLogits)
        assert scores.indices.shape == scores.values.shape == (1, count, 3)
        assert tokens.shape == (1, count)
        assert (scores.indices == tokens.unsqueeze(-1)).any(-1).all()
        assert (tokens % 2 == 0).all()

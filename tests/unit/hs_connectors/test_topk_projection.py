"""Qwen-style Top-K teacher extraction from a local checkpoint."""

import json

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec
from hs_connectors.topk_projection import TopKProjector
from safetensors.torch import load_file, save_file
from torch.nn import functional

from tests.unit.hs_connectors import test_speczip_writer as writer_tests

writer_module = writer_tests.module


def _save_model(path, *, tied=False, sharded=False, vocab=513):
    rng = torch.Generator().manual_seed(7)
    norm = torch.rand(8, generator=rng).bfloat16() + 0.5
    head = torch.randn(vocab, 8, generator=rng).bfloat16()
    head[0, 0] = 16
    config = {
        "model_type": "qwen3",
        "hidden_size": 8,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": tied,
    }
    (path / "config.json").write_text(json.dumps(config))
    tensors = {
        "model.norm.weight": norm,
        "model.embed_tokens.weight" if tied else "lm_head.weight": head,
    }
    if sharded:
        shards = {}
        for i, (name, tensor) in enumerate(tensors.items()):
            shards[name] = f"shard_{i}.safetensors"
            save_file({name: tensor}, path / shards[name])
        shards["model.layers.0.weight"] = "unused.safetensors"
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": shards})
        )
    else:
        save_file(tensors, path / "model.safetensors")
    return norm, head


@pytest.mark.parametrize(("tied", "sharded"), [(False, True), (True, False)])
@pytest.mark.parametrize("threshold", [0.8, 0.999, 1.0])
def test_project_teacher_preserves_mass_and_ce_labels(
    tmp_path, tied, sharded, threshold
):
    norm, head = _save_model(tmp_path, sharded=sharded, tied=tied)
    project = TopKProjector.from_pretrained(tmp_path)
    hs = torch.randn(71, 3, 8, generator=torch.Generator().manual_seed(2)).bfloat16()
    teacher = hs[:, -1]
    teacher[:2].zero_()
    teacher[1, 0] = 1
    raw = teacher.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        sparse = project(teacher, threshold)
    assert torch.equal(raw, teacher)
    offsets = sparse["speczip_teacher_offsets"]
    ids = sparse["speczip_teacher_ids"]
    probs = sparse["speczip_teacher_probs"]
    tail = sparse["speczip_teacher_tail"]
    assert offsets.shape == (len(teacher) + 1,)
    assert offsets.dtype == torch.long
    assert offsets[-1] == len(probs)
    assert ids.dtype == torch.int32
    assert probs.dtype == tail.dtype == torch.float32
    assert offsets[1] > 128  # Uniform row widens the search beyond the first pass.
    if threshold < 1:
        assert offsets[2] - offsets[1] == 1
    unit = functional.rms_norm(raw.float(), (8,), eps=1e-6)
    dense = functional.linear(unit.bfloat16() * norm, head).float().softmax(-1)
    assert torch.equal(ids[offsets[:-1]], dense.argmax(-1))
    for row, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        retained = probs[start:stop]
        keep = ids[start:stop].long()
        assert keep.unique().numel() == len(keep)
        torch.testing.assert_close(retained, dense[row, keep], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            retained, dense[row].topk(len(keep)).values, atol=1e-6, rtol=1e-5
        )
        assert retained.sum().item() >= threshold - 1e-6
        if threshold < 1:
            assert retained[:-1].double().sum().item() < threshold
        else:
            assert len(keep) == len(head)
            assert tail[row] == 0
        assert (retained.sum() + tail[row]).item() == pytest.approx(1)


def test_empty_and_invalid_teacher(tmp_path):
    _save_model(tmp_path)
    project = TopKProjector.from_pretrained(tmp_path)
    empty = torch.empty((0, 8), dtype=torch.bfloat16)
    sparse = project(empty, 0.999)
    assert sparse["speczip_teacher_offsets"].tolist() == [0]
    assert not sparse["speczip_teacher_probs"].numel()
    with pytest.raises(ValueError, match="threshold"):
        project(empty, 1.1)
    with pytest.raises(ValueError, match="width"):
        project(empty[:, :7], 0.9)
    with pytest.raises(ValueError, match="Non-finite"):
        project(torch.full((1, 8), torch.nan, dtype=torch.bfloat16), 0.9)


def test_reject_unknown_norm_or_missing_untied_head(tmp_path):
    _save_model(tmp_path, tied=True)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    path.write_text(json.dumps({**config, "model_type": "gemma"}))
    with pytest.raises(ValueError, match="RMSNorm"):
        TopKProjector.from_pretrained(tmp_path)
    path.write_text(json.dumps({**config, "tie_word_embeddings": False}))
    with pytest.raises(ValueError, match="lm_head.weight"):
        TopKProjector.from_pretrained(tmp_path)


def test_topk_connector_projects_before_publishing(tmp_path, writer_module):
    data = torch.randn(96, 3, 8, generator=torch.Generator().manual_seed(8)).bfloat16()
    codec = SpecZipCodec.fit(
        lambda: [data], ratio=8, teacher_compression="topk", teacher_vocab_size=513
    )
    path = tmp_path / "speczip.safetensors"
    codec.save(path)
    caches = {"states": data.view(-1, 4, 3, 8)}
    config = {"speczip_codec": str(path)}
    writer = writer_module.SpecZipHiddenStatesConnector(config, None, None)
    with pytest.raises(ValueError, match="speczip_teacher_model"):
        writer.register_kv_caches(caches)
    writer.shutdown()
    config["speczip_teacher_model"] = str(tmp_path)
    _save_model(tmp_path, vocab=17)
    writer = writer_module.SpecZipHiddenStatesConnector(config, None, None)
    with pytest.raises(ValueError, match="dimensions"):
        writer.register_kv_caches(caches)
    writer.shutdown()
    _save_model(tmp_path)
    writer = writer_module.SpecZipHiddenStatesConnector(config, None, None)
    writer.register_kv_caches(caches)
    pending, response, _ = writer_tests._pending(writer, tmp_path)
    writer._submit_async_write(pending)
    writer.shutdown()
    assert not writer.errors
    packed = load_file(response)
    assert "hidden_states" not in packed
    assert "speczip_teacher" not in packed
    expected = TopKProjector.from_pretrained(tmp_path)(
        torch.cat([data[8:12], data[:2]])[:, -1], codec.teacher_threshold
    )
    decoded = codec.decode(packed)
    for name, value in expected.items():
        assert torch.equal(decoded[name], value)

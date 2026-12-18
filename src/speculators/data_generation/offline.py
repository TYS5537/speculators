import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import torch
from hs_connectors.cache_io import cache_indices

if TYPE_CHECKING:
    from hs_connectors.speczip import SpecZipCodec

logger = logging.getLogger(__name__)


def check_hidden_states(data: dict, tokens: list[int]):
    required = {"token_ids", "hidden_states"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Hidden-state payload is missing keys: {missing}")

    token_ids = data["token_ids"]
    if not isinstance(token_ids, torch.Tensor) or token_ids.ndim != 1:
        raise ValueError("Hidden-state token IDs must be one-dimensional")
    t_ids = token_ids.tolist()
    if t_ids != tokens:
        raise ValueError(f"Token ids don't match expected token ids {tokens}")

    hs = data["hidden_states"]
    if not isinstance(hs, torch.Tensor):
        raise ValueError(f"Hidden states must be a tensor, got {type(hs).__name__}")
    if hs.ndim != 3 or hs.shape[1] < 1 or hs.shape[2] < 1:  # noqa: PLR2004
        raise ValueError(
            "Hidden states must have shape [tokens, auxiliary+teacher, width]"
        )
    if not hs.is_floating_point():
        raise ValueError("Hidden states must be floating-point with no NaN/Inf values")
    if len(tokens) != hs.shape[0]:
        raise ValueError(
            f"Sequence length of hidden states {hs.shape[0]}"
            f" doesn't match num tokens {len(tokens)}"
        )

    fp8 = hs.dtype == getattr(torch, "float8_e4m3fn", None)
    if fp8 or "hidden_states_scales" in data:
        scales = data.get("hidden_states_scales")
        if (
            not fp8
            or not isinstance(scales, torch.Tensor)
            or scales.shape != (len(tokens), 1, 1)
            or scales.dtype != torch.float32
            or not torch.isfinite(scales).all()
            or not (scales > 0).all()
        ):
            raise ValueError(
                "FP8 hidden states require finite positive float32 scales "
                "of shape [tokens, 1, 1]"
            )

    nan_count = 0
    inf_count = 0
    affected_layers: set[int] = set()
    rows_per_chunk = 256
    for start in range(0, hs.shape[0], rows_per_chunk):
        # Process hidden states in chunks to avoid OOMs
        chunk = hs[start : start + rows_per_chunk]
        if fp8:
            chunk = chunk.float()
        finite = torch.isfinite(chunk)
        if finite.all():
            continue
        nan_count += int(torch.isnan(chunk).sum().item())
        inf_count += int(torch.isinf(chunk).sum().item())
        if hs.ndim >= 3:  # noqa: PLR2004
            bad_layers = (~finite).flatten(start_dim=2).any(dim=(0, 2))
            affected_layers.update(
                bad_layers.nonzero(as_tuple=False).flatten().tolist()
            )

    if nan_count or inf_count:
        details = (
            f"shape={tuple(hs.shape)}, dtype={hs.dtype}, "
            f"nan_count={nan_count}, inf_count={inf_count}"
        )
        if affected_layers:
            details += f", affected layer slots={sorted(affected_layers)}"
        raise ValueError(f"Hidden states contain non-finite NaN/Inf values ({details})")


def align_hidden_states(data: dict, tokens: list[int], *, allow_prefix: bool = False):
    """Select an exact causal prefix from an otherwise complete HS response.

    Multimodal requests must retain the complete messages/images at the server.
    Only their returned states may be shortened, after validating token identity
    and the full response shape. Text requests keep exact-length validation.
    """
    if not allow_prefix:
        check_hidden_states(data, tokens)
        return data
    if (
        not isinstance(data.get("token_ids"), torch.Tensor)
        or data["token_ids"].ndim != 1
    ):
        raise ValueError("Hidden-state token IDs must be one-dimensional")
    actual = data["token_ids"].tolist()
    if len(actual) < len(tokens) or actual[: len(tokens)] != tokens:
        raise ValueError("Hidden-state token IDs do not match the training prefix")
    check_hidden_states(data, actual)
    return data | {
        key: data[key][: len(tokens)]
        for key in ("token_ids", "hidden_states", "hidden_states_scales")
        if key in data
    }


def validate_existing_hidden_states(
    output_path: Path,
    dataset,
    indices: list[int],
    *,
    codec: "SpecZipCodec | None" = None,
):
    """Keep valid caches; preserve invalid files under unique quarantine names.

    The caller supplies only this rank's requested rows, so other ranks and files
    beyond max_samples are never renamed. Quarantined files are ignored by cache
    discovery and can be inspected or recovered by the user. SpecZip caches are
    read-only here. A codebook error can affect every row and must never cause
    packed data to be quarantined or regenerated as raw hidden states.
    """
    from safetensors import SafetensorError  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    valid = []
    codebook = output_path / "speczip.safetensors"
    speczip_cache = codec is not None or codebook.exists()
    for index in indices:
        path = output_path / f"hs_{index}.safetensors"
        item = dataset[index]
        tokens = item["input_ids"]
        if not isinstance(tokens, list):
            tokens = tokens.tolist()
        allow_prefix = any(
            isinstance(message.get("content"), list)
            for message in item.get("messages", [])
        )
        packed = speczip_cache
        try:
            sample = load_file(path)
            packed = packed or any(key.startswith("speczip_") for key in sample)
            if packed:
                if codec is None:
                    from hs_connectors.speczip import SpecZipCodec  # noqa: PLC0415

                    codec = SpecZipCodec.load(codebook)
                codec.prepare_for_cache(sample, tokens, allow_prefix=allow_prefix)
            else:
                align_hidden_states(sample, tokens, allow_prefix=allow_prefix)
        except (KeyError, ValueError, RuntimeError, SafetensorError) as exc:
            if packed:
                raise
            quarantined = path.with_name(f"{path.name}.invalid-{uuid4().hex}")
            path.rename(quarantined)
            logger.warning(
                "Invalid HS cache for row %d preserved at %s; regenerating: %s",
                index,
                quarantined,
                exc,
            )
        else:
            valid.append(index)
    return valid


def get_existing_hidden_state_indices(output_path: Path) -> list[int]:
    """Only count canonical names that a subsequent cache read can open."""
    return sorted(cache_indices(output_path)) if output_path.exists() else []


def _check_resampled_cache(cfg: dict, root: Path, rows: int) -> int:
    """Check that the published data, cache and verifier belong to the same run."""
    ready_path = root / "ready.json"
    if not ready_path.is_file():
        raise ValueError(
            "Resampling is incomplete. Finish generation before offline training."
        )
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if (
        Path(cfg["hidden_states_path"]).resolve() != root / "hidden_states"
        or Path(cfg["data_path"]).resolve() != root / "data"
        or ready["backend"] != cfg["hidden_states_backend"]
        or ready["rows"] != rows
    ):
        raise ValueError(
            "Resampled data, backend and cache must match the same completed run."
        )
    identity = json.loads((root / "identity.json").read_text(encoding="utf-8"))[
        "identity"
    ]
    if identity["target_layer_ids"] != list(cfg["target_layer_ids"]) or identity[
        "model"
    ] != str(Path(cfg["verifier_name_or_path"]).resolve()):
        raise ValueError("Model or target layers differ from the resampling run.")
    return ready["max_seq_len"]


def validate_training_cache(
    cfg: dict, *, resampled_dir: str | None = None
) -> tuple[int, int, int]:
    """Check a local Arrow cache and return row count, split index and known max length.

    Determine the split from the requested dataset prefix, never the number of
    files on disk. A missing row must not silently move the validation boundary.
    """
    from datasets import load_from_disk  # noqa: PLC0415

    backend = cfg["hidden_states_backend"]
    if (
        cfg["legacy_data"]
        or not cfg.get("hidden_states_path")
        or backend not in ("file", "speczip")
    ):
        raise ValueError("Expected an Arrow dataset and a local HS cache.")
    cache = Path(cfg["hidden_states_path"]).resolve()
    data = Path(cfg["data_path"]).resolve()
    if backend == "speczip" and not (cache / "speczip.safetensors").is_file():
        raise ValueError(f"Missing SpecZip codebook in {cache}. Check SPECZIP_CACHE.")
    if not data.is_dir() or not Path(cfg["verifier_name_or_path"]).is_dir():
        raise ValueError("Check MODEL and DATA_PATH. Run from the repository root.")
    rows = len(load_from_disk(str(data)))
    root = cache.parent
    if resampled_dir and Path(resampled_dir).resolve() != root:
        raise ValueError("RESAMPLED_DIR conflicts with the saved run.")
    longest = 0
    if backend == "file" or resampled_dir or (root / "identity.json").exists():
        longest = _check_resampled_cache(cfg, root, rows)
    count = min(rows, cfg["max_samples"] or rows)
    split = int(count * cfg["train_data_ratio"])
    if not 0 < split < count:
        raise ValueError(
            "Need non-empty train and validation splits. "
            "Check MAX_SAMPLES and TRAIN_DATA_RATIO."
        )
    existing = cache_indices(cache)
    gap = next((i for i in range(count) if i not in existing), None)
    if gap is not None:
        raise ValueError(
            f"Missing {cache / f'hs_{gap}.safetensors'} among the first {count} rows. "
            "Finish generation or set MAX_SAMPLES to the generated prefix "
            "for a new run."
        )
    return count, split, longest


def rank_indices(
    num_samples: int, max_samples: int | None, world_size: int, rank: int
) -> range:
    """Assign a contiguous shard of the requested prefix without materializing it."""
    target = num_samples if max_samples is None else min(max_samples, num_samples)
    size, remainder = divmod(max(0, target), world_size)
    start = rank * size + min(rank, remainder)
    return range(start, start + size + (rank < remainder))


def get_indices_to_process(
    num_samples: int,
    max_samples: int | None,
    existing: list[int],
    world_size: int,
    rank: int,
) -> list[int]:
    """Return missing rows from this rank's shard in dataset order."""
    requested = rank_indices(num_samples, max_samples, world_size, rank)
    cached = set(existing)
    to_process = [i for i in requested if i not in cached]
    hits = len(requested) - len(to_process)
    if not to_process:
        logger.info("All samples for this rank already processed!")
    elif hits:
        logger.info("Found %d existing samples for rank %d.", hits, rank)
    return to_process

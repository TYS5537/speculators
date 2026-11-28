"""Resolve dataset sources shared by the render and legacy preprocessing paths."""

from collections.abc import Callable
from pathlib import Path

from datasets import Dataset as HFDataset
from datasets import concatenate_datasets, load_dataset, load_from_disk
from huggingface_hub import hf_hub_download

from speculators.data_generation.configs import DATASET_CONFIGS


def _shuffle_and_limit(dataset: HFDataset, seed: int, limit: int | None) -> HFDataset:
    dataset = dataset.shuffle(seed=seed)
    if limit is not None and len(dataset) > limit:
        dataset = dataset.select(range(limit))
    return dataset


def prepare_source_rows(
    dataset: HFDataset,
    normalize_fn: Callable[[dict], dict] | None,
    *,
    seed: int,
    max_samples: int | None,
    num_proc: int,
) -> HFDataset:
    """Retain up to three times the final sample limit before filtering."""
    limit = 3 * max_samples if max_samples is not None else None
    dataset = _shuffle_and_limit(dataset, seed, limit)
    if normalize_fn is not None:
        dataset = dataset.map(normalize_fn, num_proc=num_proc, keep_in_memory=True)
    return dataset


def combine_processed_datasets(
    datasets: list[HFDataset], *, seed: int, max_samples: int | None, allow_empty: bool
) -> HFDataset:
    combined = _shuffle_and_limit(concatenate_datasets(datasets), seed, max_samples)
    if len(combined) == 0 and not allow_empty:
        raise ValueError(
            "No samples remain after preprocessing. Check the dataset schema, "
            "assistant masking, and --minimum-valid-tokens. Pass "
            "--allow-empty-output if an empty dataset is intentional."
        )
    return combined


def load_hf_dataset(spec: str, *, legacy: bool = False) -> tuple[HFDataset, None]:
    """Read hf:<id>[:<split>] or hf:<id>:<subset>:<split>, defaulting to train."""
    subset: str | None
    match spec.removeprefix("hf:").split(":"):
        case [hf_id]:
            subset, split = None, "train"
        case [hf_id, split]:
            subset = None
        case [hf_id, subset, split]:
            pass
        case _:
            raise ValueError(
                f"Invalid hf: spec '{spec}'. "
                f"Expected hf:<dataset_id>[:<subset>:<split>]."
            )

    if not hf_id:
        raise ValueError(f"Invalid hf: spec '{spec}': missing dataset id.")
    if subset == "":
        raise ValueError(f"Invalid hf: spec '{spec}': empty subset.")
    if not split:
        raise ValueError(f"Invalid hf: spec '{spec}': empty split.")

    raw_dataset = load_dataset(hf_id, name=subset, split=split)

    columns = set(raw_dataset.column_names)
    if "conversations" in columns or {"input_ids", "loss_mask"} <= columns:
        return raw_dataset, None
    if legacy:
        if "messages" in columns:
            return raw_dataset, None
        raise ValueError(
            f"HuggingFace dataset '{hf_id}' (split '{split}') is not in "
            f"conversations format: expected a 'conversations' column but found "
            f"{raw_dataset.column_names}. Pass a dataset already in conversations "
            f"format, or add a preset to DATASET_CONFIGS with a normalize_fn."
        )
    raise ValueError(
        f"HuggingFace dataset '{hf_id}' (split '{split}') is not in "
        "a supported format: expected a conversations format with a "
        "'conversations' column or a pre-tokenized format with both "
        f"'input_ids' and 'loss_mask', but found {raw_dataset.column_names}. "
        "Pass a dataset in one of those formats, or add a preset to "
        "DATASET_CONFIGS with a normalize_fn."
    )


def load_hf_jsonl_file(spec: str) -> tuple[HFDataset, None]:
    """Download and load one JSON/JSONL file from a Hugging Face dataset repo.

    The URI form is ``hf://datasets/<org>/<repo>/<path>``. Keeping the
    download here means the normal prepare-data path still handles source
    normalization, pretokenized pass-through, and output caching uniformly.
    """
    match spec.removeprefix("hf://datasets/").split("/", 2):
        case [org, dataset, filename] if org and dataset and filename:
            repo_id = f"{org}/{dataset}"
        case _:
            raise ValueError(
                f"Invalid Hugging Face JSONL URI '{spec}'. Expected "
                "hf://datasets/<organization>/<dataset>/<file>.jsonl."
            )

    if not filename.endswith((".json", ".jsonl")):
        raise ValueError(
            f"Hugging Face source '{spec}' must point to a .json or .jsonl file."
        )
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
    )
    return load_dataset("json", data_files=local_path, split="train"), None


def load_raw_dataset(
    train_data_path: str, *, legacy: bool = False
) -> tuple[HFDataset, Callable[[dict], dict] | None]:
    """Load a JSON file, dataset directory, named preset or Hugging Face source.

    Legacy preprocessing also accepts a Hub dataset with a messages column.
    The render pipeline additionally understands hf://datasets/ file URIs.
    """
    if not legacy and train_data_path.startswith("hf://datasets/"):
        return load_hf_jsonl_file(train_data_path)

    if train_data_path.endswith((".jsonl", ".json")):
        return load_dataset("json", data_files=train_data_path, split="train"), None

    path = Path(train_data_path)
    if path.is_dir():
        if (path / "state.json").is_file() and (path / "dataset_info.json").is_file():
            dataset = load_from_disk(str(path))
            if not isinstance(dataset, HFDataset):
                raise ValueError("Expected one saved Dataset, not a DatasetDict")
            return dataset.with_format(None), None
        data_files = sorted(
            str(p)
            for p in (*path.rglob("*.json"), *path.rglob("*.jsonl"))
            if p.name not in {"dspark_dsv4_data.json", "dspark_dsv4_hs.json"}
        )
        if not data_files:
            raise ValueError(
                f"No .json/.jsonl files found in directory: {train_data_path}"
            )
        return load_dataset("json", data_files=data_files, split="train"), None

    if train_data_path in DATASET_CONFIGS:
        config = DATASET_CONFIGS[train_data_path]
        raw_dataset = load_dataset(
            config.hf_path, name=config.subset, split=config.split
        )
        if config.filter_fn is not None:
            raw_dataset = raw_dataset.filter(config.filter_fn)
        return raw_dataset, config.normalize_fn

    if train_data_path.startswith("hf:"):
        return load_hf_dataset(train_data_path, legacy=legacy)

    hub_file = "" if legacy else "hf://datasets/<org>/<repo>/<file>.jsonl, "
    raise ValueError(
        f"Unsupported dataset: {train_data_path}. Supported: local .json/.jsonl "
        f"file, {hub_file}local directory of .json/.jsonl files, "
        f"hf:<id>[:<subset>:<split>], or a preset {list(DATASET_CONFIGS)}."
    )

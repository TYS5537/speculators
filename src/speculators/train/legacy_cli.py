"""Train CLI declaration, algorithm defaults, and argument validation."""

import argparse

from hs_connectors import HiddenStatesBackend
from speculators.models.metrics import resolve_loss_config
from speculators.train.config.cli_fields import field_argument_kwargs
from speculators.train.config.schema import _GROUPS, _ROOT_FIELDS, TrainConfig
from speculators.train.model_config import (
    DECODER_SHAPING_FLAGS,
    PRETRAINED_MODEL_CONFIG_FLAGS,
    validate_draft_init_args,
)
from speculators.utils.argparse_utils import explicitly_provided_dests

DSPARK_PAPER_LOSS_FN = '{"ce": 0.1, "tv": 0.9}'
DSPARK_PAPER_BLOCK_SIZE = 7
DSPARK_PAPER_NUM_LAYERS = 5
DSPARK_PAPER_EPOCHS = 10


def _checkpoint_freq(value: str) -> float:
    fvalue = float(value)
    if fvalue <= 0:
        raise argparse.ArgumentTypeError("--checkpoint-freq must be > 0")
    if fvalue > 1 and not fvalue.is_integer():
        raise argparse.ArgumentTypeError(
            f"--checkpoint-freq={fvalue} is not an integer. Values > 1 are treated "
            "as epoch counts and must be whole numbers."
        )
    return fvalue


# Explicit allowlist preserves the legacy flag surface and registration order.
# New config-only fields must not silently add flags (or change abbreviations) here.
_LEGACY_FIELDS = [
    "verifier_name_or_path",
    "trust_remote_code",
    "speculator_type",
    "from_pretrained",
    "draft_config",
    "dry_run",
    "data_path",
    "hidden_states_backend",
    "vllm_endpoint",
    "on_missing",
    "on_generate",
    "request_timeout",
    "max_retries",
    "legacy_data",
    "save_path",
    "epochs",
    "lr",
    "train_data_ratio",
    "no_resume_from_checkpoint",
    "logger",
    "total_seq_len",
    "log_freq",
    "profile_freq",
    "log_dir",
    "run_name",
    "num_layers",
    "draft_arch",
    "draft_hidden_act",
    "draft_mrope_full_head_hack",
    "target_layer_ids",
    "target_hidden_state_format",
    "dsv4_external_arrow",
    "token_freq_path",
    "draft_vocab_size",
    "d2t_path",
    "t2d_path",
    "mask_token_id",
    "loss_fn",
    "seed",
    "hidden_states_dtype",
    "deterministic_cuda",
    "block_size",
    "sample_from_anchor",
    "max_anchors",
    "dflash_decay_gamma",
    "per_position_loss_weight",
    "dpace_alpha",
    "markov_rank",
    "markov_head_type",
    "enable_confidence_head",
    "confidence_head_with_markov",
    "confidence_detach_features",
    "confidence_head_alpha",
    "confidence_length_alpha",
    "confidence_loss_weighting",
    "first_error_focal_alpha",
    "adaptive_loss",
    "ssal_curriculum",
    "ssal_curriculum_start",
    "ssal_curriculum_end",
    "draft_attn_impl",
    "sliding_window",
    "full_attention_indices",
    "sliding_window_non_causal",
    "num_workers",
    "prefetch_factor",
    "noise_std",
    "checkpoint_freq",
    "save_best",
    "activation_checkpointing",
    "activation_checkpoint_layers",
    "fsdp_shard",
    "scheduler_type",
    "scheduler_warmup_steps",
    "scheduler_warmup_ratio",
    "scheduler_total_steps",
    "scheduler_num_cosine_cycles",
    "optimizer",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "max_grad_norm",
    "muon_lr",
    "muon_momentum",
    "muon_weight_decay",
    "muon_ns_steps",
    "muon_adjust_lr_fn",
]

# Only differences from the schema belong here. Algorithm-derived defaults and
# validation still run in finalize_train_args, never during parser construction.
_LEGACY_DEFAULTS = {
    "verifier_name_or_path": None,
    "lr": 1e-4,
    "num_layers": 1,
    "loss_fn": "kl_div",
    "block_size": 8,
    "max_anchors": 3072,
    "per_position_loss_weight": "fixed-exp-decay",
    "sliding_window_non_causal": False,
}
_LEGACY_HELP = {
    "speculator_type": "Draft algorithm supported by this branch: DSpark.",
    "epochs": "Training epochs (DSpark default: 10).",
    "num_layers": "Draft decoder layers (DSpark default: 5).",
    "block_size": "Draft block size (legacy DSpark default: 7).",
    "max_anchors": "Maximum training anchors per pack (legacy default: 3072).",
    "muon_lr": "LR for Muon 2D weights; defaults to 10*lr in the legacy recipe.",
    "dflash_decay_gamma": "Position-loss decay gamma; defaults to the block size.",
}


def build_train_parser() -> argparse.ArgumentParser:
    """Declare legacy options from shared fields without resolving a TrainConfig."""
    parser = argparse.ArgumentParser()
    fields = {name: TrainConfig.model_fields[name] for name in _ROOT_FIELDS}
    fields.update(
        {
            name: field
            for group in _GROUPS.values()
            for name, field in group.model_fields.items()
        }
    )
    overrides = {
        "verifier_name_or_path": {"required": True},
        "draft_arch": {"choices": ["qwen3"]},
        "hidden_states_backend": {
            "type": None,
            "choices": list(HiddenStatesBackend.registry),
        },
        "on_missing": {"type": None},
        "on_generate": {"type": None},
        "target_hidden_state_format": {"type": None},
        "per_position_loss_weight": {"type": None},
        "sliding_window_non_causal": {"action": argparse.BooleanOptionalAction},
        "activation_checkpointing": {"action": "store_true"},
        "checkpoint_freq": {"type": _checkpoint_freq},
    }
    for name in _LEGACY_FIELDS:
        field = fields[name]
        kwargs = field_argument_kwargs(field)
        kwargs["default"] = (
            _LEGACY_DEFAULTS[name]
            if name in _LEGACY_DEFAULTS
            else field.get_default(call_default_factory=True)
        )
        kwargs.update(overrides.get(name, {}))
        if name in _LEGACY_HELP:
            kwargs["help"] = _LEGACY_HELP[name]
        parser.add_argument("--" + name.replace("_", "-"), dest=name, **kwargs)
        if name == "hidden_states_backend":
            for backend_cls in HiddenStatesBackend.registry.values():
                backend_cls.add_train_args(parser)
    return parser


def _apply_dspark_paper_defaults(args: argparse.Namespace, provided: set[str]) -> None:
    """Fill the DSpark recipe in order, retaining explicit CLI values.

    Resolve block size before deriving gamma; the shared defaults and validation
    still run afterwards. This helper neither normalizes aliases nor tracks flags.
    """
    if "block_size" not in provided:
        args.block_size = DSPARK_PAPER_BLOCK_SIZE
    if "dflash_decay_gamma" not in provided:
        # The paper uses the proposal length gamma in w_k=exp(-(k-1)/gamma).
        args.dflash_decay_gamma = float(args.block_size)
    if "epochs" not in provided:
        args.epochs = DSPARK_PAPER_EPOCHS
    if "loss_fn" not in provided:
        args.loss_fn = DSPARK_PAPER_LOSS_FN
    if "num_layers" not in provided:
        args.num_layers = DSPARK_PAPER_NUM_LAYERS


def _apply_training_defaults(args: argparse.Namespace, provided: set[str]) -> None:
    """Apply DSpark defaults without replacing explicit options."""
    _apply_dspark_paper_defaults(args, provided)
    if args.draft_arch is None:
        args.draft_arch = "qwen3"
    if args.muon_lr is None:
        args.muon_lr = 10 * args.lr


def _validate_training_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, provided: set[str]
) -> None:
    """Validate initialized DSpark arguments."""
    validate_draft_init_args(parser, args, provided)
    if args.speculator_type != "dspark":
        parser.error("This branch supports --speculator-type dspark only")
    if args.max_anchors < 0:
        parser.error("--max-anchors must be nonnegative")
    resolve_loss_config(args.loss_fn)
    if args.per_position_loss_weight == "dpace":
        if args.loss_fn != "ce":
            parser.error("--per-position-loss-weight=dpace requires --loss-fn=ce")
        if not 0.0 < args.dpace_alpha <= 1.0:
            parser.error(f"alpha must be in (0, 1], got {args.dpace_alpha}")


def finalize_train_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Track explicit options, apply defaults, and validate parsed arguments."""
    if args.dsv4_external_arrow and (
        args.target_hidden_state_format != "deepseek_v4_mean_hc_head"
        or args.legacy_data
    ):
        parser.error(
            "--dsv4-external-arrow requires DSV4 DSpark training with Arrow data"
        )
    args._provided_model_config_dests = explicitly_provided_dests(  # noqa: SLF001
        parser, PRETRAINED_MODEL_CONFIG_FLAGS, argv=argv
    )
    defaults = {"block_size", "dflash_decay_gamma", "epochs", "loss_fn", "num_layers"}
    provided_defaults = explicitly_provided_dests(parser, defaults, argv=argv)
    _apply_training_defaults(args, provided_defaults)
    provided = explicitly_provided_dests(parser, DECODER_SHAPING_FLAGS, argv=argv)
    _validate_training_args(parser, args, provided)
    return args


def parse_train_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse training arguments from an explicit list or the process command line."""
    parser = build_train_parser()
    args = parser.parse_args() if argv is None else parser.parse_args(argv)
    return finalize_train_args(parser, args, argv=argv)

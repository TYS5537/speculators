"""Typed training entrypoint; legacy scripts keep their original default policy."""

import argparse
import gc
import json
import logging
from pathlib import Path

import torch

from hs_connectors import HiddenStatesBackend
from speculators.config import SpeculatorModelConfig
from speculators.model import SpeculatorModel
from speculators.models.eagle3.data import shift_batch
from speculators.models.eagle3.rotary_partial import install_partial_neox_rotary
from speculators.models.leagle.config import LEagleSpeculatorConfig
from speculators.models.utils import get_verifier_config
from speculators.proposals import GreedyTokenProposalConfig
from speculators.train.checkpointer import SingleGPUCheckpointer
from speculators.train.config import TrainConfig
from speculators.train.dataloader import create_train_val_loaders
from speculators.train.ddp_options import apply_runtime_ddp_options
from speculators.train.distributed import (
    get_rank,
    is_distributed,
    maybe_destroy_distributed,
    maybe_setup_distributed,
)
from speculators.train.draft_config import (
    DRAFT_ARCH_CONFIGS,
    MROPE_INVERSE_TOLERANCE,
    _maybe_apply_mrope_full_head_hack,
    create_transformer_layer_config,
    load_draft_transformer_layer_config,
)
from speculators.train.leagle_optimizations import (
    GROUP_DEFAULTS,
    apply_runtime_optimization_groups,
)
from speculators.train.legacy_cli import (
    DSPARK_PAPER_BLOCK_SIZE,
    DSPARK_PAPER_EPOCHS,
    DSPARK_PAPER_LOSS_FN,
    DSPARK_PAPER_NUM_LAYERS,
    _apply_training_defaults,
    _checkpoint_freq,
    _validate_training_args,
    build_train_parser,
    finalize_train_args,
    parse_train_args,
)
from speculators.train.logger import (
    log_run_config,
    setup_metric_logger,
    setup_root_logger,
)
from speculators.train.model_config import (
    can_override_pretrained_field,
    resolve_resume_rollout,
    validate_draft_init_args,
    validate_leagle_block_size,
    validate_pretrained_destination,
    validate_step_decoder_training,
)
from speculators.train.model_init import (
    build_draft_model,
)
from speculators.train.model_init import (
    build_from_config_only as _build_from_config_only,
)
from speculators.train.trainer import Trainer, TrainerConfig
from speculators.train.vocab_setup import parse_vocab_mappings
from speculators.utils.loading import is_config_only_dir

__all__ = [
    "DRAFT_ARCH_CONFIGS",
    "DSPARK_PAPER_BLOCK_SIZE",
    "DSPARK_PAPER_EPOCHS",
    "DSPARK_PAPER_LOSS_FN",
    "DSPARK_PAPER_NUM_LAYERS",
    "MROPE_INVERSE_TOLERANCE",
    "_apply_training_defaults",
    "_build_from_config_only",
    "_checkpoint_freq",
    "_maybe_apply_mrope_full_head_hack",
    "_validate_training_args",
    "build_draft_model",
    "build_train_parser",
    "create_transformer_layer_config",
    "finalize_train_args",
    "load_draft_transformer_layer_config",
    "main",
    "parse_train_args",
    "parse_vocab_mappings",
]

logger = logging.getLogger(__name__)


def set_seed(seed: int, deterministic: bool = False):
    """Set random seeds for reproducibility."""
    import random  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # For deterministic behavior (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _pretrained_training_config(
    cfg: TrainConfig,
) -> tuple[SpeculatorModelConfig | None, Path | None]:
    """Select the LEAGLE training checkpoint before dereferencing its initializer."""
    if not cfg.draft.from_pretrained:
        return None, None
    explicit_leagle = (
        cfg.speculator_type == "leagle"
        and cfg.provenance.get("speculator_type", "default") != "default"
    )
    if (
        not cfg.dry_run
        and not cfg.trainer.no_resume_from_checkpoint
        and not cfg.draft.candidate_head_only
        and cfg.speculator_type == "leagle"
    ):
        previous = SingleGPUCheckpointer(cfg.trainer.save_path).prev_path
        if previous is not None:
            metadata = previous / "config.json"
            if explicit_leagle or (
                metadata.is_file()
                and json.loads(metadata.read_text(encoding="utf-8")).get(
                    "speculators_model_type"
                )
                == "leagle"
            ):
                saved = SpeculatorModelConfig.from_pretrained(previous)
                if saved.speculators_model_type != "leagle":
                    raise ValueError(
                        f"Expected a LEAGLE training checkpoint at {previous}"
                    )
                return saved, previous
        elif (
            explicit_leagle
            and cfg.provenance.get("no_resume_from_checkpoint") == "flag"
        ):
            raise ValueError(
                f"No training checkpoint to resume in {cfg.trainer.save_path}"
            )
    return SpeculatorModelConfig.from_pretrained(cfg.draft.from_pretrained), None


def _leagle_checkpoint_steps(
    saved: SpeculatorModelConfig, resume_checkpoint: Path | None
) -> int | None:
    if getattr(saved, "independent_decoders", False):
        return saved.num_step_decoders
    if resume_checkpoint is not None:
        # Older exports could retain the initializer's 7-step proposal even
        # though the resumed run was already training with 15 steps.
        manifest = resume_checkpoint.parent / "run.yaml"
        if manifest.is_file():
            return TrainConfig.resolve(["--config", str(manifest)]).loss.ttt_steps
    proposals = getattr(saved, "speculators_config", None)
    if proposals is not None:
        for method in proposals.proposal_methods:
            if isinstance(method, GreedyTokenProposalConfig):
                return method.speculative_tokens
    return None


def _resolve_checkpoint_recipe(
    cfg: TrainConfig,
    saved: SpeculatorModelConfig | None = None,
    resume_checkpoint: Path | None = None,
) -> TrainConfig:
    """Resolve algorithm-specific defaults after loading a draft checkpoint."""
    if not cfg.provenance:
        return cfg
    if saved is None:
        saved, resume_checkpoint = _pretrained_training_config(cfg)
    if saved is None or not cfg.draft.from_pretrained:
        return cfg
    algorithm = saved.speculators_model_type
    if cfg.speculator_type != algorithm:
        if cfg.provenance.get("speculator_type", "default") != "default":
            raise ValueError(
                f"--speculator-type {cfg.speculator_type} requires a "
                f"{cfg.speculator_type.upper()} checkpoint"
            )
        # An implicit model selection must also inherit its recipe defaults.
        cfg = cfg.with_checkpoint_recipe(algorithm)
    if (
        algorithm == "leagle"
        and not cfg.draft.candidate_head_only
        and (
            resume_checkpoint is not None
            or getattr(saved, "independent_decoders", False)
            or not is_config_only_dir(cfg.draft.from_pretrained)
        )
    ):
        steps = _leagle_checkpoint_steps(saved, resume_checkpoint)
        if (
            steps is not None
            and cfg.provenance.get("ttt_steps", "default") == "default"
        ):
            cfg.loss.ttt_steps = steps
            cfg._provenance["ttt_steps"] = "checkpoint"  # noqa: SLF001
        elif (
            steps is not None
            and steps != cfg.loss.ttt_steps
            and not cfg.trainer.no_resume_from_checkpoint
        ):
            raise ValueError(
                f"Changing LEAGLE --ttt-steps from {steps} to {cfg.loss.ttt_steps} "
                "requires --no-resume-from-checkpoint and a new --save-path."
            )
    return cfg


def _resolve_step_decoders(
    cfg: TrainConfig,
    pretrained: SpeculatorModelConfig | None,
    resume_checkpoint: Path | None,
) -> None:
    """Record the actual architecture in run.yaml before publishing the run."""
    if pretrained is None:
        return
    names = ["independent_decoders", "independent_fusion", "independent_heads"]
    if getattr(pretrained, "independent_decoders", False):
        names += ["candidate_head", "candidate_rerank", "candidate_head_rank"]
    for name in names:
        saved = getattr(pretrained, name, False)
        supplied = (
            cfg.provenance.get(name, "default") != "default"
            if cfg.provenance
            else name in cfg.draft.model_fields_set
        )
        if not supplied:
            if cfg.provenance and saved != getattr(cfg.draft, name):
                cfg._provenance[name] = "checkpoint"  # noqa: SLF001
            setattr(cfg.draft, name, saved)
        elif getattr(cfg.draft, name) != saved and not can_override_pretrained_field(
            name, pretrained, fresh=cfg.trainer.no_resume_from_checkpoint
        ):
            raise ValueError(
                f"--{name.replace('_', '-')} conflicts with the checkpoint"
            )
    if not (cfg.draft.independent_decoders or cfg.draft.leagle_joint_training):
        return
    validate_step_decoder_training(
        cfg.draft,
        cfg.loss,
        saved_steps=pretrained.num_step_decoders,
        allow_growth=cfg.trainer.no_resume_from_checkpoint,
        config_only=resume_checkpoint is None
        and is_config_only_dir(cfg.draft.from_pretrained),
    )


def _resolve_leagle_block_size(
    cfg: TrainConfig,
    pretrained: SpeculatorModelConfig | None,
    checkpoint: Path | None,
) -> None:
    name = "leagle_block_size"
    supplied = (
        cfg.provenance.get(name, "default") != "default"
        if cfg.provenance
        else name in cfg.draft.model_fields_set
    )
    width = cfg.draft.leagle_block_size if supplied else None
    saved = getattr(pretrained, name, None)
    if checkpoint is not None:
        width = resolve_resume_rollout(
            checkpoint,
            "leagle",
            width,
            independent_decoders=cfg.draft.independent_decoders,
            independent_fusion=cfg.draft.independent_fusion,
            independent_heads=cfg.draft.independent_heads,
            candidate_head_rank=cfg.draft.candidate_head_rank,
            leagle_joint_training=cfg.draft.leagle_joint_training,
            num_step_decoders=cfg.loss.ttt_steps
            if cfg.draft.independent_decoders
            else 1,
        )
    elif width is None:
        width = saved or 1
    validate_leagle_block_size(
        width,
        cfg.loss.ttt_steps,
        saved=saved,
        upgrade=cfg.trainer.no_resume_from_checkpoint
        and not cfg.draft.candidate_head_only,
    )
    if width != cfg.draft.leagle_block_size:
        cfg.draft.leagle_block_size = width
        if cfg.provenance:
            cfg._provenance[name] = "checkpoint"  # noqa: SLF001
    if width > 1 and cfg.speculator_type != "leagle":
        cfg.speculator_type = "leagle"
        if cfg.provenance:
            cfg._provenance["speculator_type"] = "checkpoint"  # noqa: SLF001


def _restore_leagle_head(cfg: TrainConfig, checkpoint: Path) -> None:
    """Older run.yaml files omitted the head settings when using dense defaults."""
    saved = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    for name in ("candidate_head", "candidate_rerank", "candidate_head_rank"):
        value = saved.get(name, LEagleSpeculatorConfig.model_fields[name].default)
        if cfg.provenance.get(name, "default") != "default":
            if getattr(cfg.draft, name) != value and (
                name == "candidate_head" or saved.get("candidate_head", False)
            ):
                flag = name.replace("_", "-")
                raise ValueError(
                    f"Cannot resume {checkpoint} with a different --{flag}"
                )
            continue
        setattr(cfg.draft, name, value)
        cfg._provenance[name] = "checkpoint"  # noqa: SLF001


def _resolve_checkpoint_rollout(
    cfg: TrainConfig,
    pretrained: SpeculatorModelConfig | None = None,
    resume_checkpoint: Path | None = None,
) -> None:
    """Resolve proposal conditioning before model construction and run.yaml."""
    algorithm = (
        pretrained.speculators_model_type
        if pretrained is not None
        else cfg.speculator_type
    )
    if algorithm != "leagle":
        return
    checkpoint = None
    if not cfg.dry_run and not cfg.trainer.no_resume_from_checkpoint:
        checkpoint = (
            resume_checkpoint or SingleGPUCheckpointer(cfg.trainer.save_path).prev_path
        )
    if checkpoint is not None and pretrained is None:
        _restore_leagle_head(cfg, checkpoint)
    _resolve_step_decoders(cfg, pretrained, resume_checkpoint)
    _resolve_leagle_block_size(cfg, pretrained, checkpoint)


def main(cfg: TrainConfig):  # noqa: C901
    # Phase-1 adapter: the model layer still consumes a flat vars(args)-shaped
    # dict via **kwargs, so flatten the typed config back into a namespace here.
    # New code should read cfg.<group>.<field> directly and must NOT add new
    # args.* accesses below this line.
    pretrained, resume_checkpoint = _pretrained_training_config(cfg)
    cfg = _resolve_checkpoint_recipe(cfg, pretrained, resume_checkpoint)
    _resolve_checkpoint_rollout(cfg, pretrained, resume_checkpoint)
    init_source = (
        str(resume_checkpoint) if resume_checkpoint else cfg.draft.from_pretrained
    )
    pretrained_leagle = (
        pretrained is not None
        and pretrained.speculators_model_type == "leagle"
        and not is_config_only_dir(init_source)
    )
    if resume_checkpoint is not None and not pretrained_leagle:
        raise ValueError(
            f"Missing draft weights in training checkpoint {resume_checkpoint}"
        )
    if (
        cfg.draft.candidate_head_only
        or (cfg.draft.leagle_joint_training and resume_checkpoint is None)
        or (pretrained_leagle and cfg.trainer.no_resume_from_checkpoint)
    ):
        validate_pretrained_destination(
            cfg.draft.from_pretrained, cfg.trainer.save_path
        )
    # Keep from_pretrained in run.yaml as provenance. Only the loader uses
    # the selected stage checkpoint on a resumed run.
    runtime_args = cfg.flatten()
    runtime_args["from_pretrained"] = init_source
    args = argparse.Namespace(**runtime_args)
    provided = {key for key, source in cfg.provenance.items() if source != "default"}
    vars(args)["_provided_model_config_dests"] = provided
    validate_draft_init_args(argparse.ArgumentParser(), args, provided)

    # Set random seed for reproducibility
    set_seed(args.seed, args.deterministic_cuda)

    # Setup logging
    setup_root_logger()
    setup_metric_logger(
        loggers=args.logger, run_name=args.run_name, output_dir=args.log_dir
    )

    # Setup distributed training
    maybe_setup_distributed()

    # Publish train config to metric backends that support hyperparameter logging
    log_run_config(cfg)

    if args.fsdp_shard and not is_distributed():
        raise ValueError(
            "--fsdp-shard requires launching with torchrun/distributed training; "
            "otherwise parameters are not sharded."
        )

    # Install partial-neox rotary patch if not using full-head hack
    if not args.draft_mrope_full_head_hack:
        install_partial_neox_rotary()
        logger.info(
            "Installed partial-neox rotary patch for HF/vLLM RoPE alignment "
            "(draft_mrope_full_head_hack=False)"
        )
    # Write the reproducibility artifacts (run.yaml + train_command.txt) next to
    # the checkpoints at rank 0 only, so every checkpoint carries the resolved
    # config that produced it.
    if get_rank() == 0:
        cfg.save(args.save_path)

    hidden_states_dtype = getattr(torch, args.hidden_states_dtype)

    if hidden_states_dtype == torch.float16:
        raise NotImplementedError(
            "--hidden-states-dtype=float16 is not supported. "
            "float16 with torch.autocast requires gradient scaling (GradScaler) to "
            "prevent gradient underflow, which is not implemented. "
            "Use bfloat16 instead, which provides the same memory savings with "
            "better numerical stability and no gradient scaling required."
        )

    if (
        resume_checkpoint is not None
        or cfg.draft.candidate_head_only
        or (
            pretrained_leagle
            and all(
                value is None
                for value in (
                    cfg.draft.draft_vocab_size,
                    cfg.draft.token_freq_path,
                    cfg.draft.d2t_path,
                    cfg.draft.t2d_path,
                )
            )
        )
    ):
        # The trained output rows already have a stored mapping to verifier tokens.
        d2t, t2d, draft_vocab_size = None, None, None
    else:
        d2t, t2d, draft_vocab_size = parse_vocab_mappings(args)

    target_config = get_verifier_config(
        args.verifier_name_or_path, trust_remote_code=args.trust_remote_code
    )
    target_is_dsv4 = getattr(target_config, "model_type", None) == "deepseek_v4"
    use_dsv4_format = args.target_hidden_state_format == "deepseek_v4_mean_hc_head"
    if getattr(args, "dsv4_external_arrow", False) and not use_dsv4_format:
        raise ValueError("--dsv4-external-arrow is only supported for DSV4 training")
    if target_is_dsv4 != use_dsv4_format:
        raise ValueError(
            "DSV4 targets require --target-hidden-state-format "
            "deepseek_v4_mean_hc_head; "
            "other targets must use standard."
        )
    if use_dsv4_format:
        from speculators_dsv4.training import prepare_training  # noqa: PLC0415
        from speculators_dsv4.training_contract import (  # noqa: PLC0415
            distributed_validation,
        )

        distributed_validation(
            lambda: prepare_training(
                args,
                rank=get_rank(),
                world_size=torch.distributed.get_world_size()
                if is_distributed()
                else 1,
            ),
            torch.distributed if is_distributed() else None,
        )

    registry = SpeculatorModel.registry
    if registry is None or args.speculator_type not in registry:
        available = list(registry.keys()) if registry else []
        raise ValueError(
            f"Unknown speculator type: {args.speculator_type}. Available: {available}"
        )

    model_class = registry[args.speculator_type]

    draft_model = build_draft_model(
        args, model_class, t2d, d2t, draft_vocab_size, pretrained_config=pretrained
    )

    # Use the loaded class for preprocessing and trainer policy.
    model_class = type(draft_model)
    args.speculator_type = draft_model.config.speculators_model_type
    if isinstance(draft_model.config, LEagleSpeculatorConfig):
        logger.info(
            "Training %s | TTT=%d | decoder stacks=%d",
            draft_model.config.draft_variant,
            args.ttt_steps,
            draft_model.config.num_step_decoders,
        )
    architecture_updated = apply_runtime_optimization_groups(cfg, args, draft_model)
    ddp_updated = apply_runtime_ddp_options(cfg, args, distributed=is_distributed())
    if (
        architecture_updated
        or ddp_updated
        or any(getattr(args, name) is not None for name in GROUP_DEFAULTS)
    ):
        if get_rank() == 0:
            cfg.save(args.save_path)
        logger.info(
            "Optimization groups | safe=%s, numerical=%s. "
            "Effective member settings are recorded in run.yaml.",
            args.leagle_safe_optimizations,
            args.leagle_numerical_optimizations,
        )

    if (
        use_dsv4_format
        and draft_model.config.target_hidden_state_format
        != args.target_hidden_state_format
    ):
        raise ValueError("Restored draft has an incompatible target HS format.")

    # Get target layer IDs from the model (resolved at model level)
    num_target_layers = len(draft_model.target_layer_ids)  # type: ignore[arg-type]

    # Dry-run: persist an initialized checkpoint and exit before training so the
    # config/weights can be validated (e.g. in vLLM). The saved checkpoint can be
    # fed straight back via --from-pretrained to start training.
    if args.dry_run:
        # Save in hidden_states_dtype (bf16) for compact checkpoints.
        draft_model.to(hidden_states_dtype)
        if get_rank() == 0:
            logger.info(
                "[dry-run] Saving initialized checkpoint (%s) to '%s'",
                hidden_states_dtype,
                args.save_path,
            )
            draft_model.save_pretrained(args.save_path)
            logger.info(
                "[dry-run] Done. Validate this checkpoint, then train with "
                "'--from-pretrained %s'.",
                args.save_path,
            )
        maybe_destroy_distributed()
        return

    hidden_size = draft_model.config.transformer_layer_config.hidden_size

    # Setup dataloaders
    preprocess = shift_batch if args.speculator_type == "leagle" else None

    backend_registry = HiddenStatesBackend.registry
    backend_cls = backend_registry[args.hidden_states_backend]
    # from_train_args is the live runtime consumer of the backend's (mirrored)
    # train-args, read off the flattened namespace. hs_connectors stays
    # argparse-based and standalone so vLLM can use it without speculators; that
    # is why the backend's train-args are mirrored into the pydantic schema rather
    # than the plugin depending on pydantic. test_backend_reconciliation.py keeps
    # the mirror complete so nothing read here was dropped during resolution.
    transfer = backend_cls.from_train_args(args, args.data_path)

    train_loader, val_loader = create_train_val_loaders(
        data_path=args.data_path,
        total_seq_len=args.total_seq_len,
        hidden_states_dtype=hidden_states_dtype,
        noise_std=args.noise_std,
        legacy_data=args.legacy_data,
        pretokenized_text_only=args.dsv4_external_arrow,
        transfer=transfer,
        vllm_endpoint=args.vllm_endpoint,
        on_missing=args.on_missing,
        on_generate=args.on_generate,
        verifier_name_or_path=args.verifier_name_or_path,
        request_timeout=args.request_timeout,
        max_retries=args.max_retries,
        generation_validation_retries=(
            args.generation_validation_retries
            if args.training_recipe == "upstream"
            else None
        ),
        max_consecutive_generation_failures=args.max_consecutive_generation_failures,
        hidden_size=hidden_size,
        num_target_layers=num_target_layers,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        preprocess=preprocess,
        max_samples=cfg.data.max_samples,
        train_data_ratio=args.train_data_ratio,
    )

    # Get trainer kwargs from model class
    train_call_kwargs, val_call_kwargs = model_class.get_trainer_kwargs(**vars(args))

    trainer_config = TrainerConfig(
        num_epochs=args.epochs,
        save_path=args.save_path,
        lr=args.lr,
        resume_from_checkpoint=not args.no_resume_from_checkpoint,
        train_call_kwargs=train_call_kwargs,
        val_call_kwargs=val_call_kwargs,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        max_grad_norm=args.max_grad_norm,
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        muon_weight_decay=args.muon_weight_decay,
        muon_ns_steps=args.muon_ns_steps,
        muon_adjust_lr_fn=args.muon_adjust_lr_fn,
        scheduler_type=args.scheduler_type,
        scheduler_warmup_steps=args.scheduler_warmup_steps,
        scheduler_warmup_ratio=args.scheduler_warmup_ratio,
        scheduler_total_steps=args.scheduler_total_steps,
        scheduler_num_cosine_cycles=args.scheduler_num_cosine_cycles,
        checkpoint_freq=args.checkpoint_freq,
        save_best=args.save_best,
        hidden_states_dtype=hidden_states_dtype,
        log_freq=args.log_freq,
        profile_freq=args.profile_freq,
        fsdp_shard=args.fsdp_shard,
        leagle_fsdp_keep_forward_params=args.leagle_fsdp_keep_forward_params,
        leagle_share_output_head=args.leagle_share_output_head,
        leagle_ddp_gradient_as_bucket_view=args.leagle_ddp_gradient_as_bucket_view,
        leagle_ddp_batched_grad_copy=args.leagle_ddp_batched_grad_copy,
        leagle_ddp_bucket_cap_mb=args.leagle_ddp_bucket_cap_mb,
        gradient_checkpointing=args.gradient_checkpointing,
        activation_checkpointing=args.activation_checkpointing,
        activation_checkpoint_layers=args.activation_checkpoint_layers,
        training_recipe=args.training_recipe,
        muon_parameter_policy=args.muon_parameter_policy,
        max_steps=args.max_steps,
    )
    trainer = Trainer(draft_model, trainer_config, train_loader, val_loader)

    # Run training
    trainer.run_training()

    # Cleanup
    del trainer, draft_model
    gc.collect()
    acc = torch.accelerator.current_accelerator(check_available=True)
    if acc is not None:
        torch.get_device_module(acc.type).empty_cache()
    maybe_destroy_distributed()

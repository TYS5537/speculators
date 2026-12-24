import json
import logging
import math
import time
import warnings
from itertools import islice
from pathlib import Path
from typing import Literal, NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_model_state_dict,
)
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import TqdmExperimentalWarning
from tqdm.rich import tqdm
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from speculators.model import SpeculatorModel
from speculators.models.sparse_teacher import SparseTeacher
from speculators.train.checkpointer import (
    BaseCheckpointer,
    DistributedCheckpointer,
    SingleGPUCheckpointer,
    _rank0_only,
)
from speculators.train.ddp_options import resolve_ddp_options, validate_ddp_options
from speculators.train.distributed import (
    apply_fully_sharded,
    get_local_rank,
    get_rank,
    is_distributed,
)
from speculators.train.graceful_shutdown import (
    TrainingInterruptedError,
    with_graceful_shutdown,
)
from speculators.train.model_config import resolve_resume_rollout
from speculators.train.optimizers import build_optimizers
from speculators.train.recovery import BatchRecoveryCoordinator
from speculators.train.rng import capture_rng_states, restore_rng_states
from speculators.train.utils import normalize_counted_metrics

root_logger = logging.getLogger("speculators")
metric_logger = logging.getLogger("speculators.metrics")


def _all_reduce_metrics(metrics: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Sum *metrics* across ranks with a single collective.

    Used by both the training and validation metric reductions. Values are
    returned as float tensors in the same key order.
    """
    if not metrics:
        return {}
    keys = list(metrics)
    stacked = torch.stack([metrics[k].float().reshape(()) for k in keys])
    dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
    return dict(zip(keys, stacked, strict=True))


def _metrics_to_host(
    metrics: dict[str, torch.Tensor],
) -> dict[str, float | int | bool]:
    """Read scalar metrics with one host transfer per device/dtype group.

    Keep integer counts and floating-point precision intact instead of promoting
    mixed metrics into one dtype. Validation still accumulates Python values in
    the original batch order, rather than summing batches on the accelerator.
    """
    groups = {}
    for key, value in metrics.items():
        group = groups.setdefault((value.device, value.dtype), [])
        group.append((key, value.detach().reshape(())))
    result = {}
    for group in groups.values():
        keys, values = zip(*group, strict=True)
        result.update(zip(keys, torch.stack(values).cpu().tolist(), strict=True))
    return {key: result[key] for key in metrics}


def _synchronize_device() -> None:
    """Best-effort device sync for step profiling (CUDA or NPU).

    Never raises: profiling must not abort training if the device sync path is
    missing or broken on a given accelerator backend.
    """
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        return


class _StepTimer:
    # Each mark()/now() forces a device synchronize to capture true accelerator
    # time. This serialises the device pipeline, so profiled steps are slower;
    # enable them independently of metric logging, on sampled steps only.
    _PROFILE_MARKS = ("fetch", "fwd", "bwd", "opt")

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._marks: dict[str, float] = {}

    def reset(self, enabled: bool) -> None:
        self.enabled = enabled
        self._marks.clear()

    def mark(self, name: str) -> None:
        if not self.enabled:
            return
        _synchronize_device()
        self._marks[name] = time.perf_counter()

    def mark_value(self, name: str, value: float) -> None:
        if self.enabled:
            self._marks[name] = value

    def now(self) -> float | None:
        if not self.enabled:
            return None
        _synchronize_device()
        return time.perf_counter()

    def batches(self, iterator, enabled):
        """Time only the next batch wait, excluding logging/checkpoint overhead."""
        iterator = iter(iterator)
        while True:
            self.reset(enabled())
            self.mark("start")
            try:
                batch = next(iterator)
            except StopIteration:
                return
            if self.enabled:
                self.mark_value("queue_ready", time.perf_counter())
            yield batch

    def profile(self, num_tokens: int) -> dict[str, float] | None:
        if not self.enabled:
            return None
        m = self._marks
        if any(name not in m for name in self._PROFILE_MARKS):
            return None
        has_start = "start" in m
        fwd_ms = (m["fwd"] - m["fetch"]) * 1000
        bwd_ms = (m["bwd"] - m["fwd"]) * 1000
        opt_ms = (m["opt"] - m["bwd"]) * 1000
        fetch_ms = (m["fetch"] - m["start"]) * 1000 if has_start else 0.0
        step_ms = (m["opt"] - m["start"]) * 1000 if has_start else 0.0
        tokens_per_s = num_tokens / (step_ms / 1000) if step_ms > 0 else 0.0
        fetch_frac = fetch_ms / step_ms if step_ms > 0 else 0.0
        result = {
            "fetch_ms": fetch_ms,
            "fwd_ms": fwd_ms,
            "bwd_ms": bwd_ms,
            "opt_ms": opt_ms,
            "step_ms": step_ms,
            "tokens_per_s": tokens_per_s,
            "fetch_frac": fetch_frac,
        }
        for key, start, end in (
            ("queue_wait_ms", "start", "queue_ready"),
            ("recovery_ms", "queue_ready", "recovery"),
            ("h2d_ms", "recovery", "fetch"),
            ("model_fwd_ms", "fetch", "model"),
            ("supervision_ms", "model", "fwd"),
        ):
            if start in m and end in m:
                result[key] = (m[end] - m[start]) * 1000
        return result

    @staticmethod
    def rank_summary(profile, device):
        """One sampled collective; keep local values and add rank tail statistics."""
        keys = [key for key in profile if key.endswith("_ms")]
        values = torch.tensor(
            [profile[key] for key in keys], device=device, dtype=torch.float32
        )
        gathered = [torch.empty_like(values) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, values)
        samples = torch.stack(gathered).float().cpu()
        quantiles = torch.quantile(samples, torch.tensor([0.5, 0.95, 1.0]), dim=0)
        result = dict(profile)
        for index, key in enumerate(keys):
            for row, label in enumerate(("p50", "p95", "max")):
                result[f"{key}_rank_{label}"] = quantiles[row, index].item()
        return result


warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)
MIN_STEP_PCT = 0.25
_VAL_SYNC_INTERVAL = 50


class TrainerConfig(NamedTuple):
    lr: float
    num_epochs: int
    save_path: str
    resume_from_checkpoint: bool = False
    train_call_kwargs: dict | None = None
    val_call_kwargs: dict | None = None
    optimizer: Literal["adamw", "muon"] = "adamw"
    weight_decay: float = 0.01
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.1
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: str = "match_rms_adamw"
    scheduler_type: Literal["linear", "cosine", "none"] = "linear"
    scheduler_warmup_steps: int | None = None
    scheduler_warmup_ratio: float | None = None
    scheduler_total_steps: int | None = None
    scheduler_num_cosine_cycles: float = 0.5
    checkpoint_freq: float = 1
    save_best: bool = False
    hidden_states_dtype: torch.dtype = torch.bfloat16
    log_freq: int = 1
    fsdp_shard: bool = False
    activation_checkpointing: bool = False
    gradient_checkpointing: bool = False
    max_steps: int | None = None
    training_recipe: Literal["legacy", "upstream"] = "legacy"
    muon_parameter_policy: Literal["legacy", "upstream"] | None = None
    profile_freq: int = 0
    activation_checkpoint_layers: list[int] | None = None
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    max_grad_norm: float = 1.0
    leagle_fsdp_keep_forward_params: bool = False
    leagle_share_output_head: bool = False
    leagle_ddp_gradient_as_bucket_view: bool = False
    leagle_ddp_batched_grad_copy: bool = False
    leagle_ddp_bucket_cap_mb: int | None = None


def _resolve_scheduler_steps(
    config: TrainerConfig,
    train_loader_len: int,
) -> tuple[int, int]:
    """Resolve ``(warmup_steps, total_steps)`` for the LR scheduler.

    Explicit ``scheduler_warmup_steps`` wins; otherwise ``scheduler_warmup_ratio``
    (a fraction of total steps, validated to ``[0, 1]``) is used; otherwise the
    default of 1% of the resolved total steps. ``scheduler_total_steps`` defaults
    to ``num_epochs * train_loader_len``.
    """
    default_total_steps = config.num_epochs * train_loader_len
    if config.max_steps is not None:
        if config.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        default_total_steps = min(default_total_steps, config.max_steps)
    scheduler_total_steps = (
        config.scheduler_total_steps
        if config.scheduler_total_steps is not None
        else default_total_steps
    )

    if config.scheduler_warmup_steps is not None:
        scheduler_warmup_steps = config.scheduler_warmup_steps
        if config.scheduler_warmup_ratio is not None:
            warnings.warn(
                "Both scheduler_warmup_steps and scheduler_warmup_ratio are set; "
                "using scheduler_warmup_steps.",
                stacklevel=2,
            )
    elif config.scheduler_warmup_ratio is not None:
        if not 0 <= config.scheduler_warmup_ratio <= 1:
            raise ValueError("scheduler_warmup_ratio must be between 0 and 1.")
        scheduler_warmup_steps = int(
            scheduler_total_steps * config.scheduler_warmup_ratio
        )
    else:
        scheduler_warmup_steps = scheduler_total_steps // 100

    return scheduler_warmup_steps, scheduler_total_steps


class Trainer:
    def __init__(
        self,
        model: SpeculatorModel,
        config: TrainerConfig,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ):
        self.model = model
        self.leagle_joint_training = (
            getattr(model, "leagle_joint_training", False) is True
        )
        self.config = config
        if config.profile_freq < 0:
            raise ValueError("profile_freq must be nonnegative (0 disables profiling)")
        self.local_rank = get_local_rank()
        self.rank = get_rank()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.is_distributed = is_distributed()
        self.resume_from_checkpoint = config.resume_from_checkpoint
        acc = torch.accelerator.current_accelerator()
        self.device_type = acc.type if acc is not None else "cuda"
        checkpointer_class: type[BaseCheckpointer] = (
            DistributedCheckpointer
            if self.is_distributed and config.fsdp_shard
            else SingleGPUCheckpointer
        )
        self.checkpointer: BaseCheckpointer = checkpointer_class(self.config.save_path)

        self.validate_training_identity()
        self.setup_trainer()
        self.setup_model()
        self.setup_optimizer()
        self._init_loss_curricula()

    def validate_training_identity(self) -> None:
        """Check checkpoint semantics before restoring the model or optimizer."""
        model_config = getattr(self.model, "config", None)
        dsv4 = (
            getattr(model_config, "target_hidden_state_format", None)
            == "deepseek_v4_mean_hc_head"
        )
        algorithm = getattr(model_config, "speculators_model_type", None)
        check_rollout = self.resume_from_checkpoint and algorithm in {
            "leagle",
            "dspark",
        }
        if not (dsv4 or check_rollout):
            return
        from speculators_dsv4.training_contract import (  # noqa: PLC0415
            distributed_validation,
            validate_resume_contract,
        )

        checkpoint_path = (
            self.checkpointer.prev_path if self.resume_from_checkpoint else None
        )

        def validate():
            if dsv4:
                validate_resume_contract(model_config.to_dict(), checkpoint_path)
            if check_rollout and checkpoint_path is not None:
                resolve_resume_rollout(
                    checkpoint_path,
                    algorithm,
                    getattr(model_config, "leagle_block_size", None),
                    independent_decoders=getattr(
                        model_config, "independent_decoders", False
                    ),
                    independent_fusion=getattr(
                        model_config, "independent_fusion", False
                    ),
                    independent_heads=getattr(model_config, "independent_heads", False),
                    candidate_head_rank=getattr(
                        model_config, "candidate_head_rank", None
                    ),
                    leagle_joint_training=self.leagle_joint_training,
                    num_step_decoders=getattr(model_config, "num_step_decoders", 1),
                )

        distributed_validation(validate, dist if self.is_distributed else None)

    def _init_loss_curricula(self) -> None:
        """Pull trainer-owned curricula out of the model call kwargs."""
        kwargs = self.config.train_call_kwargs
        self._ssal_curriculum = False
        self._ssal_curriculum_start = 0.1
        self._ssal_curriculum_end = 0.6
        self._curriculum_total_steps: int | None = None
        if kwargs and kwargs.pop("ssal_curriculum", False):
            self._ssal_curriculum = True
            self._ssal_curriculum_start = float(
                kwargs.pop("ssal_curriculum_start", 0.1)
            )
            self._ssal_curriculum_end = float(kwargs.pop("ssal_curriculum_end", 0.6))

    def _curriculum_decay_weight(self, start: float, end: float) -> float:
        """Return a 1-to-0 linear weight over a training-progress interval."""
        if self._curriculum_total_steps is None or self._curriculum_total_steps <= 0:
            raise RuntimeError("curriculum total steps must be initialized")
        progress = self.global_step / self._curriculum_total_steps
        if progress <= start:
            return 1.0
        if progress >= end:
            return 0.0
        return 1.0 - (progress - start) / (end - start)

    def _training_state_path(self, epoch: int | str) -> Path:
        return self.checkpointer.path / str(epoch) / "training_state.json"

    @_rank0_only
    def _save_training_state(
        self, epoch: int | str, local_step: int, rng_states: dict | None = None
    ) -> None:
        if self.is_distributed and dist.get_rank() != 0:
            return
        state = (
            dict(self._checkpoint_position)
            if epoch == "interrupted"
            else {
                "epoch": epoch,
                "local_step": local_step,
                "epoch_complete": local_step == 0,
                "epoch_finalized": False,
            }
        )
        state["global_step"] = self.global_step
        state["rng_states"] = rng_states
        if getattr(self, "leagle_joint_training", False):
            state["leagle_joint_training"] = True
        p = self._training_state_path(epoch)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(state))

    def _load_training_state(self) -> dict:
        p = self.checkpointer.prev_path / "training_state.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError as e:
                root_logger.warning(f"Failed to decode training state {p}: {e}")
            except (FileNotFoundError, PermissionError, OSError) as e:
                root_logger.warning(f"Failed to read training state {p}: {e}")
        return {}

    def setup_trainer(self):
        self._resume_validation_epoch = None
        self._pending_rng_states = None
        self._rng_restore_pending = False
        self._resume_rng_after_loader = False
        if self.checkpointer.previous_epoch != -1:
            root_logger.info(f"Found checkpoint at {self.checkpointer.prev_path}.")
            self.current_epoch = self.checkpointer.previous_epoch + 1
            if self.resume_from_checkpoint:
                # Check if this was a mid-epoch checkpoint — if so, resume
                # from within that epoch rather than jumping to the next one.
                state = self._load_training_state()
                self._restore_training_progress(state)
            else:
                root_logger.warning(
                    "`resume_from_checkpoint` is False, starting "
                    "training from scratch. This will overwrite the "
                    f"existing checkpoints in {self.checkpointer.path}."
                )
                self.current_epoch = 0
                self._resume_local_step = 0
                self._resume_global_step = 0
        else:
            root_logger.info(
                "No previous training checkpoint found in "
                f"'{self.checkpointer.path}'. Starting fresh training run."
            )
            self.current_epoch = 0
            self._resume_local_step = 0
            self._resume_global_step = 0
        self.global_step = self._resume_global_step
        self._checkpoint_position = {
            "epoch": self.current_epoch,
            "local_step": self._resume_local_step,
            "epoch_complete": self._resume_validation_epoch is not None,
            "epoch_finalized": False,
        }
        self.best_val_loss = float("inf")

        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            saved = self.checkpointer.load_best_val_loss()
            if saved is not None:
                self.best_val_loss = saved
                root_logger.info(
                    f"Restored best_val_loss={self.best_val_loss:.6f} from checkpoint"
                )

    def _restore_training_progress(self, state: dict):
        self._pending_rng_states = state.get("rng_states")
        self._rng_restore_pending = True
        self._resume_local_step = 0
        self._resume_global_step = state.get("global_step", 0)
        if state and state.get("epoch") == self.checkpointer.previous_epoch:
            training_complete = state.get(
                "epoch_complete", state.get("local_step", 0) == 0
            )
            # Legacy checkpoints without a phase flag retain their original
            # end-of-epoch semantics. New snapshots cannot skip pending validation.
            if training_complete and state.get("epoch_finalized") is False:
                self.current_epoch = state["epoch"]
                self._resume_validation_epoch = self.current_epoch
            elif not training_complete:
                self.current_epoch = state["epoch"]
                self._resume_local_step = state["local_step"]
                self._resume_rng_after_loader = self._resume_local_step > 0
        root_logger.info(
            "Resuming epoch=%d local_step=%d global_step=%d validation_only=%s",
            self.current_epoch,
            self._resume_local_step,
            self._resume_global_step,
            self._resume_validation_epoch is not None,
        )

    def _restore_pending_rng(self):
        if getattr(self, "_rng_restore_pending", False):
            restore_rng_states(self._pending_rng_states, self.device_type)
            self._rng_restore_pending = False

    def _checkpoint_rng_states(self, epoch: int | str, local_step: int):
        if getattr(self, "_rng_restore_pending", False):
            return self._pending_rng_states
        position = getattr(self, "_checkpoint_position", {})
        pending_validation = (
            position.get("epoch_complete", False)
            and not position.get("epoch_finalized", False)
            if epoch == "interrupted"
            else local_step == 0
        )
        pre_validation = getattr(self, "_validation_rng_states", None)
        if pending_validation and pre_validation is not None:
            return pre_validation
        return capture_rng_states(self.device_type)

    def _setup_activation_checkpointing(self):
        layers = self.config.activation_checkpoint_layers
        if layers is not None and not (
            self.config.activation_checkpointing or self.config.gradient_checkpointing
        ):
            raise ValueError("activation_checkpoint_layers requires checkpointing")

        if (
            self.config.gradient_checkpointing
            and not self.config.activation_checkpointing
            and not hasattr(self.model, "set_activation_checkpointing")
        ):
            if layers is not None:
                raise ValueError("Selective checkpointing requires the dense backbone")
            if not self.model.supports_gradient_checkpointing:
                raise ValueError(
                    f"{type(self.model).__name__} does not support "
                    "gradient checkpointing"
                )
            self.model.gradient_checkpointing_enable()
        elif self.config.activation_checkpointing or self.config.gradient_checkpointing:
            enable_checkpointing = getattr(
                self.model, "set_activation_checkpointing", None
            )
            if not callable(enable_checkpointing):
                raise ValueError(
                    "--activation-checkpointing requires a model with "
                    "set_activation_checkpointing support."
                )
            if layers is None:
                enable_checkpointing(True)
            else:
                enable_checkpointing(True, layer_ids=layers)
            root_logger.info(
                "Activation checkpointing enabled for draft decoder layers only "
                "(non-reentrant); heads and loss are unchanged."
            )

    def setup_model(self):
        SpeculatorModel.verify_training_compatible(self.model)
        self._setup_activation_checkpointing()
        validate_ddp_options(self.config)

        load_checkpoint = (
            self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1
        )

        if self.config.leagle_fsdp_keep_forward_params and not self.config.fsdp_shard:
            raise ValueError("LEAGLE parameter retention requires FSDP")
        if (
            self.config.leagle_fsdp_keep_forward_params
            or self.config.leagle_share_output_head
            or self.config.leagle_ddp_gradient_as_bucket_view
            or self.config.leagle_ddp_batched_grad_copy
            or self.config.leagle_ddp_bucket_cap_mb is not None
        ) and self.model.config.speculators_model_type != "leagle":
            raise ValueError("LEAGLE runtime optimizations require a LEAGLE model")
        reference = (
            self.model.share_output_head()
            if self.config.leagle_share_output_head
            else None
        )

        if not self.is_distributed:
            self.model.to(self.local_rank)  # type: ignore[arg-type]
            if load_checkpoint:
                self.checkpointer.load_model_state_dict(self.model)
        elif self.config.fsdp_shard:
            self._setup_model_fsdp(load_checkpoint)
        else:
            self._setup_model_ddp(load_checkpoint)
        if reference is not None:
            raw_model = getattr(self.model, "module", self.model)
            raw_model.validate_shared_output_head(reference)

    def _setup_model_fsdp(self, load_checkpoint: bool):
        # Capture full state dict on rank 0 before FSDP sharding
        full_state_dict = {}
        if not load_checkpoint and dist.get_rank() == 0:
            full_state_dict = self.model.state_dict()

        options = (
            {"keep_forward_params": True}
            if self.config.leagle_fsdp_keep_forward_params
            else {}
        )
        apply_fully_sharded(
            self.model, param_dtype=self.config.hidden_states_dtype, **options
        )

        if load_checkpoint:
            self.checkpointer.load_model_state_dict(self.model)
        else:
            # Broadcast full state dict from rank 0 to all ranks
            set_model_state_dict(
                self.model,
                full_state_dict,
                options=StateDictOptions(
                    full_state_dict=True,
                    broadcast_from_rank0=True,
                    strict=False,
                ),
            )
            del full_state_dict
            dist.barrier()

    def _setup_model_ddp(self, load_checkpoint: bool):
        self.model.to(self.local_rank)  # type: ignore[arg-type]

        if load_checkpoint:
            from speculators_dsv4.training_contract import (  # noqa: PLC0415
                distributed_validation,
            )

            def restore():
                if dist.get_rank() == 0:
                    self.checkpointer.load_model_state_dict(self.model)

            distributed_validation(restore, dist)
        else:
            # Fresh init: broadcast rank 0's random initialization to all ranks
            for param in self.model.parameters():
                dist.broadcast(param.data, src=0)
            dist.barrier()

        # DDP constructor broadcasts rank 0's params to all ranks
        options, updates = resolve_ddp_options(
            self.config, constructor=DistributedDataParallel
        )
        if updates:
            self.config = self.config._replace(**updates)
        if options:
            root_logger.info("LEAGLE DDP constructor options: %s", options)
        self.model = DistributedDataParallel(self.model, **options)  # type: ignore[assignment]

    def setup_optimizer(self):
        # Setup optimizer(s). The "muon" option returns two optimizers (Muon for the
        # 2D weight matrices, AdamW for everything else); "adamw" returns a single one.
        self.optimizers = build_optimizers(self.model, self.config)
        last_epoch = -1
        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            self.checkpointer.load_optimizer_state_dict(self.model, self.optimizers)
            last_epoch = self.checkpointer.previous_epoch

        # Setup scheduler(s) — one per optimizer so each optimizer's base LR (e.g.
        # Muon's higher LR vs AdamW's) is warmed up / decayed independently.
        if self.config.scheduler_type == "none":
            self.schedulers: list[torch.optim.lr_scheduler.LRScheduler] = []
            return

        scheduler_warmup_steps, scheduler_total_steps = _resolve_scheduler_steps(
            self.config, len(self.train_loader)
        )

        def make_scheduler(opt: torch.optim.Optimizer):
            if self.config.scheduler_type == "linear":
                return get_linear_schedule_with_warmup(
                    opt,
                    num_warmup_steps=scheduler_warmup_steps,
                    num_training_steps=scheduler_total_steps,
                    last_epoch=last_epoch,
                )
            return get_cosine_schedule_with_warmup(
                opt,
                num_warmup_steps=scheduler_warmup_steps,
                num_training_steps=scheduler_total_steps,
                num_cycles=self.config.scheduler_num_cosine_cycles,
                last_epoch=last_epoch,
            )

        self.schedulers = [make_scheduler(opt) for opt in self.optimizers]

        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            self.checkpointer.load_scheduler_state_dict(self.schedulers)

    def _optimizers_zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad()

    def _optimizers_step(self):
        for opt in self.optimizers:
            opt.step()

    def _schedulers_step(self):
        for scheduler in self.schedulers:
            scheduler.step()

    def _clip_gradients(self):
        model = getattr(self.model, "module", self.model)
        groups = getattr(model, "gradient_clip_groups", None)
        for parameters in groups() if groups is not None else [self.model.parameters()]:
            torch.nn.utils.clip_grad_norm_(parameters, self.config.max_grad_norm)

    def _supervision_status(
        self, batch: dict, metrics: dict, device: torch.device
    ) -> tuple[bool, int]:
        """Return local supervision and the globally active rank count.

        DSpark reports the post-alignment count: a nonempty input mask can
        still produce no trainable anchor slots. Older models fall back to their
        input mask, or retain the historical behavior when no mask is available.
        """
        count = metrics.get("supervision_total")
        if count is None:
            mask = batch.get("loss_mask")
            count = mask.sum() if mask is not None else 1
        local_active = (torch.as_tensor(count, device=device).sum() > 0).float()
        if not self.is_distributed:
            active = local_active.item()
            return bool(active), int(active)
        active_ranks = local_active.clone()
        dist.all_reduce(active_ranks, op=dist.ReduceOp.SUM)
        # Read both values together, without a host round trip before all_reduce.
        local, total = torch.stack((local_active, active_ranks)).cpu().tolist()
        return bool(local), int(total)

    @staticmethod
    def _mask_unsupervised_metrics(metrics: dict, local_active: bool) -> dict:
        if local_active:
            return metrics
        # In particular, do not count an empty rank as a zero-valued loss batch.
        return {key: torch.zeros_like(value) for key, value in metrics.items()}

    def _prepare_supervised_loss(
        self, loss: torch.Tensor, metrics: dict, batch: dict
    ) -> tuple[torch.Tensor, dict, int]:
        local_active, active_ranks = self._supervision_status(
            batch, metrics, loss.device
        )
        world_size = dist.get_world_size() if self.is_distributed else 1
        metrics = self._mask_unsupervised_metrics(metrics, local_active)
        if not local_active:
            loss = loss * 0.0
        elif active_ranks < world_size:
            # DDP/FSDP averages gradients across all ranks. Preserve the existing
            # per-rank mean over only ranks with supervision.
            loss = loss * (world_size / active_ranks)
        return loss, metrics, active_ranks

    def _prepare_resume_skip(self, epoch: int) -> int:
        """Prepare fast-skip state for mid-epoch resume and return skipped steps."""
        skip_steps = 0
        if epoch == getattr(self, "current_epoch", epoch):
            skip_steps = getattr(self, "_resume_local_step", 0)
            # Only skip once — clear after use.
            self._resume_local_step = 0

        # Fast-skip: offset the sampler's pre-generated batch list so we never
        # call __getitem__ (and thus never call vLLM) for skipped batches.
        sampler = self.train_loader.batch_sampler
        set_start_batch = getattr(sampler, "set_start_batch", None)
        has_fast_skip_api = callable(set_start_batch)
        self._fallback_skip_steps = skip_steps if not has_fast_skip_api else 0
        if skip_steps > 0 and has_fast_skip_api:
            set_start_batch(epoch, skip_steps)
            root_logger.info(
                f"Fast-skipping {skip_steps} batches via sampler offset "
                f"(no vLLM calls for skipped batches). "
                f"epoch={epoch}, global_step={self.global_step}."
            )
        elif skip_steps > 0:
            root_logger.warning(
                "Sampler lacks fast-skip API; resume will read and discard "
                f"{skip_steps} batches without training on them."
            )
        return skip_steps

    def _resume_aware_iterator(self):
        if self._max_steps_reached():
            return iter(())
        # Iterator construction and skipped data reads can consume random numbers.
        # Restore after those resume-only operations, before the first live batch.
        iterator = iter(self.train_loader)
        for _ in islice(iterator, self._fallback_skip_steps):
            pass
        self._restore_pending_rng()
        return iterator

    def _log_training_step(self, epoch, metrics, active_ranks, current_lrs, profile):
        if self.global_step % self.config.log_freq == 0:
            if self.is_distributed:
                metrics = _all_reduce_metrics(metrics)
            metrics = normalize_counted_metrics(_metrics_to_host(metrics), active_ranks)
            lr_info = (
                current_lrs
                if len(current_lrs) > 1
                else next(iter(current_lrs.values()))
            )
            event = {
                "train": metrics,
                "epoch": epoch,
                "lr": lr_info,
                "global_step": self.global_step,
            }
            if profile is not None:
                event["profile"] = profile
            metric_logger.info(event, extra={"step": self.global_step})
        elif profile is not None:
            metric_logger.info(
                {"profile": profile, "epoch": epoch, "global_step": self.global_step},
                extra={"step": self.global_step},
            )

    def _training_call_kwargs(self):
        call_kwargs = dict(self.config.train_call_kwargs or {})
        if "collect_metrics" in call_kwargs:
            call_kwargs["collect_metrics"] = bool(
                call_kwargs["collect_metrics"]
                and self.global_step % self.config.log_freq == 0
            )
        return call_kwargs

    def _add_error_record_metrics(self, metrics, error_records, device):
        if self.global_step % self.config.log_freq != 0:
            return
        metrics["error_records_sum"] = torch.tensor(
            error_records, dtype=torch.float32, device=device
        )
        metrics["error_records_total"] = torch.tensor(
            1.0 if self.rank == 0 else 0.0, device=device
        )

    def train_epoch(self, epoch: int):
        self.model.train()
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch)  # type: ignore[union-attr]

        # Capture full-epoch step count before any resume fast-skip mutation.
        num_steps = len(self.train_loader)
        if self._ssal_curriculum and self._curriculum_total_steps is None:
            self._curriculum_total_steps = self.config.num_epochs * num_steps

        # Determine how many batches to skip for mid-epoch resume.
        skip_steps = self._prepare_resume_skip(epoch)
        self._record_checkpoint_position(epoch, skip_steps, complete=False)

        train_iterator = self._resume_aware_iterator()
        train_loader = (
            tqdm(
                train_iterator,
                desc=f"Epoch {epoch}",
                total=max(0, num_steps - skip_steps),
            )
            if self.rank == 0
            else train_iterator
        )

        step_interval = (
            max(1, round(num_steps * self.config.checkpoint_freq))
            if self.config.checkpoint_freq < 1
            else None
        )
        timer = _StepTimer()
        recovery = BatchRecoveryCoordinator("training")
        timed_batches = timer.batches(
            train_loader,
            lambda: (
                self.config.profile_freq > 0
                and self.global_step % self.config.profile_freq == 0
            ),
        )
        for local_step_rel, batch in enumerate(timed_batches, 1):
            # local_step is 1-based index into the *full* epoch (not the slice).
            local_step = local_step_rel + skip_steps
            recovery.consume(batch, synchronize=True)
            timer.mark("recovery")
            # No gradient accumulation: release the preceding step's gradients
            # before allocating the next forward's activations.
            self._optimizers_zero_grad()
            error_records = batch.pop("error_records", 0)
            gpu_batch = {
                k: v.to(self.local_rank, non_blocking=True)
                if isinstance(v, (torch.Tensor, SparseTeacher))
                else v
                for k, v in batch.items()
            }

            with torch.autocast(
                self.device_type, dtype=self.config.hidden_states_dtype
            ):
                timer.mark("fetch")
                call_kwargs = self._training_call_kwargs()
                batch_device = next(
                    value.device
                    for value in gpu_batch.values()
                    if isinstance(value, torch.Tensor)
                )
                if self._ssal_curriculum:
                    ssal_weight = self._curriculum_decay_weight(
                        self._ssal_curriculum_start, self._ssal_curriculum_end
                    )
                    call_kwargs["ssal_decay_weight"] = torch.tensor(
                        ssal_weight,
                        device=batch_device,
                        dtype=torch.float32,
                    )
                _draft_tokens, loss, metrics = self.model(**gpu_batch, **call_kwargs)

            timer.mark("model")
            loss, metrics, active_ranks = self._prepare_supervised_loss(
                loss, metrics, gpu_batch
            )
            timer.mark("fwd")
            loss.backward()
            if active_ranks == 0:
                # Still complete backward on every rank after forward, including
                # FSDP's unshard/reshard lifecycle. Adam/Muon momentum and weight
                # decay must not update parameters on an entirely empty batch.
                self._optimizers_zero_grad()
                root_logger.warning(
                    "Skipping globally unsupervised batch at epoch=%d local_step=%d",
                    epoch,
                    local_step,
                )
                self._record_checkpoint_position(
                    epoch, local_step, complete=local_step == num_steps
                )
                continue
            self._clip_gradients()

            self._add_error_record_metrics(metrics, error_records, loss.device)
            timer.mark("bwd")
            self._optimizers_step()

            current_lrs = {
                type(opt).__name__: opt.param_groups[0]["lr"] for opt in self.optimizers
            }
            self._schedulers_step()
            timer.mark("opt")

            profile = None
            if timer.enabled:
                num_tokens = int((gpu_batch["document_ids"] != -1).sum().item())
                profile = timer.profile(num_tokens)
                if self.is_distributed and profile is not None:
                    profile = timer.rank_summary(profile, loss.device)
            self._log_training_step(epoch, metrics, active_ranks, current_lrs, profile)
            self.global_step += 1
            self._record_checkpoint_position(
                epoch, local_step, complete=local_step == num_steps
            )

            if (
                step_interval is not None
                and not self.config.save_best
                and local_step % step_interval == 0
                and num_steps - local_step >= step_interval * MIN_STEP_PCT
                # Avoid saving back to back ay the end of each epoch
            ):
                self.maybe_save_checkpoint(epoch, local_step=local_step)
            # Stop before fetching another batch: data transforms can consume RNG.
            if self._max_steps_reached():
                break

    def _maybe_val_sync(self, batch_index: int) -> None:
        if not self.is_distributed or _VAL_SYNC_INTERVAL <= 0:
            return
        if batch_index > 0 and batch_index % _VAL_SYNC_INTERVAL == 0:
            dist.barrier()

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> dict[str, float] | None:
        if self.val_loader is None:
            return None
        self.model.eval()
        if hasattr(self.val_loader.batch_sampler, "set_epoch"):
            self.val_loader.batch_sampler.set_epoch(epoch)  # type: ignore[union-attr]
        val_loader = self.val_loader
        if self.rank == 0:
            val_loader = tqdm(val_loader, desc=f"Epoch {epoch}")  # type: ignore[assignment]

        val_metrics: dict[str, float] = {}
        supervised_rank_batches = 0
        recovery = BatchRecoveryCoordinator("validation")
        for batch_index, batch in enumerate(val_loader):
            self._maybe_val_sync(batch_index)
            recovery.consume(batch, synchronize=True)
            batch.pop("error_records", None)
            gpu_batch = {
                k: v.to(self.local_rank, non_blocking=True)
                if isinstance(v, (torch.Tensor, SparseTeacher))
                else v
                for k, v in batch.items()
            }

            with torch.autocast(
                self.device_type, dtype=self.config.hidden_states_dtype
            ):
                _draft_tokens, _loss, metrics = self.model(
                    **gpu_batch, **(self.config.val_call_kwargs or {})
                )

            local_active, active_ranks = self._supervision_status(
                gpu_batch, metrics, _loss.device
            )
            self._check_stop_requested()
            if active_ranks == 0:
                continue
            supervised_rank_batches += active_ranks
            metrics = self._mask_unsupervised_metrics(metrics, local_active)
            if self.is_distributed:
                metrics = _all_reduce_metrics(metrics)

            for k, v in _metrics_to_host(metrics).items():
                val_metrics[k] = val_metrics.get(k, 0.0) + v

        if supervised_rank_batches == 0:
            root_logger.warning("Validation epoch %d has no supervised batches", epoch)
            return None
        world_size = dist.get_world_size() if self.is_distributed else 1
        # Keep the all-valid reduction order unchanged; with empty ranks this
        # effective batch count excludes their zero losses from scalar averages.
        effective_batches = supervised_rank_batches / world_size
        val_metrics = {k: v / effective_batches for k, v in val_metrics.items()}
        val_metrics = normalize_counted_metrics(val_metrics, world_size)
        val_metrics = {f"{k}_epoch": v for k, v in val_metrics.items()}

        metric_logger.info(
            {"val": val_metrics, "epoch": epoch}, extra={"step": self.global_step}
        )

        return val_metrics

    def maybe_save_checkpoint(self, epoch: int | str, local_step: int = 0):
        if epoch != "interrupted" and (
            self.config.save_best
            or (
                self.config.checkpoint_freq >= 1
                and isinstance(epoch, int)
                and epoch != 0
                and (epoch + 1) % self.config.checkpoint_freq != 0
            )
        ):
            return

        root_logger.info(f"Saving checkpoint to {self.checkpointer.path / str(epoch)}")
        self._save_checkpoint_bundle(epoch, local_step)
        if isinstance(epoch, int):
            self._save_checkpoint_alias(epoch, local_step)
        root_logger.info(f"Checkpoint saved to {self.checkpointer.path / str(epoch)}")

    @_rank0_only
    def _save_checkpoint_alias(self, epoch: int, local_step: int):
        # Nonessential human-readable alias; its failure must not turn a complete
        # published checkpoint into an asymmetric distributed training failure.
        if self.is_distributed and dist.get_rank() != 0:
            return
        ckpt_dir = self.checkpointer.path
        suffix = f"step{local_step}" if local_step > 0 else "end"
        try:
            for old in ckpt_dir.glob(f"epoch{epoch}_*"):
                if old.is_symlink():
                    old.unlink()
            (ckpt_dir / f"epoch{epoch}_{suffix}").symlink_to(
                Path(str(epoch)), target_is_directory=True
            )
        except OSError as exc:
            root_logger.warning(
                "Checkpoint is complete, but its descriptive alias "
                "could not be created: %s",
                exc,
            )

    def _save_checkpoint_bundle(self, epoch: int | str, local_step: int):
        # All ranks participate in RNG capture before rank-zero file I/O.
        rng_states = self._checkpoint_rng_states(epoch, local_step)
        with self.checkpointer.checkpoint_transaction(
            epoch, has_scheduler=bool(self.schedulers)
        ):
            self.checkpointer.save_checkpoint(self.model, self.optimizers, epoch)
            if self.schedulers:
                self.checkpointer.save_scheduler_state_dict(self.schedulers, epoch)
            self._save_training_state(epoch, local_step, rng_states=rng_states)

    def _prepare_validation_checkpoint(self, epoch: int, *, validation_only: bool):
        if validation_only and self.checkpointer.can_reuse_validation_checkpoint(
            epoch, self.global_step
        ):
            root_logger.info(
                "Reusing epoch %d checkpoint and its validation metadata", epoch
            )
            return
        # A last-step interrupt can precede the numeric save. In that case publish
        # a full bundle before validation, never just a metrics-only directory.
        self.maybe_save_checkpoint(epoch)

    def _record_checkpoint_position(
        self, epoch: int, local_step: int, *, complete: bool, finalized: bool = False
    ):
        """Called only outside a forward/backward/optimizer update lifecycle."""
        self._checkpoint_position = {
            "epoch": epoch,
            "local_step": local_step,
            "epoch_complete": complete,
            "epoch_finalized": finalized,
        }
        self._check_stop_requested()

    def _check_stop_requested(self):
        handler = getattr(self, "_shutdown_handler", None)
        if handler is None:
            return
        requested = torch.tensor(int(handler.interrupted), device=self.local_rank)
        if self.is_distributed:
            dist.all_reduce(requested, op=dist.ReduceOp.MAX)
        if requested.item():
            raise TrainingInterruptedError(
                "Stop requested at a complete training-step boundary"
            )

    def maybe_update_best(self, epoch: int, val_metrics: dict | None):
        if val_metrics is None or "loss_epoch" not in val_metrics:
            return
        val_loss = val_metrics["loss_epoch"]
        # NaN compares false against the previous best; reject all non-finite
        # results before saving, replacing the best pointer, or deleting backups.
        if not math.isfinite(val_loss):
            root_logger.warning(
                "Skipping best-checkpoint update at epoch=%d: "
                "validation loss is non-finite (%s)",
                epoch,
                val_loss,
            )
            return
        if val_loss >= self.best_val_loss:
            return

        if self.config.save_best:
            self._save_checkpoint_bundle(epoch, 0)
        elif self.config.checkpoint_freq >= 1 and not (
            epoch == 0 or (epoch + 1) % int(self.config.checkpoint_freq) == 0
        ):
            return

        self.best_val_loss = val_loss
        self.checkpointer.save_val_metrics(epoch, val_metrics)
        self.checkpointer.update_best_symlink(epoch)
        root_logger.info(
            f"Updated checkpoint_best -> {epoch} (loss_epoch={self.best_val_loss:.6f})"
        )
        if self.config.save_best:
            self.checkpointer.cleanup_keep_only_best(best_epoch=epoch)

    def _max_steps_reached(self) -> bool:
        return (
            self.config.max_steps is not None
            and self.global_step >= self.config.max_steps
        )

    def _save_at_step_limit(self) -> bool:
        """Publish a resumable partial epoch only after a complete update."""
        if (
            self._max_steps_reached()
            and not self._checkpoint_position["epoch_complete"]
        ):
            self.maybe_save_checkpoint("interrupted")
            return True
        return False

    def _validate_epoch(self, epoch: int):
        if self.val_loader is None:
            root_logger.warning("No val loader, skipping validation epoch")
            return None
        root_logger.info(
            f"Validation epoch {epoch + 1}/{self.config.num_epochs} started"
        )
        metrics = self.val_epoch(epoch)
        root_logger.info(
            f"Validation epoch {epoch + 1}/{self.config.num_epochs} completed"
        )
        return metrics

    @with_graceful_shutdown()
    def run_training(self):
        if not getattr(self, "_resume_rng_after_loader", False):
            self._restore_pending_rng()
        n_epochs = self.config.num_epochs
        for epoch in range(self.current_epoch, n_epochs):
            if self._max_steps_reached():
                break
            self._validation_rng_states = None
            validation_only = epoch == getattr(self, "_resume_validation_epoch", None)
            self._record_checkpoint_position(
                epoch, getattr(self, "_resume_local_step", 0), complete=validation_only
            )
            if not validation_only:
                root_logger.info(f"Training epoch {epoch + 1}/{n_epochs} started")
                self.train_epoch(epoch)
                if self._save_at_step_limit():
                    break
            self._validation_rng_states = capture_rng_states(self.device_type)
            self._record_checkpoint_position(epoch, 0, complete=True)
            root_logger.info(f"Training epoch {epoch + 1}/{n_epochs} completed")

            if self.is_distributed:
                dist.barrier()

            self._prepare_validation_checkpoint(epoch, validation_only=validation_only)
            self._check_stop_requested()

            if self.is_distributed:
                dist.barrier()

            val_metrics = self._validate_epoch(epoch)

            if self.is_distributed:
                dist.barrier()

            self.maybe_update_best(epoch, val_metrics)
            self.checkpointer.mark_epoch_finalized(
                epoch, self.global_step, rng_states=capture_rng_states(self.device_type)
            )
            self._resume_validation_epoch = None
            self._record_checkpoint_position(epoch, 0, complete=True, finalized=True)

            if self.is_distributed:
                dist.barrier()

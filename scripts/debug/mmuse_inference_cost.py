#!/usr/bin/env python3
"""Trace MMuse reference inference on meta tensors; compare cost with NPU summaries.

No weights, data, accelerator, or timing benchmark is needed. This traces the
repository implementation, NOT the user's external vLLM adapter. Weight-touch
bytes assume one full weight read per linear invocation (before caching,
quantization, or tensor parallelism). They are not measured HBM traffic.

Example:
    python scripts/debug/mmuse_inference_cost.py --context-length 2048 \
        --profile mmuse.txt --baseline-profile dspark.txt --output costs.json

Use --config CHECKPOINT/config.json to replace the explicitly assumed DSV4
dimensions. The built-in scenario uses the earlier user-supplied dimensions,
with corrected-hidden projection enabled to exercise the reported LM-head fusion.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import html
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch
import transformers
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.mmuse import MMuseDraftModel, MMuseSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig


def assumed_config() -> MMuseSpeculatorConfig:
    """A hypothesis, not a recovered serving configuration."""
    transformer = Qwen3Config(
        vocab_size=129280,
        hidden_size=4096,
        intermediate_size=9728,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=256,
        max_position_embeddings=40960,
        layer_types=["sliding_attention"] * 5,
        sliding_window=2048,
        use_sliding_window=True,
    )
    return MMuseSpeculatorConfig(
        transformer_layer_config=transformer,
        draft_vocab_size=129280,
        block_size=7,
        aux_hidden_state_layer_ids=[1, 11, 21, 30, 40],
        mask_token_id=128799,
        sample_from_anchor=True,
        enable_correction_head=True,
        correction_hidden_size=768,
        correction_rank=256,
        correction_num_heads=8,
        correction_num_layers=1,
        correction_output_mode="logits",
        correction_hidden_feedback=True,
        correction_hidden_aux_loss=True,
        correction_project_corrected_hidden=True,
        correction_lm_head_fusion=True,
        correction_with_markov=True,
        markov_rank=256,
        dflash2_candidate_selector=True,
        dflash2_selector_rank=256,
        dflash2_selector_top_k=16,
        selector_correction_feedback="corrected",
        dflash2_dynamic_conv=True,
        dflash2_conv_kernel_size=2,
        dflash2_conv_group_size=16,
        dflash_gated_layer_fusion=True,
        dflash_context_residual=True,
        dflash_block_position_embedding=True,
        speculators_config=SpeculatorsConfig(
            algorithm="mmuse",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=7)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=None, architectures=["DeepseekV4ForCausalLM"]
            ),
        ),
    )


class CostTrace(TorchDispatchMode):
    """Count dispatched operations without allocating tensor storage."""

    def __init__(self) -> None:
        super().__init__()
        self.modules: list[str] = []
        self.scopes: list[str] = []
        self.operations: dict[str, Counter] = defaultdict(Counter)
        self.matrices: list[dict] = []
        self.handles = []

    @contextmanager
    def scope(self, name):
        self.scopes.append(name)
        try:
            yield
        finally:
            self.scopes.pop()

    def wrap(self, module, method, scope):
        original = getattr(module, method)

        def wrapped(*args, **kwargs):
            with self.scope(scope):
                return original(*args, **kwargs)

        setattr(module, method, wrapped)

    def attach(self, model):
        for name, module in model.named_modules():
            if not name:
                continue

            def before(_module, _args, name=name):
                self.modules.append(name)

            def after(_module, _args, _output):
                self.modules.pop()

            self.handles.append(module.register_forward_pre_hook(before))
            self.handles.append(module.register_forward_hook(after, always_call=True))
        self.wrap(model, "_apply_collaborative_markov", "markov")
        self.wrap(model, "dflash2_select_candidates", "selector")
        self.wrap(model, "dflash2_select_path", "selector")
        self.wrap(model, "_dflash2_proposal_logits", "selector_proposal")
        self.wrap(model.correction_head, "encode_previous_distribution", "feedback")
        self.wrap(model.correction_head, "fused_lm_head_residual", "fused_output")
        for layer in model.layers:
            for name in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, name)
                if conv is not None:
                    self.wrap(conv, "prepare", "dynamic_conv")
                    self.wrap(conv, "finish", "dynamic_conv")

    def group(self):
        name = self.modules[-1] if self.modules else ""
        scope = self.scopes[-1] if self.scopes else "other"
        if scope == "selector_proposal":
            scope = "selector"
        if scope in {"feedback", "fused_output", "dynamic_conv", "selector", "markov"}:
            return scope
        if name.startswith("correction_head.layers"):
            return "correction_transformer"
        if name == "correction_head.correction_up":
            return "correction_vocab_output"
        if name.startswith("correction_head"):
            return "correction_other"
        if name.startswith("layers."):
            return "backbone_mlp" if ".mlp." in name else "backbone_attention"
        return scope

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        group = self.group()
        self.operations[group][str(func)] += 1
        if (
            self.scopes[-1:] == ["selector_proposal"]
            and func == torch.ops.aten._local_scalar_dense.default
            and args[0].device.type == "meta"
            and args[0].dtype == torch.bool
        ):
            # The global path gathers its IDs from the candidate tensor itself.
            # Its membership assertion is true by construction on this trace.
            return True
        if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
            left, right = args[:2] if func == torch.ops.aten.mm.default else args[1:3]
            m, k = left.shape
            _, n = right.shape
            self.matrices.append(
                {
                    "group": group,
                    "module": self.modules[-1] if self.modules else group,
                    "shape_mkn": [int(m), int(k), int(n)],
                    "flops": int(2 * m * k * n),
                    "weight_touch_bytes": right.numel() * right.element_size(),
                    "weight_strides": list(right.stride()),
                    "activation_min_bytes": (
                        left.numel() * left.element_size() + m * n * left.element_size()
                    ),
                }
            )
        return func(*args, **(kwargs or {}))

    def report(self):
        groups = {}
        for group, operations in sorted(self.operations.items()):
            matrices = [row for row in self.matrices if row["group"] == group]
            groups[group] = {
                "linear_calls": len(matrices),
                "linear_gflops": sum(row["flops"] for row in matrices) / 1e9,
                "weight_touch_mib": sum(row["weight_touch_bytes"] for row in matrices)
                / 2**20,
                "aten_operations": dict(sorted(operations.items())),
            }
        return {"groups": groups, "linear_invocations": self.matrices}


class ShapeOnlyKVCache:
    """Represent an existing prefix in meta attention; no cache implementation claim."""

    def __init__(self, full_length):
        self.full_length = full_length

    def update(self, key, value, _layer_idx, _cache_kwargs):
        shape = (*key.shape[:-2], self.full_length, key.shape[-1])
        return key.new_empty(shape), value.new_empty(shape)


def trace_reference(config, *, context_length, new_context_tokens, batch_size):
    """Exercise real model modules with assumed serving-style prefix reuse."""
    config = copy.deepcopy(config)
    config.transformer_layer_config._attn_implementation = "sdpa"
    with torch.device("meta"), torch.no_grad():
        model = MMuseDraftModel(config).to(dtype=torch.bfloat16).eval()
        if model.correction_head is None:
            raise ValueError("The cost probe requires an enabled correction head")
        # One-time LMHead @ up is excluded from steady-state costs.
        if config.correction_lm_head_fusion:
            model.correction_head._lm_head_fusion_weights(model.lm_head.weight)
        hidden_size = config.transformer_layer_config.hidden_size
        block = config.block_size
        target_hidden = torch.empty(
            batch_size,
            new_context_tokens,
            len(model.target_layer_ids) * hidden_size,
            dtype=torch.bfloat16,
        )
        query_ids = torch.empty(batch_size, block, dtype=torch.long)
        anchors = torch.empty(batch_size, dtype=torch.long)
        anchor_logits = None
        if (
            not config.sample_from_anchor
            and config.correction_output_mode == "logits"
            and config.correction_logit_feedback
        ):
            anchor_logits = target_hidden.new_empty(
                (batch_size, model.draft_vocab_size)
            )
        positions = torch.empty(
            batch_size, new_context_tokens + block, dtype=torch.long
        )
        docs = torch.empty(batch_size, new_context_tokens + 1, dtype=torch.long)
        anchor_position = torch.empty(1, dtype=torch.long)
        cache = ShapeOnlyKVCache(context_length + block)
        trace = CostTrace()
        trace.attach(model)
        with trace:
            with trace.scope("context_fusion"):
                fused = model._fuse_target_hidden(target_hidden)
            with trace.scope("input_conditioning"):
                query = model.embed_tokens(query_ids)
                query = model._condition_noise_embedding(
                    query, fused, anchor_position, docs
                )
                rope = model.rotary_emb(query, positions)
            with trace.scope("backbone"):
                for layer in model.layers:
                    query = layer(
                        target_hidden=fused,
                        hidden_states=query,
                        attention_mask=None,
                        position_embeddings=rope,
                        past_key_value=cache,
                    )
                query = model.norm(query)
            with trace.scope("base_lm_head"):
                logits = model.lm_head(query)
            with trace.scope("correction_loop"):
                model.rollout_correction(
                    query,
                    anchors,
                    base_logits=logits,
                    initial_previous_logits=anchor_logits,
                )
        for handle in trace.handles:
            handle.remove()
    result = trace.report()
    result["dimensions"] = {
        "context_length": context_length,
        "new_context_tokens": new_context_tokens,
        "batch_size": batch_size,
        "block_size": block,
        "hidden_size": hidden_size,
        "head_dim": config.transformer_layer_config.head_dim,
    }
    # Dense QK + AV work; actual sparse/window masks may reduce executed work.
    result["backbone_attention_dense_gflops"] = (
        4
        * batch_size
        * config.transformer_layer_config.num_hidden_layers
        * config.transformer_layer_config.num_attention_heads
        * block
        * (context_length + block)
        * config.transformer_layer_config.head_dim
        / 1e9
    )
    result["linear_gflops"] = sum(row["flops"] for row in trace.matrices) / 1e9
    result["weight_touch_mib"] = (
        sum(row["weight_touch_bytes"] for row in trace.matrices) / 2**20
    )
    result["linear_calls"] = len(trace.matrices)
    return result


def read_profile(path):
    controls = {
        "MODEL_EXECUTE",
        "NOTIFY WAIT",
        "EVENT WAIT",
        "EVENT RECORD",
        "EVENT_RESET",
        "NOTIFY RECORD",
        "WRITE VALUE",
        "SDMA",
        "MEMCPY_ASYNC",
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    events = [
        {
            "name": row["Name"].strip(),
            "ms": float(row["Wall Duration(ms)"]),
            "calls": int(row["Occurrences"]),
        }
        for row in rows
        if row.get("Name")
    ]
    kernels = [row for row in events if row["name"].upper() not in controls]
    return {
        "source": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "kernel_sum_ms": sum(row["ms"] for row in kernels),
        "kernel_calls": sum(row["calls"] for row in kernels),
        "events": events,
        "warning": "Summed event durations are not elapsed time or bubble time.",
    }


def serving_hypothesis(scenario, config):
    """A transparent candidate explanation, not recovered vLLM source code.

    Remove context fusion from this measurement window, merge context/query K/V
    linears, and reuse each slot's common low-rank states and auxiliary gate.
    These choices can explain counts; matching counts does not prove them.
    """
    records = copy.deepcopy(scenario["linear_invocations"])
    active_slots = config.block_size - (0 if config.sample_from_anchor else 1)
    if active_slots < 1:
        raise ValueError("Need at least one active correction slot")
    shared = {
        "correction_head.correction_down",
        "correction_head.auxiliary_hidden_gate",
    }
    per_slot = {
        name: sum(row["module"] == name for row in records) // active_slots
        for name in shared
    }
    seen = Counter()
    kv = {}
    kept = []
    for row in records:
        name = row["module"]
        if row["group"] == "context_fusion":
            continue
        if name in shared:
            seen[name] += 1
            if (seen[name] - 1) % max(1, per_slot[name]):
                continue
        if name.startswith("layers.") and name.endswith((".k_proj", ".v_proj")):
            if name in kv:
                previous = kv[name]
                previous["shape_mkn"][0] += row["shape_mkn"][0]
                previous["flops"] += row["flops"]
                previous["activation_min_bytes"] += row["activation_min_bytes"]
                continue
            kv[name] = row
        kept.append(row)
    groups = {}
    for group in sorted({row["group"] for row in kept}):
        selected = [row for row in kept if row["group"] == group]
        groups[group] = {
            "linear_calls": len(selected),
            "linear_gflops": sum(row["flops"] for row in selected) / 1e9,
            "weight_touch_mib": sum(row["weight_touch_bytes"] for row in selected)
            / 2**20,
        }
    return {
        "linear_calls": len(kept),
        "linear_gflops": sum(row["flops"] for row in kept) / 1e9,
        "weight_touch_mib": sum(row["weight_touch_bytes"] for row in kept) / 2**20,
        "groups": groups,
        "linear_invocations": kept,
        "warning": "Count-matching hypothesis; module latency is not measured.",
    }


def compare_fingerprint(reference, config, profile):
    all_ops = Counter()
    for group in reference["groups"].values():
        all_ops.update(group["aten_operations"])
    context_ops = reference["groups"]["context_fusion"]["aten_operations"]
    slots = config.block_size - (0 if config.sample_from_anchor else 1)
    feedback_ops = reference["groups"]["feedback"]["aten_operations"]
    selector_ops = reference["groups"]["selector"]["aten_operations"]
    predictions = {
        "linear_mm": all_ops["aten.mm.default"]
        - context_ops.get("aten.mm.default", 0)
        - 2 * config.transformer_layer_config.num_hidden_layers
        - 2 * slots,
        "linear_addmm": all_ops["aten.addmm.default"] - slots,
        "norm_mean": all_ops["aten.mean.dim"] - context_ops.get("aten.mean.dim", 0),
        "softmax_outside_attention": all_ops["aten._softmax.default"]
        - context_ops.get("aten._softmax.default", 0),
        "sigmoid": all_ops["aten.sigmoid.default"] - slots,
        "tanh": all_ops["aten.tanh.default"] - context_ops.get("aten.tanh.default", 0),
        "embedding": all_ops["aten.embedding.default"],
        "topk": all_ops["aten.topk.default"],
        "flash_attention": config.transformer_layer_config.num_hidden_layers
        + config.correction_num_layers * slots,
        # SDPA lowers to FlashAttention, and RoPE uses a different implementation.
        "bmm_outside_attention": feedback_ops.get("aten.bmm.default", 0)
        + selector_ops.get("aten.bmm.default", 0),
    }
    names = {
        "linear_mm": (
            "aclnnMatmul_MatMulCommon_MatMulV2",
            "aclnnMatmul_MatMulV3Common_MatMulV3",
        ),
        "linear_addmm": ("aclnnAddmm_MatMulCommon_MatMulV2",),
        "norm_mean": ("aclnnMean_ReduceMeanAiCore_ReduceMean",),
        "softmax_outside_attention": ("aclnnSoftmax_SoftmaxAiCore_SoftmaxV2",),
        "sigmoid": ("aclnnSigmoid_SigmoidAiCore_Sigmoid",),
        "tanh": ("aclnnTanh_Tanh_Tanh",),
        "embedding": ("aclnnEmbedding_GatherV2AiCore_GatherV2",),
        "topk": ("aclnnTopkV2_TopkV2AiCore_TopKV2",),
        "flash_attention": (
            "aclnnFlashAttentionScore_FlashAttentionScore_FlashAttentionScore",
        ),
        "bmm_outside_attention": ("aclnnBatchMatMul_BatchMatMulNd_BatchMatMulV2",),
    }
    return {
        key: {
            "predicted": value,
            "observed": sum(
                row["calls"] for row in profile["events"] if row["name"] in names[key]
            ),
        }
        for key, value in predictions.items()
    }


def build_report(args):
    repo_root = Path(__file__).resolve().parents[2]
    config = (
        MMuseSpeculatorConfig.from_dict(
            json.loads(args.config.read_text(encoding="utf-8"))
        )
        if args.config
        else assumed_config()
    )
    options = {
        "context_length": args.context_length,
        "new_context_tokens": args.new_context_tokens,
        "batch_size": args.batch_size,
    }
    changes = {
        "baseline": {},
        "no_markov": {"correction_with_markov": False},
        "no_dynamic_conv": {"dflash2_dynamic_conv": False},
        "correction_rank_half": {
            "correction_rank": max(1, config.correction_rank // 2)
        },
        "correction_width_half": {
            "correction_hidden_size": max(
                config.correction_num_heads,
                config.correction_hidden_size
                // 2
                // config.correction_num_heads
                * config.correction_num_heads,
            )
        },
        "no_hidden_feedback": {"correction_hidden_feedback": False},
        "no_logit_feedback": {"correction_logit_feedback": False},
        "no_corrected_hidden_projection": {
            "correction_project_corrected_hidden": False,
            "correction_lm_head_fusion": False,
        },
    }
    scenarios = {}
    for name, updates in changes.items():
        scenario_config = copy.deepcopy(config)
        for field, value in updates.items():
            setattr(scenario_config, field, value)
        scenarios[name] = trace_reference(scenario_config, **options)
        scenarios[name]["config_changes"] = updates
        scenarios[name]["serving_hypothesis"] = serving_hypothesis(
            scenarios[name], scenario_config
        )
    scenarios["full_context_reprojection"] = trace_reference(
        config, **{**options, "new_context_tokens": args.context_length}
    )
    try:
        git = shutil.which("git")
        if git is None:
            raise FileNotFoundError("git is unavailable")
        revision = subprocess.check_output(  # noqa: S603 -- Fixed read-only git command.
            [git, "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    result = {
        "schema_version": 1,
        "git_revision": revision,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "config_source": str(args.config) if args.config else "assumed DSV4 hypothesis",
        "config": config.to_dict(),
        "assumptions": [
            "Local reference graph; the external vLLM adapter is not traced.",
            "BF16, unsharded draft; actual TP topology and quantization are unknown.",
            "New-context rows are assumed; accepted length has not been measured.",
            "Existing context KV is cached; baseline projects only new rows.",
            "Warm LM-head fusion cache; no teacher model or training losses.",
            "Weight bytes are summed per linear call, not measured HBM traffic.",
            "ATen counts are not NPU kernel counts; lowering/fusion may differ.",
            "Summary tables cannot identify module latency or bubble fractions.",
            "Ablation quality has not been evaluated; these are cost experiments.",
        ],
        "scenarios": scenarios,
        "profiles": {},
    }
    for name, path in (("mmuse", args.profile), ("dspark", args.baseline_profile)):
        if path:
            result["profiles"][name] = read_profile(path)
    if args.profile and not args.config:
        # This fingerprint explains the specific supplied all-features scenario.
        result["fingerprint_hypothesis"] = compare_fingerprint(
            scenarios["baseline"], config, result["profiles"]["mmuse"]
        )
    result["source_sha256"] = {
        path.as_posix(): hashlib.sha256((repo_root / path).read_bytes()).hexdigest()
        for path in [
            Path(__file__).resolve().relative_to(repo_root),
            Path("src/speculators/models/mmuse/core.py"),
            Path("src/speculators/models/mmuse/correction.py"),
            Path("src/speculators/models/mmuse/selector_runtime.py"),
            Path("src/speculators/models/mmuse/selector_inputs.py"),
            Path("src/speculators/models/mmuse/dynamic_conv.py"),
            Path("src/speculators/models/mmuse/backbone.py"),
            Path("src/speculators/models/mmuse/decoder.py"),
            Path("src/speculators/models/dflash/model_definitions.py"),
        ]
    }
    return result


def write_html_report(report, path):
    """Keep measured values, reference costs, and hypotheses visibly distinct."""
    baseline = report["scenarios"]["baseline"]["serving_hypothesis"]

    def table(headers, rows):
        head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
            for row in rows
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    group_rows = [
        [
            name,
            group["linear_calls"],
            f"{group['linear_gflops']:.3f}",
            f"{group['weight_touch_mib']:.1f}",
        ]
        for name, group in sorted(
            baseline["groups"].items(), key=lambda item: -item[1]["weight_touch_mib"]
        )
    ]
    ablations = []
    for name, scenario in report["scenarios"].items():
        if name in {"baseline", "full_context_reprojection"}:
            continue
        cost = scenario["serving_hypothesis"]
        percentage = 100 * (1 - cost["weight_touch_mib"] / baseline["weight_touch_mib"])
        ablations.append(
            [
                name,
                baseline["linear_calls"] - cost["linear_calls"],
                f"{baseline['weight_touch_mib'] - cost['weight_touch_mib']:.1f}",
                f"{percentage:.1f}%",
            ]
        )
    fingerprints = [
        [name, counts["predicted"], counts["observed"]]
        for name, counts in report.get("fingerprint_hypothesis", {}).items()
    ]
    dimensions = report["scenarios"]["baseline"]["dimensions"]
    body = (
        "<h1>MMuse 推理成本排查</h1><p>"
        + html.escape(str(dimensions))
        + "</p><p>配置来源："
        + html.escape(report["config_source"])
        + "。TP 未确认；下表按 BF16、未分片权重建模。没有执行 NPU 测速。</p>"
    )
    profile_rows = [
        [name, value["kernel_calls"], f"{value['kernel_sum_ms']:.3f}"]
        for name, value in report["profiles"].items()
    ]
    body += (
        "<h2>实测 profile 汇总</h2><p>排除等待和独立拷贝等控制事件；"
        "累计时间不是总时延。</p>"
    )
    body += table(["Profile", "kernel 次数", "累计 kernel 时长 ms"], profile_rows)
    body += """
<p><strong>三个口径：</strong>profile 是实测算子汇总；meta trace 是当前参考代码的
真实调用形状；serving hypothesis 是为解释 profile 提出的执行方式假设。</p>
"""
    if report["config_source"] == "assumed DSV4 hypothesis":
        feedback = report["scenarios"]["baseline"]["groups"]["feedback"]
        body += (
            "<h2>DSV4 假设场景</h2><p>参考图的分布反馈执行了 "
            f"{feedback['linear_calls']} 次线性运算，按每次调用重读权重累计 "
            f"{feedback['weight_touch_mib']:.1f} MiB。"
            "核对 MatMulV3 的输入形状和调用栈，可以验证其与反馈运算的对应关系。"
            "此场景启用了 corrected-hidden projection 和 LM-head fusion，"
            "可用实际 checkpoint 的配置复核。</p>"
        )
    body += """<h2>调用次数指纹</h2>
<p>假设上下文融合位于当前窗口外或另行实现，K/V 合并投影，
修正低秩特征和辅助门控复用，Attention 和 RoPE 使用 NPU 实现。</p>"""
    body += table(["操作", "假设模型预测次数", "实测次数"], fingerprints)
    body += (
        "<h2>各模块线性层成本</h2><p>仅计算 GEMM；"
        "不包括 Norm、TopK、Attention 核、通信。"
        "权重访问量是假设每次调用读取一次权重，"
        "不是实测 HBM 流量，也不是时延占比。</p>"
    )
    body += table(["模块", "线性调用", "GFLOPs", "权重访问 MiB"], group_rows)
    body += (
        "<h2>单项消融成本</h2><p>保持其他假设一致；"
        "需要另测接受长度和端到端速度。"
        "降低宽度或 rank 需要训练相应模型；"
        "不能用改旧权重 config 的方式实现。</p>"
    )
    body += table(["消融", "减少线性调用", "减少权重访问 MiB", "占总访问量"], ablations)
    full = report["scenarios"]["full_context_reprojection"]["linear_gflops"]
    warm = report["scenarios"]["baseline"]["linear_gflops"]
    body += (
        f"<h2>上下文缓存敏感性</h2><p>投影 {dimensions['new_context_tokens']} 个新增"
        f"上下文 token 时，参考图的线性算量为 {warm:.2f} GFLOPs。"
        f"投影完整 {dimensions['context_length']} 个 token 时为 {full:.2f} GFLOPs。</p>"
        "<h2>下一步验证</h2><ol><li>核对 profile 中矩阵乘法的输入形状和调用栈。</li>"
        "<li>检查最后一个 slot 的反馈编码是否仍执行且其结果无人使用。</li>"
        "<li>确认上下文 FC/KV 只处理新增 token，融合权重仅在预热时建立。</li>"
        "<li>对齐 vLLM 代码后再测 rank128、无 Markov、融合动态卷积。</li></ol>"
        "<p>全量形状、版本、源码哈希及假设见相邻 model.json。</p>"
    )
    document = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>MMuse 推理成本排查</title><style>
body{font:16px/1.65 system-ui,sans-serif;max-width:1050px;
margin:40px auto;padding:0 24px;color:#182534}
h1,h2{line-height:1.3}h2{margin-top:34px}
table{border-collapse:collapse;width:100%;margin:16px 0}
th,td{padding:9px 12px;border-bottom:1px solid #d9e1e8;text-align:left}
th{background:#edf3f8}tr:nth-child(even){background:#f8fafc}li{margin:8px 0}
</style><body>"""
        + body
        + "</body></html>"
    )
    path.write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--baseline-profile", type=Path)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--new-context-tokens", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--html-output", type=Path)
    args = parser.parse_args()
    if not 0 < args.new_context_tokens <= args.context_length or args.batch_size < 1:
        parser.error(
            "Require batch-size >= 1 and 0 < new-context-tokens <= context-length"
        )
    report = build_report(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.html_output:
        args.html_output.parent.mkdir(parents=True, exist_ok=True)
        write_html_report(report, args.html_output)
    summary = {
        name: {
            key: value[key]
            for key in ("linear_calls", "linear_gflops", "weight_touch_mib")
        }
        for name, value in report["scenarios"].items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

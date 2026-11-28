"""MMuse argument registration without model or training-runtime dependencies."""

import argparse
from collections.abc import Mapping
from functools import partial


def _add_option(parser, defaults, flag, *aliases, **kwargs) -> None:
    """Read the default from the model option named by the canonical flag."""
    dest = flag.removeprefix("--").replace("-", "_")
    parser.add_argument(flag, *aliases, default=defaults[dest], **kwargs)


def add_mmuse_backbone_args(
    parser: argparse.ArgumentParser, mmuse_defaults: Mapping[str, object]
) -> None:
    """Register MMuse backbone options using caller-provided defaults."""
    add_option = partial(_add_option, parser, mmuse_defaults)
    add_toggle = partial(add_option, action=argparse.BooleanOptionalAction)
    add_toggle(
        "--dflash-context-residual",
        help=(
            "MMuse: inject the last inference-available verifier hidden "
            "state into each draft block (default: disabled)."
        ),
    )
    add_toggle(
        "--dflash-block-position-embedding",
        help=(
            "MMuse: add zero-initialized block-relative slot embeddings "
            "(default: disabled)."
        ),
    )
    add_toggle(
        "--dflash-gated-layer-fusion",
        help=(
            "MMuse: use normalized per-token gated auxiliary-layer fusion "
            "(default: disabled)."
        ),
    )
    add_toggle(
        "--dflash2-dynamic-conv",
        help=(
            "MMuse: wrap every draft Attention and MLP with grouped causal "
            "dynamic convolutions (default: disabled)."
        ),
    )
    add_option(
        "--dflash2-conv-kernel-size",
        type=int,
        help="DFlash2 dynamic-convolution causal tap count (default: 2).",
    )
    add_option(
        "--dflash2-conv-group-size",
        type=int,
        help="DFlash2 hidden channels per dynamic-convolution group (default: 16).",
    )
    add_toggle(
        "--dflash2-candidate-selector",
        help=(
            "MMuse: sequentially re-rank the existing LM-head Top-K candidate "
            "chain (default: disabled)."
        ),
    )
    add_option(
        "--dflash2-selector-rank",
        type=int,
        help="DFlash2 candidate-selector transition rank (default: 256).",
    )
    add_option(
        "--dflash2-selector-top-k",
        type=int,
        help="DFlash2 candidate-selector Top-K width (default: 16).",
    )
    selector_search_group = parser.add_mutually_exclusive_group()
    selector_search_group.add_argument(
        "--dflash2-selector-greedy",
        dest="dflash2_selector_search_mode",
        action="store_const",
        const="greedy",
        help="Use the original sequential greedy DFlash2 selector walk (default).",
    )
    selector_search_group.add_argument(
        "--dflash2-selector-global",
        dest="dflash2_selector_search_mode",
        action="store_const",
        const="global",
        help=(
            "Use global Viterbi search over locally normalized probabilities in "
            "the block-local Top-K selector lattice."
        ),
    )
    parser.set_defaults(
        dflash2_selector_search_mode=mmuse_defaults["dflash2_selector_search_mode"]
    )
    add_option(
        "--dflash2-selector-loss-weight",
        type=float,
        help="Weight of the DFlash2 restricted-Top-K selector loss (default: 1.0).",
    )


def add_mmuse_correction_args(
    parser: argparse.ArgumentParser, mmuse_defaults: Mapping[str, object]
) -> None:
    """Register MMuse Correction options using caller-provided defaults."""
    add_option = partial(_add_option, parser, mmuse_defaults)
    add_toggle = partial(add_option, action=argparse.BooleanOptionalAction)
    add_toggle(
        "--enable-correction-head",
        help=(
            "MMuse: use causal Correction; it replaces Markov unless "
            "--correction-with-markov is enabled."
        ),
    )
    add_option(
        "--correction-output-mode",
        type=str,
        choices=["hidden", "logits"],
        help=(
            "MMuse Correction output: 'hidden' adds a pre-LM-head hidden "
            "residual; 'logits' optionally consumes previous logits and adds a "
            "low-rank vocabulary bias to DFlash base logits (default: hidden)."
        ),
    )
    add_option(
        "--correction-hidden-size",
        type=int,
        help="MMuse correction-head hidden width (default: 512).",
    )
    add_option(
        "--correction-rank",
        type=int,
        help="MMuse correction residual bottleneck (default: 256).",
    )
    add_toggle(
        "--correction-lm-head-fusion",
        "--correction-l",  # Unambiguous before --correction-logit-feedback existed.
        help=(
            "MMuse Correction: during no-grad rollout, project the DFlash block "
            "once and fuse low-rank hidden residuals with the LM head. Supports "
            "hidden mode and logits mode with corrected-hidden projection "
            "(default: disabled)."
        ),
    )
    add_option(
        "--correction-num-layers",
        type=int,
        help="MMuse correction-head causal layers (default: 1).",
    )
    add_option(
        "--correction-num-heads",
        type=int,
        help="MMuse correction-head attention heads (default: 8).",
    )
    add_option(
        "--correction-gate-bias",
        type=float,
        help="MMuse initial correction residual-gate bias (default: 0).",
    )
    add_toggle(
        "--correction-hidden-aux-loss",
        help=(
            "MMuse: align Correction's corrected DFlash hidden with verifier "
            "pre-LM hidden using an auxiliary SmoothL1 loss (default: disabled)."
        ),
    )
    add_option(
        "--correction-hidden-aux-weight",
        type=float,
        help="MMuse hidden auxiliary-loss weight (default: 0.1).",
    )
    add_toggle(
        "--correction-logit-feedback",
        help=(
            "MMuse logits mode: encode the previous distribution for Correction "
            "(default: enabled). --no-correction-logit-feedback skips its softmax "
            "and input projections while retaining token/hidden conditioning."
        ),
    )
    add_toggle(
        "--correction-hidden-feedback",
        help=(
            "MMuse: feed each corrected hidden into the next Correction slot "
            "(default: disabled)."
        ),
    )
    add_option(
        "--selector-correction-feedback",
        choices=("static", "corrected"),
        help=(
            "Selector-to-Correction token feedback: static keeps the selected path; "
            "corrected feeds each Correction token into the next greedy slot."
        ),
    )
    add_toggle(
        "--correction-project-corrected-hidden",
        help=(
            "MMuse logits mode: compute current logits as "
            "LMHead(h_DFlash + delta_hidden) + delta_logits while retaining one "
            "full LM-head projection (default: disabled)."
        ),
    )
    add_toggle(
        "--correction-with-markov",
        help=(
            "MMuse: jointly add a Correction-gated low-rank Markov bias after "
            "Correction's single LM-head projection (default: disabled)."
        ),
    )
    add_option(
        "--correction-markov-gate-bias",
        type=float,
        help="MMuse initial collaboration gate bias (default: -2.0).",
    )
    add_toggle(
        "--correction-rollout-metrics",
        help=(
            "MMuse Correction: measure greedy self-feedback metrics during "
            "validation (default: disabled for DSpark baseline parity)."
        ),
    )
    add_toggle(
        "--correction-base-diagnostics",
        help="MMuse: add a validation-only base projection for change/gain metrics.",
    )

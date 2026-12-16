# DSpark

DSpark uses a block-parallel decoder with two heads. A low-rank Markov head conditions each draft position on its predecessor, and a confidence head predicts the acceptance probability at each position. The internal DFlash backbone supplies the shared attention and block loss implementation. Select `--speculator-type dspark` for training and the `dspark` method for a compatible vLLM server.

## How It Works

### Markov Head

The head adds a low-rank logit bias `B = W1 @ W2` to the backbone logits: `W1` embeds the previous block token (verifier vocabulary) into `markov_rank` dimensions and `W2` projects to the draft vocabulary. Three variants are available:

- **`vanilla` (default)**: bias from the previous token alone
- **`gated`**: bias gated by the backbone hidden state
- **`rnn`**: recurrent state carried across positions within the block

Setting `--markov-rank 0` disables the head, leaving the block decoder to predict token logits. It must be paired with `--no-confidence-head-with-markov`, since that option requires a Markov head.

### Confidence Head

A linear head predicts each position's acceptance probability from the backbone hidden state, concatenated with the Markov previous-token embedding when `--confidence-head-with-markov` is set. It is trained with a BCE term weighted by `--confidence-head-alpha`.

### Sample From Anchor

DSpark defaults to `sample_from_anchor: True` -- the anchor and all mask positions predict future tokens, producing `block_size` speculative tokens. With `--no-sample-from-anchor`, the anchor supplies the input and the remaining `block_size - 1` positions predict tokens.

## Key Parameters

| Parameter                       | Default   | Description                                                       |
| ------------------------------- | --------- | ----------------------------------------------------------------- |
| `--markov-rank`                 | 256       | Low-rank dimension of the Markov logit bias (0 disables the head) |
| `--markov-head-type`            | `vanilla` | Sequential head variant: `vanilla`, `gated`, or `rnn`             |
| `--enable-confidence-head`      | enabled   | Attach the per-position acceptance head                           |
| `--confidence-head-with-markov` | enabled   | Feed the Markov previous-token embedding into the confidence head |
| `--confidence-head-alpha`       | 1.0       | Weight of the confidence-head BCE term                            |

Set `--block-size` for the proposal budget, `--max-anchors` for the number of training starts per pack, and `--num-layers` for the draft depth.

## Pretrained Models

Pretrained DSpark speculator models are available on HuggingFace from the [RedHatAI speculator models collection](https://huggingface.co/collections/RedHatAI/speculator-models):

| Verifier              | Speculator                                                                                                        |
| --------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `zai-org/GLM-5.2-FP8` | [`RedHatAI/GLM-5.2-speculator.dspark-preview`](https://huggingface.co/RedHatAI/GLM-5.2-speculator.dspark-preview) |

To train your own, see `examples/train/dspark_qwen3_0_6b_sharegpt_online.sh`.

## Research & Citation

DSpark is based on research from DeepSeek: [arXiv Paper](https://arxiv.org/abs/2607.05147)

```bibtex
@article{cheng2026dspark,
  title={DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation},
  author={Cheng, Xin and Yu, Xingkai and Shao, Chenze and Li, Jiashi and Xiong, Yunfan and Qian, Yi and Zhu, Jiaqi and Ma, Shirong and Zhang, Xiaokang and Ye, Jiasheng and others},
  journal={arXiv preprint arXiv:2607.05147},
  year={2026}
}
```

## See Also

- [DSpark with DSV4](../tutorials/dspark_dsv4_bf16.md)
- [Kimi K3 multi-node deployment](../tutorials/multi_node_training.md#worked-example-kimi-k3)
- [Train a Speculator](../tutorials/train.md)

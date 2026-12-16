# Choose a drafter

|                  | [LEAGLE](leagle.md)                                                         | [DSpark](dspark.md)                                                                                        |
| ---------------- | --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Draft generation | Autoregressive, with optional parallel predictions within a small block     | Block-parallel with Markov conditioning                                                                    |
| Main controls    | Decoder layers, shared loops, rollout length, block width                   | Decoder layers, block size, Markov rank, confidence head                                                   |
| Evaluation       | [Offline acceptance length](leagle.md#offline-acceptance-length-evaluation) | [Offline evaluation](../tutorials/evaluating_performance.md) or [vLLM serving](../tutorials/serve_vllm.md) |

Both Qwen3-4B recipes use the same five auxiliary feature layers and one teacher layer. Compare drafts on identical prompts, sampling settings and proposal budgets. See the [training tutorial](../tutorials/train.md) for the shared data path.

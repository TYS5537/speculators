# Speculators

Train and evaluate two speculative decoding drafters with a shared hidden-state pipeline.

- [LEAGLE](user_guide/algorithms/leagle.md) generates successive tokens or small blocks with a recurrent draft decoder. Its offline evaluator measures acceptance against a Qwen3 target.
- [DSpark](user_guide/algorithms/dspark.md) predicts a block using Markov conditioning and confidence scores. Examples cover Qwen3, DSV4 and Kimi K3.

## Start a run

1. [Set up the training and extraction environments](user_guide/getting_started.md).
2. [Prepare data, capture target features and train](user_guide/tutorials/train.md).
3. [Plan hidden-state compression](user_guide/hs_compression.md) for the cache and transfer path.
4. [Evaluate your draft](user_guide/tutorials/evaluating_performance.md).

See the [user guide](user_guide/index.md), [CLI reference](cli/index.md), [developer guide](developer/index.md) and [API reference](api/index.md).

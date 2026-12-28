# LEAGLE and DAL

**LEAGLE** reuses a decoder stack across draft positions. **DAL** assigns a separate stack to each position (`independent_decoders=true`), including when fusion layers or vocabulary heads are shared. The first stage of a DAL run already carries this setting at TTT=1. The logs and the `draft_variant` field in `eval_config.json` use these names. Both variants keep the `leagle` model registration, checkpoint keys and launch scripts.

LEAGLE is an autoregressive drafter for experiments in decoder depth and weight sharing. It fuses target features, projects keys and values for each layer, and feeds its predictions into successive draft steps. Select it with `--speculator-type leagle`.

## Repository layout

All paths are relative to the repository root.

- `src/speculators/models/leagle/` contains the model configuration, shared loops, attention, and autoregressive draft generation.
- `examples/train/leagle_qwen3_4b_700k/` contains `server.sh` for target hidden states, `train.sh` for the draft, and `train_candidate_head.sh` for second-stage head training. Each training script defines and launches its own recipe.
- `tests/unit/models/test_leagle.py` covers CPU numerics and the training interface using the repository's test and lint configuration.
- `output/` holds logs, checkpoints, and reproducibility artifacts.

## Architecture

LEAGLE concatenates features from selected target layers over the verified prefix, then applies a linear projection and RMSNorm to produce a fixed context `C`. Each draft decoder layer reads `C` through its own key and value projections.

In the default mode, the drafter takes three steps for each proposed token.

1. Normalize the known token's embedding and the preceding draft hidden state separately, concatenate them, and project back to the hidden size with `input_fc`. The first step uses the fused target features at the last context position as its state.
2. With the default `loop_mode=full`, run the same stack of `num_layers` layers `num_loops` times. Other modes repeat only attention or the FFN within each physical layer. Each repeat updates the hidden state at the same position and reuses that sublayer's weights and normalization parameters.
3. After the last loop, predict one token with the trainable low-rank output head. Pass the token and hidden state to the next autoregressive step.

The token/state fusion layer sits outside the shared decoder stack. Use a LEAGLE checkpoint for warm starts. The current decoder supports Qwen3 and uses the same hidden size for draft and target.

Token-by-token autoregressive checkpoints support continued training and evaluation. To reproduce or resume a checkpoint trained with the retired `latent_rollout=true` mode, use commit `067f011`.

## Depth, loops, and prediction steps

| Parameter             | Meaning                                                            | Example default |
| --------------------- | ------------------------------------------------------------------ | --------------- |
| `--num-layers`        | Physical decoder layers with independent parameters                | 1               |
| `--num-loops`         | Stack or selected-sublayer repeats per token                       | 1               |
| `--ttt-steps`         | Total number of supervised token positions per training trajectory | 7               |
| `--leagle-block-size` | Tokens predicted together in one decoder call                      | 1               |

With full-stack looping, the effective decoder depth is `num_layers × num_loops`, excluding the fusion layer and output head. Each additional loop increases compute and reuses the same decoder parameters. For sublayer looping, count attention and FFN calls separately.

Each logical attention call has a separate draft KV history. The target context stays fixed throughout the rollout. With the default shared decoder, backpropagation covers every loop and decoder step.

### DAL with independent decoders for successive draft positions

The [offline TTT schedule](../../../examples/train/hs_compression/README.md) defaults to a chain of one to seven independent decoder stacks, fusion layers and low-rank output heads for new runs. Use `INDEPENDENT_DECODERS=0` to share a single decoder. Setting only `INDEPENDENT_DECODERS=1` gives each position a decoder while sharing fusion and output layers.

By default, `COPY_PREVIOUS_DECODER=1` initializes each new position from its predecessor. Use `COPY_PREVIOUS_DECODER=0` in either offline script or `--no-copy-previous-decoder` on the CLI to initialize the new decoder and any position-specific fusion layers and low-rank head from scratch. The seed depends on the run seed and the new position. Existing weights are preserved. This choice has no effect when resuming or fine-tuning at the same horizon.

With the default `JOINT_ON_GROWTH=1`, stage 2 trains both decoders, stage 3 trains all three, and so on. Each stage sums the losses of all current positions. Gradients flow back through the draft states and synthetic KV. All decoders and their position-specific layers train together. Shared fusion layers and shared heads stay frozen after stage 1. Set `JOINT_ON_GROWTH=0` to train only the new position on its own loss. Both modes log metrics across the rollout.

Each stage starts with a fresh optimizer and schedule at the configured base learning rate. With `RESUME=1`, completed stages supply their weights even if their training mode differs. An interrupted stage must retain the saved training mode to restore the optimizer.

Independent decoders require block size 1. They support the standard vocabulary head and the low-rank main head. Auxiliary candidate training and loop hidden-state alignment are disabled. The prefix is teacher-forced during training and autoregressive during evaluation. Each step retains the synthetic KV from earlier steps but projects the verified prefix with its own weights. With `K` positions and `D` physical layers per decoder, the checkpoint and verified-prefix cache contain `K × D` layer sets.

`INDEPENDENT_FUSION=1` gives each position its own target feature projection, token/state projection and draft RMSNorm layers. Step 1 starts from its own fused target context. Later steps receive the preceding draft state and read their own projections of the original verified features. With prefix caching, only newly verified features go through these projections.

`INDEPENDENT_HEADS=1` gives every position its own `down_proj` and `up_proj`. The schedule selects this layout automatically for fresh independent-fusion models using the low-rank main head. For the same configuration on the training CLI, pass `--independent-decoders --independent-fusion --independent-heads`. The first head keeps the original `candidate_head.*` keys. Later heads use `step_heads.0.*`, `step_heads.1.*` and so on. Training and inference score each token with the corresponding pair of projections. The embedding, original dense vocabulary matrix and teacher stay frozen. `LEAGLE_SHARE_OUTPUT_HEAD` applies only to the frozen dense matrices.

Use `INDEPENDENT_HEADS=0` to share the low-rank head trained in stage 1. Leave the switch unset when loading an existing checkpoint to inherit its layout. Older checkpoints without `independent_heads` use a shared head. A one-position independent decoder with a low-rank main head can enable independent heads when starting a new run. Multi-position checkpoints and optimizer resumes retain their saved layout.

Set `JOINT_EPOCHS=1` to append one extra joint epoch after TTT=7. This setting defaults to 0 and is independent of `JOINT_ON_GROWTH`. For a standalone joint run, use `--leagle-joint-training` with `--from-pretrained`, `--no-resume-from-checkpoint` and a new save directory. Keep the same multi-step horizon or increase `--ttt-steps` by exactly one, including from 1 to 2. The training mode is saved with the optimizer state and run configuration. It does not change the inference architecture.

The offline evaluator defaults to the saved `num_step_decoders` and allows shorter proposal lengths. For shorter requests it caches prefix projections only for the requested decoder positions. Use the repository's LEAGLE evaluator for these checkpoints. Native vLLM serving for this layout is not implemented.

### Block autoregressive drafting

Set `LEAGLE_BLOCK_SIZE` to the number of tokens to predict together. The total token budget is `TTT_STEPS` for training and `SPEC_TOKENS` for evaluation. A round uses `ceil(budget / block_size)` decoder calls. The final call predicts just the remaining tokens. For a budget of 7, widths 1, 2 and 3 produce seven single-token calls, `2+2+2+1` and `3+3+1`, respectively.

Width 1 preserves the original AR model. For a wider block the first position uses the original decoder output. A shared down projection, SiLU and offset-specific up projections predict residuals for subsequent positions in parallel. The bottleneck width is `min(256, hidden_size)`. The final norm and vocabulary head are shared across positions. Inference scores all positions of a block together. Training retains per-token target alignment, masking, loss decay and metrics, including when the loss is chunked.

The next decoder call consumes the last predicted state and the previous block's token embeddings, averaged with weights 1 through the block width in chronological order. Teacher forcing supplies these tokens only after the entire block has been predicted. Inference feeds back the sampled tokens. Each block adds one draft KV entry per logical attention visit. RoPE and the sliding window use token offsets, so the decoder positions for `3+3+1` advance by 0, 3 and 6 from the anchor. Optional intermediate-loop supervision applies at the start of each block.

For a second training stage, run the following commands from the repository root in separate terminals. Use a trained token AR checkpoint and a fresh output directory.

```bash
# Terminal 1
DRAFT_MODEL=/path/to/ar/checkpoints/checkpoint_best TTT_STEPS=7 \
OUTPUT_DIR=./output/leagle_k7_b3 bash examples/train/leagle_qwen3_4b_700k/server.sh

# Terminal 2
DRAFT_MODEL=/path/to/ar/checkpoints/checkpoint_best TTT_STEPS=7 LEAGLE_BLOCK_SIZE=3 \
OUTPUT_DIR=./output/leagle_k7_b3 bash examples/train/leagle_qwen3_4b_700k/train.sh
```

This loads the original weights before initializing the new residual head and trains the backbone and block head together with fresh optimizer state. A fresh model can also use this option directly. Training width must be in `[1, TTT_STEPS]`. Resuming a run keeps its saved width. The trained width is saved in `config.json` as `leagle_block_size` and in the training recipe. Older LEAGLE checkpoints default to 1.

Offline evaluation inherits the trained width. To compare against narrower blocks, run each width in a separate output directory. No retraining is required for this comparison.

```bash
for width in 3 2 1; do
    DRAFT_MODEL=./output/leagle_k7_b3/checkpoints/checkpoint_best \
    SPEC_TOKENS=7 LEAGLE_BLOCK_SIZE="$width" TEMPERATURE=0 DATASETS=gsm8k \
    OUTPUT_DIR="./output/leagle_k7_b3/eval_b$width" \
    bash examples/evaluate/leagle_qwen3_4b_700k.sh
done
```

The maximum inference width is the trained width. A smaller width changes the feedback schedule and may change acceptance. Width 1 uses the fine-tuned backbone, which may differ from the original AR weights. Compare the original checkpoint separately. These options apply to the repository's LEAGLE trainer and offline evaluator.

For an initial comparison, use `(layers, loops)` = `(1,1)`, `(2,1)`, `(4,1)`, `(1,2)`, `(1,4)`, and `(2,2)`. The configurations `(4,1)`, `(1,4)`, and `(2,2)` have the same effective depth and vary the degree of weight sharing. Train a separate `(5,1)` model for comparison with five-layer DSpark. Training FLOPs and measured latency can differ even at equal effective depth.

### Sublayer looping

Set `LOOP_MODE=full|attn|ffn` (CLI `--loop-mode`) to choose the loop. For D physical layers and R repeats, write the attention and FFN updates as `A_i(h)=h+Attention_i(Norm_i(h))` and `F_i(h)=h+FFN_i(Norm_i(h))`.

| Mode             | Execution order                                         | Attention calls / draft KV histories | FFN calls |
| ---------------- | ------------------------------------------------------- | ------------------------------------ | --------- |
| `full` (default) | Repeat the entire stack `[A₁ F₁ A₂ F₂ … Aᴅ Fᴅ]` R times | D×R                                  | D×R       |
| `attn`           | `A₁^R F₁ A₂^R F₂ … Aᴅ^R Fᴅ`                             | D×R                                  | D         |
| `ffn`            | `A₁ F₁^R A₂ F₂^R … Aᴅ Fᴅ^R`                             | D                                    | D×R       |

Each call reapplies normalization, the sublayer, and the residual update to the latest hidden state. FFN repeats do not append KV. Attention repeats keep separate draft KV histories for each `(physical layer, attention repeat)`. Target features stay fixed, so repeats of a physical layer can reuse its target KV when the existing reuse option is enabled. The three modes are equivalent at R=1. Training and inference use the same execution order and support SDPA, activation checkpointing, chunked loss, candidate heads, static KV caches, and KV reuse across speculative rounds. Sublayer repeats run inside one physical layer call, preserving FSDP's layer wrapping boundaries.

The model saves `loop_mode` in `config.json`, and the training YAML records it in the `draft` group. Older checkpoints that omit the field default to `full`. The CLI rejects changes to the mode when loading a checkpoint. Resumed training and second-stage candidate-head training inherit the saved architecture. Offline evaluation reads the mode from the checkpoint and records `loop_mode`, `attention_depth`, and `ffn_depth`. The existing `effective_depth=D×R` field reports the greater of the attention and FFN depths. For sublayer loops, the table above gives the exact number of calls to each.

```bash
# Run in separate terminals. Set LOOP_MODE=attn in both to test attention loops.
NUM_LAYERS=1 NUM_LOOPS=3 LOOP_MODE=ffn bash examples/train/leagle_qwen3_4b_700k/server.sh
NUM_LAYERS=1 NUM_LOOPS=3 LOOP_MODE=ffn bash examples/train/leagle_qwen3_4b_700k/train.sh
```

`full` keeps the original default output directory. The `attn/ffn` modes add `_attn/_ffn`, respectively, after `_rR` in the directory name so that different architectures write to separate runs. An explicit `OUTPUT_DIR` takes precedence and must match between server and trainer.

## Training

New LEAGLE drafts use a SlimSpec-style low-rank main output head. The decoder and both projections train together with the configured main loss. Leave `CANDIDATE_HEAD_RANK` blank or omit `--candidate-head-rank` to use `max(1, hidden_size // 8)`. Qwen3-4B has hidden size 2560, so its default rank is 320. To override it, set `CANDIDATE_HEAD_RANK=192` or pass `--candidate-head-rank 192`. Warm starts and resumes inherit the saved head and rank.

Run the scripts from the repository root. The Qwen3-4B example uses the prepared 700k-row dataset, five epochs, seed 42, packed length 3072, training fraction 0.9 and seven rollout steps. It defaults to the full vocabulary (`DRAFT_VOCAB_SIZE=151936`), NPUs 0–1 for the target service, NPUs 2–7 for training and port 8003. Set model and data paths for your host.

Switching vocabulary size reuses the preprocessed data. At startup, the data directory must contain `token_freq.pt` or the size-matched maps `t2d-151936.npy` and `d2t-151936.npy`. A 32K map cannot supply a full-vocabulary run. New runs use a separate `fullvocab` output directory. To repeat the 32K comparison, set `DRAFT_VOCAB_SIZE=32000` and choose a separate `OUTPUT_DIR`.

All draft layers in the Qwen3-4B presets use full causal attention. The launchers derive `--full-attention-indices 0 ... D-1` from `NUM_LAYERS` and use the same setting for each loop. Attention can read the entire visible prefix. The mask excludes future target features, other documents, and other training trajectories.

The online Qwen3-4B LEAGLE launcher and the [offline HS launchers](../../../examples/train/hs_compression/README.md) default to `MAX_ANCHORS=3072`, `NUM_WORKERS=16` and `PREFETCH_FACTOR=4` on new runs. After shifting, each pack uses all supervised, non-padding start positions up to the anchor limit. If more positions qualify, it samples without replacement. Every TTT step reuses those anchors, and each trajectory can read its original target prefix. An anchor can fall at the end of a document. Later steps receive supervision only where their target position is supervised and belongs to the same document. Validation uses the same limit with a separate fixed seed, so the same input batch yields the same anchors.

Set `MAX_ANCHORS=0` to use every eligible position for training and validation. When invoked directly, the LEAGLE training CLI defaults `--max-anchors` to `0`. The YAML field is `train.data.max_anchors`. The launcher inherits the saved setting on resume unless `MAX_ANCHORS` is explicitly set.

For new LEAGLE drafts, the Qwen3-4B training script uses full attention by default (`SLIDING_WINDOW=0`). Set a positive window in tokens to enable sliding window attention (SWA) on every draft layer. The target model and TTT step count stay unchanged. This example uses a 2048-token window and requires the target service to be running.

```bash
SLIDING_WINDOW=2048 OUTPUT_DIR=./output/leagle_swa2048 bash examples/train/leagle_qwen3_4b_700k/train.sh
```

`RESUME=1` and `DRAFT_MODEL` keep the saved attention settings. Use a new output directory for each experiment. With the training CLI, pass `--sliding-window 2048` and omit `--full-attention-indices` for SWA on all layers.

### Qwen3-4B training recipe

Start the target service in one terminal and wait for it to report ready. Start training in another terminal. The trainer runs in the background with `nohup` and prints its PID and log path. The service stays in the foreground until stopped with Ctrl+C.

The preset uses AdamW with peak LR `6e-4`, betas `(0.9, 0.999)`, zero weight decay and max gradient norm `1.0`. Its cosine schedule has a 4% warmup. The loss combines `0.1 CE + 0.9 TV`.

LEAGLE takes its optimizer, loss, and schedule from the DSpark recipe. It retains its own depth, loop count, full vocabulary, target feature layers, and 5 epochs. It omits DSpark's Markov head, confidence head, and their auxiliary losses. `training-recipe=upstream` keeps vocabulary-size-specific caches and hidden-state recovery. The explicit `legacy` loss uses DSpark's CE and TV implementations. Both models use SDPA regardless of the loss implementation. [`train_dspark.sh`](../../../examples/train/qwen3_4b_bestarch/train_dspark.sh)

The LEAGLE Qwen3-4B launcher defaults to DDP for new multi-device runs, with `FSDP_SHARD=0` and `ACTIVATION_CHECKPOINTING=0`. Set the corresponding environment variable to enable sharding or activation recomputation on a new run. Resumed runs read these two settings from the original `run.yaml`. LEAGLE recomputes all shared loops within each physical layer. FSDP also shards by physical layer. Memory use and speed still require validation on the target NPU cluster.

For new runs, environment variables can override `LR`, `WEIGHT_DECAY`, `ADAM_BETA1`, `ADAM_BETA2`, `MAX_GRAD_NORM`, `LOSS_FN`, `LOSS_IMPLEMENTATION`, `EPOCHS`, `SEQ_LENGTH`, `SEED`, `TTT_STEPS`, `TTT_STEP_LOSS_DECAY`, and scheduler settings. `LOSS_FN` accepts weighted JSON, for example `'{"ce":0.1,"tv":0.9}'`. Give each changed recipe a new `OUTPUT_DIR` and use that directory for the service as well.

The launchers use `python -m torch.distributed.run` and put the checkout first on `PYTHONPATH` so that training imports the local source ahead of any installed version of `speculators`. Set `PYTHON=/path/to/env/bin/python` to choose an interpreter. Both the module entry point and `scripts/train.py` accept `--adam-beta1`, `--adam-beta2`, and `--max-grad-norm`. The last flag uses hyphens throughout.

```bash
# Print the resolved command without connecting to a service, loading models, or creating training output.
DRY_RUN=1 NUM_LAYERS=2 NUM_LOOPS=2 \
bash examples/train/leagle_qwen3_4b_700k/train.sh

# Resume a stopped run. First restart server.sh with the same OUTPUT_DIR.
RESUME=1 OUTPUT_DIR=./output/leagle_qwen3_4b_700k_5ep_d2_r2_fullvocab_5hs \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

`RESUME=1` reads the original architecture, loss, LR, optimizer (including betas), gradient clipping, scheduler, and memory settings from `checkpoints/run.yaml` in that directory, then loads the latest training progress. This preserves the saved recipe, subject to the explicit launcher overrides documented below. Older YAML files that omit betas or gradient clipping use the historical defaults `(0.9, 0.999)` and `1.0`. Older Muon runs continue with Muon. To switch to the new recipe, use a new output directory. Resuming retains all epoch checkpoints and permits updates to the service port and output path. The script rejects a second trainer if a live training PID already owns the directory. If an earlier version deleted `run.yaml`, reconstruct the configuration from the original command before resuming.

By default the trainer saves every epoch (`checkpoints/0` through `checkpoints/4` for five epochs) and maintains `checkpoint_best` by validation loss. The epoch with the lowest loss may differ from the one with the longest acceptance length. Evaluate each epoch on an independent validation set to compare them. Explicitly enabling `--save-best` cleans up old numbered checkpoints and keeps `run.yaml`, `train_command.txt`, patches, and recovery data.

The default uses a single Qwen3 draft layer, one loop and full attention. To isolate the effects of looping, keep the target layers, optimizer, loss and schedule fixed.

```bash
# LEAGLE, terminal 1: start the target feature service.
bash examples/train/leagle_qwen3_4b_700k/server.sh

# LEAGLE, terminal 2: start training once the service is ready.
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

The default output directory is `output/leagle_qwen3_4b_700k_5ep_d1_r1_fullvocab_5hs/`. Training logs go to `logs/` and checkpoints to `checkpoints/`. The service passes `--provenance-dir` to vLLM and stores its reproducibility artifacts in `server/<timestamp>_<PID>/` under the run directory. Training writes `train_command.txt` and `speculators.patch` to `checkpoints/`. Include the artifacts from both locations when publishing results. Existing runs keep their original vocabulary and feature layers. To resume one, explicitly set the same original `OUTPUT_DIR` for the service and trainer, and match the service's auxiliary layer list to the original `run.yaml`. The trainer reads the recipe from that file.

Set `MODEL`, `OUTPUT_DIR`, `VLLM_PORT`, `NUM_LAYERS` and `NUM_LOOPS` consistently for both scripts. The auxiliary target layers `[1,9,17,25,33]` supply the draft features. The service appends slot 36 for teacher supervision. Assign disjoint devices to `VLLM_NPUS` and `TRAIN_NPUS`. For another experiment, give both scripts the same fresh `OUTPUT_DIR`.

To test another depth and loop count, set both variables in each terminal.

```bash
NUM_LAYERS=2 NUM_LOOPS=3 bash examples/train/leagle_qwen3_4b_700k/server.sh
NUM_LAYERS=2 NUM_LOOPS=3 bash examples/train/leagle_qwen3_4b_700k/train.sh
```

The unified entry point accepts `--speculator-type leagle --num-layers D --num-loops R --loop-mode full --ttt-steps 7`. The corresponding YAML fields belong to the `draft` and `loss` groups. Checkpoints store `num_loops` and `loop_mode`, and continued training requires the saved values.

Training reuses token IDs and loss masks from the preprocessed data without regenerating responses. The training launchers report proxy metrics for acceptance length. See the evaluation sections below for measurements from generated sequences.

Training uses `shift_batch` alignment and ground-truth-token TTT. Token inputs come from the dataset, while the draft predicts its own hidden state at each step. Each trajectory can attend to target KV only within its starting prefix throughout the rollout. The loss excludes predictions across packed document boundaries or padding.

### Finetune a saved LEAGLE draft at a longer rollout length

To extend a seven-token draft to 15 tokens, set `DRAFT_MODEL` to a trained LEAGLE checkpoint and `TTT_STEPS=15`. Use the same verifier and output directory in both terminals. The target server reads the feature layers from the source draft. Run each command from the repository root.

```bash
# Terminal 1
DRAFT_MODEL=/path/to/leagle/checkpoints/4 TTT_STEPS=15 \
OUTPUT_DIR=./output/leagle_qwen3_4b_finetune_ttt15 \
bash examples/train/leagle_qwen3_4b_700k/server.sh

# Terminal 2
DRAFT_MODEL=/path/to/leagle/checkpoints/4 TTT_STEPS=15 \
OUTPUT_DIR=./output/leagle_qwen3_4b_finetune_ttt15 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

The new run loads the draft weights in FP32 for optimization and uses BF16 autocast for the forward pass. It inherits the source decoder, loops, output head and vocabulary mapping. AdamW, the scheduler and the epoch/step counters start fresh. `TTT_STEPS` sets both the training horizon and the greedy proposal length saved in the new checkpoint. Omitting it inherits the source proposal length.

After the finetune has saved a training checkpoint, its output directory is sufficient to locate the draft for both launchers. Keep the verifier and training data available. From the repository root, run the following commands in separate terminals.

```bash
# Terminal 1
RESUME=1 OUTPUT_DIR=./output/leagle_qwen3_4b_finetune_ttt15 \
bash examples/train/leagle_qwen3_4b_700k/server.sh

# Terminal 2, once the server is ready
RESUME=1 OUTPUT_DIR=./output/leagle_qwen3_4b_finetune_ttt15 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

The server reads the feature layers from the selected training checkpoint. The trainer restores its weights, optimizer, scheduler and training position. `checkpoints/run.yaml` keeps the original `from_pretrained` path for provenance and supplies the training horizon even for older exports.

### Intermediate-loop hidden-state alignment

Enable auxiliary supervision with `LEAGLE_LOOP_HS_LOSS=1` or `--leagle-loop-hs-loss`. It is off by default. In `full` mode the loss branches from the output of each of the first R−1 passes through all D decoder layers. Each branch computes the MSE between `model.norm(draft_hidden)` and `verifier_norm(teacher_last_hidden)`, using FP32 for the comparison and reduction. The teacher branch is detached. The next loop receives the original hidden state and KV, and intermediate supervision requires no vocabulary projection. The usual CE, TV, or KL main loss is computed after the final layer.

In `attn/ffn` modes, supervision uses the residual outputs of the first R−1 repeats of the selected sublayer in each physical layer, averaged over D×(R−1) supervision points. In `attn` mode these points precede the FFN. In `ffn` mode they follow the FFN residual update. Both modes use the same final-layer teacher target. They constrain the representation to different degrees, so measure their effect on acceptance length experimentally. All three `LOOP_MODE` settings leave hidden-state supervision off unless explicitly enabled.

The auxiliary term averages over hidden dimensions and valid positions, then over intermediate supervision points. The total is a weighted sum across TTT steps using `TTT_STEP_LOSS_DECAY`. At TTT step s, draft position i aligns with teacher position i+s, following the same target mask, document boundaries, and end-of-sequence rules as the token loss. The total loss is `main_loss + LEAGLE_LOOP_HS_LOSS_WEIGHT × loop_hs_loss`. The default weight of `0.1` is an experimental starting point. A zero weight or `NUM_LOOPS=1` skips the auxiliary branch. Activation checkpointing also recomputes this MSE branch to avoid retaining the FP32 difference tensor for every loop.

```bash
# Set the same NUM_LAYERS, NUM_LOOPS, and OUTPUT_DIR on the server.
NUM_LAYERS=1 NUM_LOOPS=4 \
LEAGLE_LOOP_HS_LOSS=1 LEAGLE_LOOP_HS_LOSS_WEIGHT=0.1 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

Both settings belong to the training YAML's `loss` group and appear in `run.yaml` and the recorded launch command. The model `config.json` and weights omit them. They are independent of the SAFE and NUMERICAL optimization groups. The 4B launcher passes both settings on new runs and on resume, defaulting to disabled with a weight of `0.1`. To resume an experiment that used this loss, supply `LEAGLE_LOOP_HS_LOSS=1` and the original weight again. This supervision trains the draft backbone and is incompatible with `--candidate-head-only`.

Validation uses the same auxiliary objective. `loss` includes the weighted auxiliary term, `draft_loss` reports the main loss, and `loop_hs_loss` reports the auxiliary loss before weighting. The logger aggregates the intermediate points into a single metric. With supervision enabled, `checkpoint_best` still uses total validation loss. Measure acceptance length separately. Enabling the auxiliary term changes the definition of total loss, so the two totals alone cannot establish which model performs better.

### Training and validation metrics

By default, LEAGLE reports the same compact metrics as DSpark. These replace the per-position `loss_i`, `ce_loss_i`, `tv_loss_i`, and duplicate `full_acc_i` / `cond_acc_i` logs. Training uses the same objectives, step weights, and gradients.

| Metric                              | Definition                                                                                                                    |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `loss`                              | Weighted sum across TTT steps in shared or joint training. Freezing earlier decoders uses only the newest step.               |
| `position_0_loss` … `position_6_loss` | Independent decoders only. Main loss for each position, including TTT decay, even for frozen positions.                       |
| `mean_position_loss`                | Independent decoders only. Equal-weight mean of the position losses over supervised rank, batch and position combinations.    |
| `full_acc`                          | Argmax match rate across all valid prediction positions, weighted by their counts.                                            |
| `position_0_acc` … `position_6_acc` | Independent argmax match rate at each prediction step. Position 0 predicts the first draft token.                             |
| `eal`                               | Mean over trajectories of one plus the number of consecutive argmax matches from the start.                                   |
| `accept_len`                        | Mean over trajectories of `1 + Σᵢ ∏ⱼ≤ᵢ αⱼ`, where `α` is the probability overlap between the draft and teacher distributions. |

Each trajectory starts at a supervised position. A gap in the mask, a document boundary, or the end of the sequence terminates its accepted prefix. At TTT=7 both length metrics have an upper bound of 8. A trajectory with fewer than seven remaining positions can match at every step and still score below 8. The trainer sums numerators and denominators across ranks before taking the mean. An empty mask contributes no length samples. Probability overlap is computed in token chunks using FP32 probabilities, without retaining a full-sequence probability tensor or its gradient graph.

The LEAGLE training launcher defaults to `LOG_FREQ=10` and computes training acceptance length, accuracy, and candidate recall only on logging steps. Validation computes all metrics on every batch. Set `LOG_FREQ=1` to collect metrics at every step, including on resume. Every step still computes the same main loss and candidate KL and updates the parameters. Steps that skip metrics omit candidate recall from the log. Direct model calls collect metrics by default, and the trainer passes `collect_metrics` according to the logging frequency.

Set `PROFILE_FREQ=10` to sample the trainer's per-stage timings on new or resumed runs. An empty setting inherits the configuration (off for new runs), and `0` explicitly disables profiling. The logs report `fetch_ms`, `fwd_ms`, `bwd_ms`, and `opt_ms` for data fetch, forward, backward, and the optimizer step. Sampled steps synchronize the device and add overhead. For throughput comparisons, disable profiling, skip warmup, and use the same data, device count, and compute settings.

When LEAGLE recognizes the TV loss implementation, it obtains `1 - TV` directly from its per-position results for acceptance metrics, avoiding a second full-vocabulary softmax. Other objectives and custom losses use the original probability-overlap computation. Only a detached per-position vector is retained, preserving the loss, mask, weights, and backward graph. Training also reuses draft and target argmax values across metrics. Before each forward pass, the trainer releases gradients from the previous step to reduce overlap between activations and gradient storage while preserving the optimizer update order.

For logging and validation, the trainer groups scalar metrics by device and dtype and copies each group to the CPU in one transfer. This avoids repeated per-metric `.item()` calls and preserves integer counts and floating-point precision. Validation still accumulates batches on the CPU in their original order. Each step reads the local supervision flag and the number of active ranks together after the cross-rank reduction, preserving gradient scaling and the rules for skipping empty supervision. Steps that skip logging also skip creation of error-count tensors needed only for logs.

Training metrics use `train/…` and validation metrics use `val/…_epoch`. Both length metrics are teacher-forced proxies. Offline generation reports the measured `acceptance_length`. The current full-vocabulary launchers use the full teacher distribution for these statistics. Earlier reduced-vocabulary runs use the pruned and renormalized teacher distribution, so their acceptance-length values are on a different basis. `checkpoint_best` continues to use validation loss.

### Training optimization groups

The Qwen3-4B `train.sh` enables both optimization groups by default. On fresh and resumed runs, the script passes both group settings, both cache budgets and both chunk sizes. Unset or empty environment variables select the script defaults.

| Environment variable             | CLI                                                                        | Options controlled                                                                                                                                                                                                                                                                                                                            |
| -------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LEAGLE_SAFE_OPTIMIZATIONS`      | `--leagle-safe-optimizations` / `--no-leagle-safe-optimizations`           | Teacher cache, caching supervised positions, reuse of teacher cache hit/miss indices, reuse of frozen output weights cast by autocast within a batch, selective checkpointing, mask caching, FSDP forward parameter retention, sharing identical frozen output heads, and DDP gradient bucket views                                           |
| `LEAGLE_NUMERICAL_OPTIMIZATIONS` | `--leagle-numerical-optimizations` / `--no-leagle-numerical-optimizations` | Training KV reuse, sparse attention, chunked loss, output projection at supervised positions, candidate chunk alignment, candidate gradient accumulation with addmm, shared loss normalization, streaming main-loss gradients, batched DDP gradient copies, and the choice between streaming and recomputation in the candidate backward pass |

In CPU comparisons, `SAFE` options introduced no additional gradient differences relative to the same computation with their prerequisites active. NPU kernels can still differ elementwise. Shared normalization and streaming main-loss gradients belong to the numerical group because their FP32 implementations change the order of operations. Both fall back to the reference computation in BF16.

- Set a group to `1` to enable members whose prerequisites are met, or `0` to disable the group. The group setting takes precedence over individual CLI flags and member values in older YAML files, regardless of argument order.
- To control members individually, invoke the training CLI directly, set the group to `null` in the YAML and set the individual options. In the 4B script, an empty group environment variable selects the default of `1`.
- The safe group only activates options whose prerequisites are already enabled. Teacher caching and frozen output-weight cast reuse require a chunked head. Selective checkpointing and mask caching require sparse attention. Options that depend on activation checkpointing or FSDP are skipped when the corresponding feature is off.
- Explicitly disabling the numerical group also disables teacher caching, which would implicitly enable chunking, and both options that depend on sparse attention. This applies even with the safe group enabled. Disabling chunked loss can substantially increase device memory usage.
- With auxiliary reranking enabled, numerical mode `0` selects `LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE=1` for slower native backward recomputation. Mode `1` selects streaming candidate gradients and enables candidate addmm and chunk alignment. The default low-rank main head uses native autograd. Head creation, layer and loop counts, learning rate and the loss recipe are configured independently.

Training records the resolved member and group settings in `run.yaml`. **These settings add no model fields to `config.json` or weights to the checkpoint.** When initializing from a full checkpoint, training resolves the settings again based on the candidate head actually present and updates the run record. Output-head sharing requires identical frozen weights. Sparse attention in the numerical group requires SDPA, and each loss optimization supports a specific set of built-in losses. The evaluation script controls offline evaluation separately. Common improvements such as less frequent logging and metric reuse apply independently of either training group.

```bash
# Enable only the safe group. Disabling numerical optimizations and their dependencies can increase memory use.
LEAGLE_SAFE_OPTIMIZATIONS=1 LEAGLE_NUMERICAL_OPTIMIZATIONS=0 \
bash examples/train/leagle_qwen3_4b_700k/train.sh

# Enable both groups where applicable. Check numerical differences and speedup on the target NPU.
LEAGLE_SAFE_OPTIMIZATIONS=1 LEAGLE_NUMERICAL_OPTIMIZATIONS=1 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

### Individual training and evaluation optimizations

Layer count, loop count and TTT length can be configured independently of these switches. The reference and optimized training paths use the same TTT recurrence, supervision and metrics. Disabling the switches selects the reference computation. The individual defaults below apply to direct training CLI use with the groups unset. The 4B script resolves individual options from the group settings and runtime conditions described above. Inference optimizations default to off for each evaluation.

| Stage      | Script environment variable (set to `1` to enable) | CLI option                             | Behavior                                                                                                                                                                                                                        |
| ---------- | -------------------------------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Training   | `LEAGLE_REUSE_TRAINING_KV`                         | `--leagle-reuse-training-kv`           | Project target KV once per physical layer inside the decoder forward pass and reuse it across TTT steps and shared loops, retaining gradients.                                                                                  |
| Training   | `LEAGLE_CHUNKED_LOSS`                              | `--leagle-chunked-loss`                | Project into the full vocabulary and compute the main loss in chunks. Backward recomputes each chunk's intermediates, avoiding storage of logits and probabilities for the full sequence.                                       |
| Training   | `LEAGLE_SPARSE_ATTENTION`                          | `--leagle-sparse-attention`            | For each query chunk, SDPA reads the target prefix and that chunk's trajectory, skipping KV from unrelated trajectories. Packed-document, padding and window boundaries still apply.                                            |
| Training   | `LEAGLE_CANDIDATE_GRAD_ADDMM`                      | `--leagle-candidate-grad-addmm`        | Accumulate candidate-head gradients directly with FP32 `addmm_`, avoiding a temporary `[V,R]` gradient matrix for each chunk. Requires a candidate head.                                                                        |
| Training   | `LEAGLE_TEACHER_CACHE`                             | `--leagle-teacher-cache`               | Cache teacher probabilities and labels within the memory budget for the current forward pass. Reuse them across TTT steps and during backward recomputation.                                                                    |
| Training   | `LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS`                 | `--leagle-cache-frozen-head-weights`   | Reuse BF16/FP16 casts of frozen FP32 output weights within the current forward and backward passes of chunked loss. Parameters and checkpoint contents stay the same.                                                           |
| Training   | `LEAGLE_CACHE_TEACHER_INDICES`                     | `--leagle-cache-teacher-indices`       | Build teacher cache hit/miss indices once per TTT step and reuse them during backward recomputation for each chunk. Requires a teacher cache.                                                                                   |
| Training   | `LEAGLE_DDP_GRADIENT_AS_BUCKET_VIEW`               | `--leagle-ddp-gradient-as-bucket-view` | Store gradients as views into DDP communication buckets to reduce extra gradient storage. DDP only.                                                                                                                             |
| Training   | `LEAGLE_DDP_BATCHED_GRAD_COPY`                     | `--leagle-ddp-batched-grad-copy`       | Batch gradient copies into communication buckets and the associated divisions to reduce per-parameter dispatch. Requires a PyTorch version whose DDP supports this option.                                                      |
| Training   | `LEAGLE_MASKED_HEAD`                               | `--leagle-masked-head`                 | Project only supervised positions through the main output head. The candidate head also applies its own validity mask. Both retain the original normalization.                                                                  |
| Evaluation | `LEAGLE_SPARSE_CANDIDATES`                         | `--leagle-sparse-candidates`           | Retain candidate IDs and scores and sample from the candidate set. Acceptance probabilities and residual correction use the actual proposal distribution q. Rejection can still yield a target token outside the candidate set. |
| Evaluation | `LEAGLE_STATIC_KV`                                 | `--leagle-static-kv`                   | Preallocate verified-prefix KV for the request and rollout KV for each round and logical depth. Full attention can omit the all-true mask when the entire context is visible.                                                   |
| Evaluation | `LEAGLE_REUSE_ROLLOUT_BUFFERS`                     | `--leagle-reuse-rollout-buffers`       | Reuse rollout storage at each logical depth across rounds. Switching to an independent decoder still copies its prefix unless in-place step KV is enabled. Requires static KV and the default prefix-reuse setting.             |
| Evaluation | `LEAGLE_SHARED_ROLLOUT`                            | `--leagle-shared-rollout`              | Shared LEAGLE only. Combine attention projections, compute rotary embeddings for the draft positions in one call and reuse verified KV storage for single-visit attention.                                                      |
| Evaluation | `LEAGLE_INPLACE_STEP_KV`                           | `--leagle-inplace-step-kv`             | Write the short speculative suffix into each independent decoder's own verified KV buffer. Automatically enables static KV and rollout buffer reuse.                                                                            |
| Evaluation | `LEAGLE_FUSED_FFN`                                 | `--leagle-fused-ffn`                   | Combine the draft FFN gate and up projections. Use fused SwiGLU on supported Ascend installations.                                                                                                                              |
| Evaluation | `LEAGLE_FUSED_ADD_RMS_NORM`                        | `--leagle-fused-add-rms-norm`          | Fuse draft residual addition and RMSNorm on supported Ascend devices. Preserve the raw hidden state for feedback.                                                                                                              |
| Evaluation | `LEAGLE_FUSED_QK_ROPE`                             | `--leagle-fused-qk-rope`               | Fuse Q/K normalization and rotation for a single query in shared LEAGLE. Automatically enables shared rollout.                                                                                                                 |
| Evaluation | `LEAGLE_REUSE_DRAFT_PROBS`                         | `--leagle-reuse-draft-probs`           | Reuse the FP32 draft distribution for verification when sampling at positive temperature.                                                                                                                                      |
| Evaluation | `LEAGLE_SWA_WINDOW_KV`                             | `--leagle-swa-window-kv`               | Slice the visible SWA suffix and omit the mask for contiguous one-token steps.                                                                                                                                                 |
| Evaluation | `LEAGLE_SWA_RING_KV`                               | `--leagle-swa-ring-kv`                 | Use bounded mirrored SWA storage on eligible shared layers. Enables shared rollout, prefix buffer reuse and window slicing.                                                                                                    |
| Evaluation | `LEAGLE_DECODE_ATTENTION`                          | `--leagle-decode-attention`            | Try a single-query attention kernel on visible KV. Enables SWA window slicing.                                                                                                                                                 |
| Evaluation | `LEAGLE_FUSED_INPUT`                               | `--leagle-fused-input`                 | Combine the token lookup, embedding and state RMSNorms and concatenation in one Triton kernel.                                                                                                                                 |
| Evaluation | `LEAGLE_FAST_TEMP_ONE`                             | `--leagle-fast-temp-one`               | Use direct FP32 softmax at unit temperature for draft and target probabilities.                                                                                                                                                |
| Evaluation | `LEAGLE_FUSED_SAMPLING`                            | `--leagle-fused-sampling`              | Use a Triton softmax and exponential-race draw on supported draft rows. Enables probability reuse. The RNG stream can change.                                                                                                  |
| Evaluation | `LEAGLE_SKIP_PROB_DIAGNOSTICS`                     | `--leagle-skip-prob-diagnostics`       | Omit diagnostic probability vectors and vocabulary overlap while retaining observed acceptance counts and rejection correction.                                                                                                |
| Evaluation | `LEAGLE_REDUCE_HOST_SYNC`                          | `--leagle-reduce-host-sync`            | Read verification decisions together and skip the visibility check for known contiguous positions in full attention.                                                                                                            |

Each boolean CLI option also supports the corresponding `--no-leagle-…` form. Training records its switches in `run.yaml` and applies them at model invocation or trainer initialization. They add no weights to checkpoints. Evaluation records its switches in `eval_config.json` under `experimental_optimizations` and passes them to every evaluation worker.

`LEAGLE_LOSS_CHUNK_SIZE` / `--leagle-loss-chunk-size` sets the number of tokens per main output-head chunk. `LEAGLE_ATTN_CHUNK_SIZE` / `--leagle-attn-chunk-size` sets the number of queries per attention chunk. Both are **4096** in the 4B script and default to **128** in the training CLI. `CANDIDATE_HEAD_CHUNK_SIZE` separately controls auxiliary candidate KL and defaults to 32. Larger chunks change peak device memory and dispatch overhead. The chunked main loss currently supports built-in CE, TV, forward KL and their weighted combinations. Custom callables are unsupported. Backward recomputes chunks to reduce memory use, so speedup depends on the workload.

Sparse training attention requires `sdpa` and zero attention dropout. KV reuse requires RoPE frequencies that are independent of sequence length. Sparse candidates require a trained, enabled candidate head in the checkpoint and preserve the configured number of candidates. Static KV normally reserves capacity for the request length. Each round discards its synthetic draft cache and retains only the verifier-confirmed prefix. Irregular positions and multi-token SWA blocks still require an explicit mask.

The `trainer` configuration group holds the output-head options. `LEAGLE_TEACHER_CACHE` and `LEAGLE_MASKED_HEAD` automatically select the chunked output head and use `LEAGLE_LOSS_CHUNK_SIZE`. Enabling `LEAGLE_CHUNKED_LOSS` separately is optional. Teacher caching supports eager CE, TV, forward KL and their combinations. On CPU and NPU it also supports the script's default `legacy` implementation. On CUDA, set `LOSS_IMPLEMENTATION=eager` explicitly when using the cache. Unsupported fused or custom losses raise an error.

`LEAGLE_TEACHER_CACHE_MB` / `--leagle-teacher-cache-mb` is **4096 MiB per device** in the 4B script and defaults to **1024 MiB per device** in the training CLI. The budget covers resident FP32 teacher probabilities and int64 labels. Temporary projection, softmax and loss workspaces need additional memory. The cache holds a fixed prefix of the current batch that fits in the budget and computes the remaining positions in chunks. This avoids repeated LRU eviction during each full scan. The cache expires with the batch and does not persist across optimizer updates or checkpoints. A full-vocabulary FP32 probability tensor for a sequence of length 3072 occupies about 1.74 GiB. Leave room for workspaces when increasing the budget.

`LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS` applies to a chunked output head with frozen FP32 weights and BF16/FP16 autocast. DDP retains FP32 parameters, and autocast does not cache frozen parameters, so each small chunk and its backward recomputation can recast the whole vocabulary matrix. This option casts each distinct weight once per loss graph. Shared draft and teacher weights use a single cast. The head uses the original weights when they are already BF16, low-precision autocast is off, or the parameters are trainable. Cast reuse requires chunking to be enabled separately and ends with the batch. Each distinct output matrix needs an extra low-precision copy. For the full Qwen3-4B vocabulary, one copy takes about **742 MiB** and two unshared copies take about **1.45 GiB**, outside the teacher probability cache budget. FSDP with BF16 compute weights needs no such copy.

`LEAGLE_CACHE_TEACHER_INDICES` keeps lookup indices on the device when the cache covers every position, or when the masked head requests only supervised positions and the cache covers all of them. With partial coverage, the trainer reads an index vector on the host once per TTT step to plan hits and misses for all chunks. Contiguous prefix lookups use arithmetic slicing. The lookup metadata lives for one forward and backward pass and uses a small amount of memory outside the teacher probability cache budget.

Under DDP, the safe group enables `gradient_as_bucket_view` and the numerical group requests `batched_grad_copy`. The optimizer keeps its existing `zero_grad()` behavior and communication precision. Batched copies can change floating-point rounding during division, which places this option in the numerical group. At runtime, the trainer checks the installed PyTorch DDP signature, warns about unsupported options and records them as disabled in `run.yaml`. Group settings skip both options under FSDP. Explicitly enabling an individual DDP option together with FSDP raises an error. Non-distributed runs also disable DDP options and record the effective configuration.

`LEAGLE_DDP_BUCKET_CAP_MB` / `--leagle-ddp-bucket-cap-mb` accepts a positive integer bucket capacity in MiB. Leaving it empty on a fresh run uses PyTorch's default bucketing. Resumed runs inherit the saved value. Setting the numerical group to `0` restores the default bucketing to avoid changes in reduction order from custom buckets. Setting it to `1` preserves the requested capacity. The best size depends on how communication overlaps with backward. For example, start a new DDP run with the following settings.

```bash
FSDP_SHARD=0 LEAGLE_SAFE_OPTIMIZATIONS=1 LEAGLE_NUMERICAL_OPTIMIZATIONS=1 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

To try a different bucket size, add `LEAGLE_DDP_BUCKET_CAP_MB=64` to that command. Resumed runs recover the FSDP/DDP strategy from `run.yaml`. The script's `FSDP_SHARD` variable selects the strategy on fresh runs only. `PROFILE_FREQ=10` samples separate data-loading, forward, backward and optimizer timings. Profiling synchronizes the device, so restore `PROFILE_FREQ=0` to measure steady-state throughput. These controls work with or without a candidate head and preserve layer count, loop count, TTT length, loss and learning rate. The overall gain depends on the bottleneck on the target NPU.

The masked output head preserves the main loss's target-position mask, the candidate KL's joint source/target mask and the original denominator at each TTT step. The LEAGLE trainer sets `return_predictions=False` for all output heads. When metrics are off and teacher forcing is active, it skips unnecessary draft argmax operations. The chunked path also skips tail projections used only to fill out predictions. Logging and validation metrics still run as configured. Direct model calls return full predictions by default. Autoregressive training computes the predictions required for recurrence even when it does not return them. Empty supervision produces zero gradients and participates in distributed backward, preserving the distinction between a zero gradient and a missing one.

Candidate-gradient `addmm_` uses FP32 multiply-adds. The previous path rounded each chunk to BF16 before accumulating. This changes rounding while preserving KL, the mask and loss weights. Performance depends on the device's FP32 matrix multiplication throughput. Selecting valid positions can also incur dynamic indexing overhead. Compare both training numerics and elapsed time on the target NPU.

Rollout buffer reuse requires `LEAGLE_STATIC_KV=1` and is incompatible with `--no-draft-kv-reuse` and custom proposers. Each round discards the entire synthetic suffix, including states for accepted tokens, then writes new target-conditioned KV for the verified prefix. Separate requests have separate buffers.

For shared LEAGLE, `LEAGLE_SHARED_ROLLOUT=1` packs the existing Q, K and V weights in adjacent rows. Each draft step uses one projection and the newly verified prefix uses one K/V projection. With one layer, one loop and seven single-token steps, this reduces those linear calls from 23 to 8. The seven predictions remain autoregressive. Their rotary positions are known up front, so the model computes their embeddings together. As with fused FFN, the arithmetic can round differently on a given backend.

The evaluation CLI enables static KV with this option. With the default verified-prefix cache it also enables rollout buffer reuse. When a layer runs attention once per draft step, the rollout writes into the unused tail of that layer's prefix buffer without advancing the verified length. Multiple attention visits to the same layer use separate rollout buffers. With `--no-draft-kv-reuse`, the model projects the prefix once per layer within each round. All paths require fixed RoPE frequencies. For direct `draft.propose()`, call `draft.set_inference_optimizations(shared_rollout=True)`. For a request-local cached proposer, also set `reuse_rollout_buffers=True`.

```bash
DRAFT_MODEL=/path/to/shared-checkpoint SPEC_TOKENS=7 OUTPUT_DIR=./eval_leagle_shared \
TEMPERATURE=1 LEAGLE_REUSE_DRAFT_PROBS=1 LEAGLE_FUSED_ADD_RMS_NORM=1 \
LEAGLE_FUSED_QK_ROPE=1 LEAGLE_FUSED_FFN=1 LEAGLE_REDUCE_HOST_SYNC=1 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

The following three options default to off in the offline evaluator. They do not change training or the saved weights.

- `LEAGLE_REUSE_DRAFT_PROBS=1` stores the FP32 probabilities used to draw each draft token in a request-local buffer. Verification reads the same rows for acceptance, overlap statistics and rejection sampling from the positive part of `p - q`. A dense buffer needs four bytes per draft vocabulary entry per position, about 4.1 MiB for seven positions and 151,936 entries. Sparse reranking stores probabilities and target token IDs only for the candidates. Greedy decoding and custom proposers bypass this buffer. Direct calls to `draft.propose()` still return logits by default.
- `LEAGLE_FUSED_ADD_RMS_NORM=1` uses the Ascend `npu_add_rms_norm` operator between attention and the FFN. In full-loop mode with a single-token output it can also fuse the final FFN residual with the output norm. Both the raw and normalized states remain available for the checkpoint's feedback policy. Unsupported paths use the usual addition and RMSNorm.
- `LEAGLE_FUSED_QK_ROPE=1` enables shared rollout and uses one Triton kernel for the draft query and key heads, with distinct RMSNorm weights and NeoX rotation. The kernel requires a compatible Triton backend (Triton Ascend on NPU), one query token and head size 32, 64, 128 or 256. The verified context keeps its separate K/V projection. Unsupported single-token cases use PyTorch. Exclude the first compilation from steady-state timings and check low-precision results on the deployment device.

For DAL, `LEAGLE_INPLACE_STEP_KV=1` stores the speculative trajectory in the unused space after each independent decoder's verified prefix. The verified length advances only when target features arrive. If several attention loops visit a layer, each keeps its own short trajectory. This avoids copying the full prefix when changing decoders and avoids reserving another full-length rollout buffer per attention visit. Leave `LEAGLE_SHARED_ROLLOUT=0` for DAL.

`LEAGLE_FUSED_FFN=1` packs the existing gate and up weights into adjacent slices at evaluation setup. The original parameter names and checkpoint format are preserved. The draft uses one linear operation for both projections, then the activation and down projection. If the Ascend SwiGLU operator is unavailable, the configured activation and multiplication run separately. Fused arithmetic can change low-precision rounding. Training keeps the regular FFN path.

`LEAGLE_REDUCE_HOST_SYNC=1` reads acceptance and stop flags in one transfer for greedy verification. Sampled verification also checks proposal probabilities in that transfer. A sampled replacement or bonus token still needs its own stop check. Sliding windows retain their masks and caller-supplied positions keep the regular visibility checks by default.

For a shared decoder trained with sliding window attention, the following example enables the optional single-token paths. All seven switches default to zero. The checkpoint determines the window of each draft layer. The target keeps its full context.

```bash
DRAFT_MODEL=/path/to/shared-swa-checkpoint OUTPUT_DIR=./eval_leagle_swa \
SPEC_TOKENS=7 TEMPERATURE=1 LEAGLE_SWA_RING_KV=1 LEAGLE_DECODE_ATTENTION=1 \
LEAGLE_FUSED_INPUT=1 LEAGLE_FAST_TEMP_ONE=1 LEAGLE_FUSED_SAMPLING=1 \
LEAGLE_SKIP_PROB_DIAGNOSTICS=1 bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

- `LEAGLE_SWA_WINDOW_KV=1` includes the current draft key in the last W visible rows. With contiguous positions and block size one, the evaluator passes this suffix to attention without constructing a mask. Arbitrary position IDs use the regular mask unless the caller guarantees unit stride with `contiguous_positions=True`. Absolute RoPE positions are preserved.
- `LEAGLE_SWA_RING_KV=1` requires the native verified-prefix cache and shared weights. A mirrored ring keeps wrapped reads in chronological order. Each eligible K or V buffer holds at most `min(request capacity, 2 * W + draft budget)` rows. Only real target projections advance the verified cursor. Single-visit SWA layers use the ring when it saves space. Full-attention layers, repeated attention visits, short requests and unsupported layouts keep linear storage. If all layers use rings, the draft projects at most the largest window of verified states during prefill. This bound applies only to draft KV storage.
- `LEAGLE_DECODE_ATTENTION=1` selects single-query attention for eligible FP16/BF16 inputs, using Ascend `npu_incre_flash_attention` or CUDA SDPA with grouped-query support. Unavailable devices and kernels fall back to the configured backend. The Ascend path can read the ring in sequence-major layout. Some other strided slices need a contiguous copy.
- `LEAGLE_FUSED_INPUT=1` fuses the embedding lookup and two RMSNorms into the two halves of the input projection row. Each norm keeps its own weights and epsilon. The projection still uses the checkpoint's original linear layer.
- `LEAGLE_FAST_TEMP_ONE=1` skips the explicit maximum, subtraction and division at temperature one. Other temperatures keep the existing stable softmax path. `LEAGLE_FUSED_SAMPLING=1` uses blockwise FP32 softmax and exponential-race sampling for supported single-token draft rows. It retains the full sampled distribution for verification, including exact residual correction. A fixed seed may draw different tokens across implementations. Greedy decoding bypasses both sampling paths.
- The input and sampling kernels require a compatible Triton installation and fall back to PyTorch when unavailable. Warm up before benchmarking. Compare accepted tokens per round and elapsed time per generated token with the same data and checkpoint. Set `LEAGLE_SKIP_PROB_DIAGNOSTICS=0` to keep probability reports.

To compare the three options on the same independent-decoder checkpoint, run the offline evaluator twice with separate output directories. Use the same data, temperature and seed for both runs. These switches apply to the repository's offline evaluator.

```bash
DRAFT_MODEL=/path/to/independent-checkpoint OUTPUT_DIR=./eval_reference \
bash examples/evaluate/leagle_qwen3_4b_700k.sh

DRAFT_MODEL=/path/to/independent-checkpoint OUTPUT_DIR=./eval_optimized \
LEAGLE_INPLACE_STEP_KV=1 LEAGLE_FUSED_FFN=1 LEAGLE_REDUCE_HOST_SYNC=1 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

The 4B script's group switches enable the following training optimizations when their prerequisites are met. Training continues to use `--on-generate delete` and removes hidden-state files after use, so there is no on-disk data cache across epochs.

| Stage                   | Script environment variable (set to `1` to enable) | CLI option                                | Behavior                                                                                                                                                  |
| ----------------------- | -------------------------------------------------- | ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Training                | `LEAGLE_FSDP_KEEP_FORWARD_PARAMS`                  | `--leagle-fsdp-keep-forward-params`       | Retain gathered decoder parameters after forward to reduce repeated all-gathers across TTT steps and loops.                                               |
| Training                | `LEAGLE_TEACHER_CACHE_SUPERVISED`                  | `--leagle-teacher-cache-supervised`       | Prioritize supervised positions when filling the teacher cache so a fixed sequence prefix does not consume the entire budget. Requires teacher caching.   |
| Training                | `LEAGLE_SHARED_LOSS_NORMALIZATION`                 | `--leagle-shared-loss-normalization`      | Share the FP32 normalization result between the main CE/TV/KL losses and the teacher distribution for candidate KL.                                       |
| Training and evaluation | `LEAGLE_SHARE_OUTPUT_HEAD`                         | `--leagle-share-output-head`              | Share one parameter between identical frozen draft and teacher output matrices.                                                                           |
| Evaluation              | `LEAGLE_STATIC_TARGET_KV`                          | `--leagle-static-target-kv`               | Preallocate target KV and track its visible length separately. On rejection, shorten the visible prefix and overwrite the stale suffix on the next write. |
| Evaluation              | `LEAGLE_SELECTIVE_TARGET_HIDDEN_STATES`            | `--leagle-selective-target-hidden-states` | Retain target hidden states only for the layers the draft uses, avoiding storage of all layer outputs.                                                    |

FSDP parameter retention requires `FSDP_SHARD=1` and trades device memory for less communication. It changes the decoder's resharding policy after forward. FSDP still manages backward, which may still need all-gathers. Layer and loop counts, loss and gradient synchronization follow the original configuration. Leave this option off when device memory is limited.

Supervised-position caching uses the target-position `loss_mask` and document validity to select entries. When only a subset fits, cache misses use the usual computation. `LEAGLE_TEACHER_CACHE_MB` includes the int64 position map. Temporary indices, projections and loss workspaces use additional memory. Pair this option with `LEAGLE_MASKED_HEAD=1` to skip output projections at unsupervised positions. The cache exists in memory only for the current forward and backward passes.

Shared normalization automatically enables the chunked head and supports the same losses as teacher caching, including eager CE, TV and forward KL, plus the legacy implementation on CPU/NPU. In FP32 without low-precision autocast, multiple losses reuse a single `log_softmax` of the backbone logits and its probabilities. Candidate KL reads a detached distribution, so its gradient does not reach the backbone or full output head. In BF16/FP16 or under low-precision autocast, the trainer falls back to the reference chunked losses and teacher distribution computation. This preserves native CE precision and each loss's gradient rounding. The startup log reports the fallback. These runs get no speedup from shared normalization. The training entry point supports FP32 and BF16.

Output-matrix sharing requires both weights to be loaded, finite and frozen, with identical shapes, dtypes, devices and values. A failed check raises an error. Training validates them again after device placement, distributed initialization and checkpoint loading to prevent a resumed draft from overwriting the shared teacher. Disable sharing for a checkpoint with a trainable output head or weights that differ from the current target. Checkpoints still contain only the original draft output matrix. A full-vocabulary Qwen3-4B BF16 matrix of shape `[151936, 2560]` takes about 742 MiB. An unsharded model can save one resident copy. Per-device savings with FSDP depend on sharding and whether the parameters are gathered.

Both target optimizations support the current full-attention Qwen3 evaluation path. Static KV reserves the maximum request length and can increase resident device memory. Attention sees only the valid prefix already written. A rejection shortens that prefix so the next round overwrites rejected positions. Selective retention follows Hugging Face indexing. Slot 0 is the embedding stream, and slot N is the final normalized hidden state. The hook is removed when the request finishes or fails. Both optimizations preserve the proposal budget, acceptance rules and sampling correction.

```bash
# Cache supervised positions. Hidden-state files are still generated on demand and deleted after use.
LEAGLE_TEACHER_CACHE=1 LEAGLE_TEACHER_CACHE_SUPERVISED=1 LEAGLE_MASKED_HEAD=1 \
bash examples/train/leagle_qwen3_4b_700k/train.sh

# Forward parameter retention needs spare device memory and defaults to off.
FSDP_SHARD=1 LEAGLE_FSDP_KEEP_FORWARD_PARAMS=1 \
bash examples/train/leagle_qwen3_4b_700k/train.sh

# Set the checkpoint path explicitly for evaluation.
DRAFT_MODEL=/path/to/checkpoint LEAGLE_STATIC_TARGET_KV=1 \
LEAGLE_SELECTIVE_TARGET_HIDDEN_STATES=1 LEAGLE_SHARE_OUTPUT_HEAD=1 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

These commands adjust chunk sizes and cache budgets in the 4B training recipe or select inference options in the evaluation script.

```bash
LEAGLE_LOSS_CHUNK_SIZE=128 bash examples/train/leagle_qwen3_4b_700k/train.sh
LEAGLE_ATTN_CHUNK_SIZE=128 bash examples/train/leagle_qwen3_4b_700k/train.sh
CANDIDATE_RERANK=1 LEAGLE_SPARSE_CANDIDATES=1 DRAFT_MODEL=/path/to/candidate-checkpoint bash examples/evaluate/leagle_qwen3_4b_700k.sh
LEAGLE_STATIC_KV=1 DRAFT_MODEL=/path/to/checkpoint bash examples/evaluate/leagle_qwen3_4b_700k.sh
LEAGLE_TEACHER_CACHE_MB=1024 bash examples/train/leagle_qwen3_4b_700k/train.sh
LEAGLE_STATIC_KV=1 LEAGLE_REUSE_ROLLOUT_BUFFERS=1 DRAFT_MODEL=/path/to/checkpoint bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

These paths are experimental. CPU FP32/BF16 tests cover forward passes, loss, gradients, checkpointing, mask visibility, greedy agreement and sampling correction. Single- and two-process CPU FSDP comparisons passed for loss and gradients, including partial teacher caches and empty supervision. NPU numerics, memory use and throughput still require measurement. Chunk size, SDPA backend and gradient accumulation order can cause floating-point differences. Sparse sampling consumes random numbers differently, so the same seed can produce a different token sequence from dense candidate sampling. Compare target distributions and evaluation statistics. Use a separate `OUTPUT_DIR` for each training comparison.

### Chunking, recomputation and mask reuse

Each switch supports a corresponding `--no-…` flag and is recorded in `run.yaml`. These options add no model parameters or on-disk data cache.

The two chunk checkpoint settings apply independently of the optimization groups. On resume, the training script inherits the saved settings unless explicitly overridden. Disabling recomputation retains activations across the rollout and can increase peak memory substantially at 15 steps with a full vocabulary. Change one setting at a time and compare peak memory and steady-state tokens per second on the same training packs.

| Script environment variable     | CLI option                        | Behavior                                                                                                                                                                                                                           |
| ------------------------------- | --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LEAGLE_ALIGN_CANDIDATE_CHUNKS` | `--leagle-align-candidate-chunks` | Enable chunked loss and set the effective main chunk size to `max(LEAGLE_LOSS_CHUNK_SIZE, CANDIDATE_HEAD_CHUNK_SIZE)`. Requires a candidate head.                                                                                  |
| `LEAGLE_SELECTIVE_CHECKPOINT`   | `--leagle-selective-checkpoint`   | Recompute only the MLP in selected decoder layers. Sparse attention follows its own chunk policy. Requires sparse attention and activation checkpointing.                                                                          |
| `LEAGLE_CHECKPOINT_ATTN_CHUNKS` | `--leagle-checkpoint-attn-chunks` | Defaults to 1. Set to 0 to retain sparse attention chunk activations for backward. A full-layer checkpoint can still recompute that layer.                                                                                         |
| `LEAGLE_CHECKPOINT_LOSS_CHUNKS` | `--leagle-checkpoint-loss-chunks` | Defaults to 1. Set to 0 to retain the main vocabulary projection and loss activations for backward. Applies to the standard chunked and masked loss paths. FP32 streaming and candidate-only KL manage their gradients separately. |
| `LEAGLE_CACHE_ATTENTION_MASKS`  | `--leagle-cache-attention-masks`  | Reuse visibility masks for the same TTT step, window and query chunk during the current forward and backward passes. Requires sparse attention.                                                                                    |

Candidate KL runs inside each main-loss chunk, so a main chunk of 128 limits a candidate chunk configured as 512 to 128 positions. The training entry point reports this configuration. Chunk alignment enlarges the main chunk without buffering vocabulary distributions for the full sequence. It needs additional temporary memory for projection and softmax, and the change in chunk sizes can affect gradient rounding. The loss, masks, denominator, TTT decay and candidate KL weight all retain their original values.

Selective checkpointing follows `ACTIVATION_CHECKPOINTING` and `--activation-checkpoint-layers`. Unselected layers use their original execution path. Retaining attention Q/K/V and some intermediate activations until backward can increase peak memory. The option requires decoder activation checkpointing to be enabled. FSDP forward parameter retention is configured separately.

`LEAGLE_ATTENTION_MASK_CACHE_MB` / `--leagle-attention-mask-cache-mb` is **4096 MiB per device** in the 4B script and defaults to **64 MiB per device** in the training CLI. The budget covers only mask tensors held by the cache. Temporary workspaces and attention storage are additional. Once the cache is full, subsequent chunks build their masks normally with the same visibility rules. Each mask is specific to its documents, window and TTT step. Masks expire at the end of the batch and are excluded from checkpoints.

```bash
# Keep the same sampled anchors and compare sparse attention chunk sizes or replay policies.
MAX_ANCHORS=512 LEAGLE_ATTN_CHUNK_SIZE=256 LEAGLE_CHECKPOINT_ATTN_CHUNKS=0 \
bash examples/train/leagle_qwen3_4b_700k/train.sh

# With a main-loss chunk size of 128, candidate chunk alignment increases the effective main chunk to 512.
CANDIDATE_HEAD=1 CANDIDATE_RERANK=1 CANDIDATE_HEAD_CHUNK_SIZE=512 LEAGLE_LOSS_CHUNK_SIZE=128 \
bash examples/train/leagle_qwen3_4b_700k/train.sh

# Enable selective recomputation or adjust the mask-cache budget for the recipe.
ACTIVATION_CHECKPOINTING=1 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
LEAGLE_ATTENTION_MASK_CACHE_MB=64 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

Offline evaluation keeps sampling diagnostic vectors on the device by default and transfers them back together at the end of the request. It builds the EOS set once per request. Native LEAGLE greedy proposals skip storing and concatenating a full round of draft logits. Sampled verification retains the scores it needs. Direct `propose()` calls return scores by default, and greedy mode supports explicit `return_logits=False`. These changes preserve the custom proposer interface, acceptance rules, EOS truncation and the order of sampling RNG calls.

### Streaming main-loss gradients and persistent evaluation workers

The numerical group controls streaming main-loss gradients during training. Persistent workers default to off during evaluation.

| Script environment variable | CLI option                  | Behavior                                                                                                                                             |
| --------------------------- | --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LEAGLE_STREAM_MAIN_LOSS=1` | `--leagle-stream-main-loss` | Enable a chunked main loss and precompute hidden-state gradients in FP32. BF16 and low-precision autocast use the reference chunked checkpoint path. |
| `PERSISTENT_WORKERS=1`      | `--persistent-workers`      | In multi-NPU offline evaluation, load the target and draft once per device and process all selected datasets in sequence.                            |

Streaming main-loss gradients support eager CE, TV, forward KL and their combinations with a frozen output matrix. Gradients are computed with the reference loss operations, including the original mask, full-sequence denominator, TTT decay and TV gradient rule at equal probabilities. FP32 gradient precomputation works with candidate heads, teacher caching, mask selection, activation checkpointing and FSDP. Trainable main output matrices, fused losses and higher-order gradients are unsupported. Standard backward computes decoder and candidate-head parameter gradients and applies outer loss scaling.

Saving hidden-state gradients for each TTT step needs approximately `min(TTT_steps, L) × B × L × H × dtype_bytes` of additional storage. Full-sequence vocabulary distributions are discarded. `LEAGLE_LOSS_CHUNK_SIZE` controls chunk size, subject to the effective size when candidate chunk alignment is active.

BF16/FP16 or low-precision autocast selects the reference chunked checkpoint path even when streaming is enabled. Moving an arbitrary outer loss scale past low-precision rounding would change gradients. The default BF16 training run therefore **gets no speedup from this option**. The startup log reports the fallback. BF16 and mixed-precision tests require exact elementwise gradient agreement, including outer scales of `0.37` and `4/3`. FP32 tests use tight floating-point tolerances. Keep the main-loss chunk size fixed for comparisons. NPU numerics, memory use and throughput still need measurement.

Persistent workers support sample-sharded evaluation with `--ascend-devices` when both target and draft use RoPE frequencies independent of context length (default, linear, yarn or llama3). Workers synchronize between datasets and keep the same sample shard assignment per device. For each dataset, they restore the CPU and device RNG states captured just after model loading, so sampling at temperatures above 0 does not continue the previous dataset's random stream. Each shard saves its own checkpoint manifest, patch, configuration and independently replayable `eval_command.txt`. A worker failure aborts the run and cleans up its child processes. Stale results cannot satisfy the failed run.

The parent process measures wall time. **The first dataset includes one model load. Subsequent datasets reuse the loaded models.** `eval_config.json` records this timing scope. Workers save startup time for the full evaluation. Compare total wall time across the same set of datasets, since individual draft and target forward passes still do the same work. For nine datasets, model loads per device drop from nine to one. The run removes its small temporary control files on exit and adds no on-disk hidden-state cache.

```bash
CANDIDATE_HEAD=0 LEAGLE_STREAM_MAIN_LOSS=1 bash examples/train/leagle_qwen3_4b_700k/train.sh
PERSISTENT_WORKERS=1 DRAFT_MODEL=/path/to/checkpoint bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

### Correctness checks (2026-10-30)

The checks ran on Windows CPU with Python 3.12.10, PyTorch 2.12.1 and Transformers 5.12.1. The numerical training audit used the repository's small model fixture with hidden size 16, vocabulary size 24, 2 layers × 2 loops, TTT=7, a packed sequence of length 9 and candidate rank 4. It covered two random seeds, KL and CE+TV objectives, and outer loss scales of `0.37` and `4/3`. Individual comparisons changed only the option under test and its prerequisites. The combined test compared all optimizations enabled with all experimental options disabled. **The reported maxima apply only to these CPU cases. They do not bound errors on Qwen3-4B or an NPU, or predict downstream accuracy loss.**

Relative gradient error is `||g_optimized - g_reference||₂ / ||g_reference||₂`. The audit reports backbone and candidate-head gradients separately so the larger backbone gradients cannot mask candidate-head differences.

| Optimization                                                    | BF16 / mixed-precision result                                                                         | Interpretation                                                                                           |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Streaming main-loss gradients                                   | Fallback matched the reference elementwise at the same chunk size.                                    | Precomputation applies only in FP32.                                                                     |
| Shared loss normalization                                       | Overall gradient differences reached about 0.77% before the fix. The corrected path matched exactly.  | Normalization is shared only in FP32.                                                                    |
| Teacher caching and caching supervised positions                | Loss and gradients matched the same chunked path exactly.                                             | Passed. The cache expires at the batch boundary.                                                         |
| Mask caching, selective checkpointing and output-matrix sharing | Loss and gradients matched each option's prerequisite path exactly.                                   | Passed. Sparse attention, a prerequisite for selective checkpointing, has its own numerical differences. |
| Training target KV reuse                                        | Backbone relative gradient difference up to about 0.13%.                                              | This experimental option defaults to off and changes the order of gradient accumulation.                 |
| Sparse training attention                                       | Backbone relative gradient difference up to about 0.43%.                                              | Visibility matched. SDPA shapes and reduction order changed, producing bitwise differences.              |
| Chunking, candidate chunk alignment and masked output head      | Backbone gradients matched in this case. Candidate gradient difference reached about 0.26%.           | Candidate matrix multiplication shapes and accumulation order changed.                                   |
| Candidate gradient `addmm_`                                     | Backbone gradients matched. Candidate gradient difference reached about 0.33%.                        | FP32 accumulation replaces per-chunk BF16 rounding. The option remains experimental.                     |
| All training optimizations combined                             | After the fix, overall gradient differences reached about 0.42% in BF16 and 0.44% in mixed precision. | **Enabling every option produced measurably different gradients from the reference.**                    |

Across individual and combined tests in FP32, maximum overall relative gradient error was about `2.66e-7`. Both low-precision fallback paths had to match elementwise at noninteger loss scales. The tests allowed no percentage tolerance for these comparisons.

In a separate candidate-head test, the existing streaming auxiliary gradient differed from an independent autograd KL reference by up to about 0.53% in BF16 and 0.56% in mixed precision. The corresponding FP32 relative error was about `1.69e-7`. These errors measure the candidate head's own gradient. Candidate inputs and teacher outputs are detached, and the candidate head uses separate gradient clipping. Its auxiliary loss has no direct effect on backbone gradients, although candidate recall and acceptance length may change. Disabling `LEAGLE_CANDIDATE_GRAD_ADDMM` leaves the original streaming auxiliary gradient active. The historical all-options test predates the candidate backward recomputation option described below. Enable that option when candidate gradients need to more closely match native autograd.

Two-process CPU FSDP tests covered two noninteger loss scales, a rank with empty supervision, shared frozen output matrices and both retaining and resharding parameters. Four additional consecutive training steps included cases where some or all ranks had no supervision and supervision later resumed. Loss, gradients and weights after AdamW updates matched exactly with parameter retention on and off. Mask, cache, gradient and candidate-head checks ran separately from switch inheritance, resume overrides and the script's DRY_RUN tests.

Inference tests covered dynamic and static draft and target KV, buffer reuse across rounds, overwriting rejected positions, EOS, short final blocks, full and reduced vocabularies, selected hidden-state layers, temperatures 0/1, RNG restoration between datasets and failure cleanup for persistent workers. Greedy decoding was compared with independent target generation. For sparse candidates, the accepted-token and residual distributions together recovered the full target distribution. Sparse and dense candidate sampling can consume different random numbers. Kernel numerics, memory and throughput still require measurements on NPU hardware. Keep numerical options fixed in structural ablations. Even with the same training objective, training results can differ.

### Optional candidate-head recomputation during backward

`LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE=1` / `--leagle-candidate-backward-recompute` requires auxiliary reranking and defaults to off. In the 4B training script with `CANDIDATE_RERANK=1`, setting the numerical optimization group to `0` selects recomputation during backward. Setting it to `1` selects the streaming path. Both paths use the same parameter names, weight shapes, auxiliary KL objective, and inference logic.

The streaming implementation computes candidate parameter gradients during forward and applies the outer loss scale at the end. In BF16, this order can give different results from native autograd. The recomputation path calculates gradients during backward, applying the actual outer loss scale before the native `log_softmax` backward operation. Within each TTT step, it accumulates output-matrix gradients across chunks in FP32 and casts them to the parameter dtype once at the end. Intermediate activation gradients retain the native low-precision cast points. AMP shares the candidate weight casts across steps to preserve native weight-gradient accumulation precision.

Each candidate gradient node spans one complete TTT step. The recomputation path handles its own chunks independently of the main loss and retains masked rows with zero weight. It takes precedence over `LEAGLE_CANDIDATE_GRAD_ADDMM` and `LEAGLE_MASKED_HEAD` for the candidate auxiliary head. Main-loss mask compaction still applies. `CANDIDATE_HEAD_CHUNK_SIZE` sets the candidate chunk size directly, independently of the main-loss chunk size. `LEAGLE_ALIGN_CANDIDATE_CHUNKS` can still change the main-loss chunk size and is optional on the recomputation path.

**Use this option for numerical comparisons.** It incurs extra compute. The candidate path calculates the teacher output `W h` once during forward and again during backward, independently of the main loss's dense logits. It also recomputes candidate logits during backward. It retains detached hidden states, the mask, and references to existing weights, avoiding full-sequence `[L,V]` activations and any new disk cache. The candidate chunk size bounds the vocabulary workspace. Backward uses one set of FP32 `[V,R]` / `[R,H]` gradient buffers.

```bash
CANDIDATE_HEAD=1 CANDIDATE_RERANK=1 LEAGLE_NUMERICAL_OPTIMIZATIONS=0 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

The CPU numerical comparison covered 72 configurations, including `(hidden size, vocabulary size, rank, length)` settings of `(16,24,4,9)` and `(64,257,16,73)`, two random seeds, TTT=7, chunk sizes 2/32/128, outer loss scales of `0.37` and `4/3`, and FP32, BF16, and mixed precision. It also covered steps with no supervision. The reference computed unchunked KL with native autograd, independently of the production gradient formulas.

| Candidate parameter gradient error | Streaming path        | Backward recomputation           |
| ---------------------------------- | --------------------- | -------------------------------- |
| BF16                               | Up to about 0.53%     | Elementwise match in these tests |
| FP32 parameters + BF16 autocast    | Up to about 0.56%     | Elementwise match in these tests |
| FP32                               | Up to about `4.18e-7` | Up to about `1.01e-6`            |

Unit tests also cover negative and zero outer loss scales, partially frozen parameters, unsupervised batches, gradient isolation between the candidate head and backbone, combinations of optimizations, and sequences shorter than the TTT horizon. They verify that saved tensors exclude vocabulary activations. A two-process CPU FSDP test compared against independent native candidate KL in FP32 and BF16, with parameter retention both enabled and disabled. It covered the return of supervision after some or all ranks received none, and consecutive AdamW updates. BF16 gradients and updated weights matched elementwise. FP32 results passed strict floating-point tolerances.

Elementwise agreement can vary on NPUs and with other GEMM shapes. KV reuse and sparse SDPA can also introduce numerical differences in the backbone. To isolate these effects, disable `LEAGLE_REUSE_TRAINING_KV` and `LEAGLE_SPARSE_ATTENTION` together with `LEAGLE_SELECTIVE_CHECKPOINT` and `LEAGLE_CACHE_ATTENTION_MASKS`, which depend on sparse attention. The candidate-head comparisons establish agreement only for the head under the tested conditions.

## Reference inference and verification

`LEagleDraftModel.propose()` generates an autoregressive draft for a single prefix. It uses greedy decoding by default. Pass `temperature=1` to sample from the draft distribution and feed each sampled token into the next step.

```python
model.eval()
tokens, logits = model.propose(
    hidden_states=verified_prefix_features,  # [1, context_len, num_aux * hidden_size]
    anchor_token=bonus_token,               # [1, 1], next token already generated by the target
    num_tokens=7,
)
```

`tokens` contains target-vocabulary IDs. `logits` uses the draft vocabulary. The caller runs target verification and then calls `propose()` again with the updated verified prefix. The direct call above recomputes the prefix each round. The offline evaluator below reuses the verified prefix cache by default.

LEAGLE requires a different serving adapter from the vLLM DSpark integration. The vLLM scripts here extract target features for training. A high-performance LEAGLE serving adapter is still pending. For single-chain acceptance length under greedy decoding or sampling, use the offline evaluator below. Validation loss, accuracy, and the training-time length estimate use teacher-forced TTT. Measuring actual acceptance length requires verifying draft proposals with the target.

## Offline acceptance-length evaluation

The evaluator is implemented in `src/speculators_eval/leagle.py` and `leagle_decoding.py`. The command entry point is `scripts/evaluate/leagle_offline_eval.py`, with a launcher at `examples/evaluate/leagle_qwen3_4b_700k.sh`. Transformers loads the full-attention Qwen3 target and LEAGLE checkpoint on the same device. Evaluation runs without a vLLM server and defaults to SDPA and BF16 for both models. The checkpoint supplies the physical layer count and loop count.

The evaluator uses DSpark’s JSONL handling, sample selection, prompt templates and weighted statistics. Once the template is applied, tokenization adds no further special tokens. The evaluator caches the verified prefix by default.

LEAGLE caches each physical layer's K/V projections of the actual target context. Tokens and shared loops reuse these projections within a round. The next round fuses and projects only newly verified context. Each `(loop, layer)` has a separate draft-trajectory KV cache, cleared every round to keep predicted states out of the target context.

Each generation request owns its cache. Caching preserves the training forward pass and loss, full-attention visibility, fixed draft budget, and sampling verification algorithm. Append `--no-draft-kv-reuse` to the LEAGLE evaluation script to run the original reference path, for example `bash examples/evaluate/leagle_qwen3_4b_700k.sh --no-draft-kv-reuse`. Each NPU worker receives the flag. `eval_config.json` records `draft_kv_reuse_between_rounds` and `draft_cache_policy`. Disable caching for RoPE configurations that change the rotation frequencies of existing positions as the sequence grows. Qwen3's fixed-frequency RoPE supports reuse. Changes in batch shape can affect floating-point rounding. Compare NPU throughput with the same data and settings.

To evaluate a DSpark checkpoint with the same dataset, use its own launcher.

```bash
VERIFIER_MODEL=/path/to/Qwen3-4B DRAFT_MODEL=/path/to/dspark/checkpoints/4 \
DATASETS_ROOT=/path/to/eval_jsonl SPEC_TOKENS=7 TEMPERATURE=0 \
bash examples/evaluate/dspark_offline_jsonl.sh
```

DSpark's `--spec-tokens` caps the number of proposals per round while preserving the trained block structure. The value must fit the checkpoint's available slots. When comparing the two algorithms, match the data, temperature, seed, thinking setting, generation length, and both attention backends. Both support `CHECK_GREEDY=1` only with a Hugging Face target and temperature 0.

Run the scripts from the repository root. Set `DATASETS_ROOT` to the prompt JSONL file or directory used by DSpark evaluation. The Arrow files prepared for training are a separate dataset format. The evaluator supports DSpark formats including `messages`, `conversations`, `turns`, and `prompt`, and uses the same sample selection, seed 980406, and thinking disabled by default.

The LEAGLE script defaults to `TEMPERATURE=1`, `MAX_NEW_TOKENS=2048`, and `ASCEND_DEVICES=0,1,2,3,4,5,6,7`. It reads `../../DeepSpec/eval_datasets` and selects `gsm8k,math500,aime25,humaneval,mbpp,livecodebench,mt-bench,alpaca,arena-hard-v2`. Match these settings when comparing results. The default run uses all eight devices, so stop training and the target service before starting it.

```bash
# Audit a small sample. Each output must match target-only greedy decoding exactly.
ASCEND_DEVICES=0 DATASETS_ROOT=/path/to/eval_jsonl \
MAX_SAMPLES=8 TEMPERATURE=0 CHECK_GREEDY=1 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh

# Full evaluation defaults to temperature 1, 7 proposals per round, and at most 2048 new tokens.
ASCEND_DEVICES=0 DATASETS_ROOT=/path/to/eval_jsonl \
bash examples/evaluate/leagle_qwen3_4b_700k.sh

# Evaluate sampling at temperature=1 using the original training checkpoint.
TEMPERATURE=1 DATASETS_ROOT=/path/to/eval_jsonl \
bash examples/evaluate/leagle_qwen3_4b_700k.sh


# Load checkpoint_best from the 2-layer, 3-loop experiment.
DRAFT_MODEL=./output/leagle_qwen3_4b_700k_5ep_d2_r3_fullvocab_5hs/checkpoints/checkpoint_best \
DATASETS_ROOT=/path/to/eval_jsonl OUTPUT_DIR=eval_leagle_d2_r3_5hs_temp1 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh

# Shard samples across NPUs. Each device loads the full target and draft.
ASCEND_DEVICES=0,1,2,3 DATASETS_ROOT=/path/to/eval_jsonl \
bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

Set `RUN_DIR` manually in the LEAGLE evaluation script. Changing `NUM_LAYERS` / `NUM_LOOPS` does not select a different evaluation path. To select a specific epoch, set `DRAFT_MODEL=/path/to/checkpoints/4`. Options include `MODEL`, `OUTPUT_DIR`, `DATASETS`, `MAX_SAMPLES`, `MAX_NEW_TOKENS`, `SPEC_TOKENS`, `TEMPERATURE`, `ENABLE_THINKING`, and `RAW_PROMPT_MODE`. For a CPU smoke test, use `DEVICE=cpu DTYPE=float32`. For CUDA, use `DEVICE=cuda:0`. In both cases, append `--ascend-devices ""` to override the eight-device default. Multi-device `ASCEND_DEVICES` requires `DEVICE=npu:0`. Each device evaluates its own subset of samples with a complete model replica.

Evaluation uses a single chain. At `temperature=0`, the draft and target take argmax and accept the longest consecutive matching prefix. At finite `temperature>0`, including the script default of 1, both use FP32 softmax at the same temperature. The default full output head uses the entire distribution without top-k or top-p truncation. The optional candidate head can restrict the draft support as described below. The draft autoregressively samples up to K candidates. The target verifies them in one pass. Each successive token is accepted with probability `min(1, p(token)/q(token))`, where p is the target distribution and q is the draft distribution. On the first rejection, the evaluator samples a replacement from the normalized `max(p-q, 0)`. If all tokens are accepted, it samples a bonus token from the target. With a reduced draft vocabulary, draft probabilities are mapped back to the full target vocabulary, with q equal to zero outside the draft support. Replacement sampling can select those tokens. In both modes, the target keeps only verified KV entries and features. The draft reuses only the prefix built from actual target features and discards the previous round's predicted states. Evaluation uses no tree search.

`CHECK_GREEDY=1` requires zero temperature. Sampling evaluation checks the target distribution. Individual outputs can differ from target-only decoding. Even with the same seed, different models or sample sharding can consume random numbers in a different order and produce different text. Once EOS is accepted, sampling stops.

Set the result directory through `OUTPUT_DIR`. The LEAGLE default is `eval_leagle_5hs_temp1/`. Changing temperature, layer count, loop count or checkpoint keeps the configured output directory. The script writes the following files and metrics.

- `summary.csv` / `summary.json` contain per-dataset statistics with the same fields as DSpark offline evaluation.
- `acceptance_length = 1 + accepted_draft_tokens / proposals`. Its maximum is 8 for K=7. `accepted_draft_length` counts only accepted draft tokens.
- `position_accept_rates` divides the number of rounds in which the consecutive accepted prefix reached a position by the number of times that position was proposed. `position_accept_rates_per_round` uses all proposal rounds as the denominator, matching the repository's vLLM `acceptance_at_pos_i`. Check tail and EOS handling when comparing backends.
- `draft_length` is the actual mean proposal length. As the generation budget runs out, the evaluator shortens the draft to reserve a slot for the target token. The final target-only round with zero draft tokens still counts toward proposals. Acceptance of EOS truncates the statistics, following DSpark's offline tail rules.
- `artifacts/*.jsonl` records the prompt, full output token IDs, and proposed and accepted token counts per round. Positive-temperature runs also record acceptance probabilities and distribution overlap by position when diagnostics are enabled. `--check-greedy` raises an error immediately if greedy output differs from target-only decoding.
- `eval_command.txt`, `speculators.patch`, and `eval_config.json` record the command, versions, Git state, run configuration, and checkpoint architecture. Include these alongside the training provenance when publishing evaluation results.
- `eval_checkpoints.json`, `checkpoint_sha256.txt`, and `drafter_checkpoint_sha256.txt` record the resolved target and draft paths, epoch, training step, and hashes for the configurations and weights. At startup, the evaluator resolves `checkpoint_best`, computes the hashes, and shares the record across workers. Later updates to the best-checkpoint pointer leave the running evaluation pinned to the same weights. Deletion or replacement of a file during loading or evaluation raises an error. Hashing adds disk reads at startup.

This evaluator compares acceptance lengths. Logged throughput includes reference-implementation overhead. Greedy audits also include target-only decoding, and aggregate multi-device timing includes model loading. Measure vLLM serving speedup separately. Greedy evaluation and runs with `LEAGLE_SKIP_PROB_DIAGNOSTICS=1` leave the probability vectors empty and record `probability_diagnostics_available=false`. Other positive-temperature runs report acceptance probabilities and distribution overlap. The evaluation configuration records the actual temperature and verification mode.

### Training-free SVD candidate head for LEAGLE inference

When loading an existing LEAGLE checkpoint for evaluation, you can build a low-rank retrieval head from the original `lm_head.weight`, even if the checkpoint has no trained candidate head. The original output head then rescores the candidate rows. This inference-only option is off by default and leaves training, loss, optimizer, and trained weights unchanged. The evaluation command supplies both size parameters at runtime. It writes neither parameter to `config.json` and adds no SVD weights to the checkpoint.

| Script environment variable | Evaluation argument        | Effect                                                                                     |
| --------------------------- | -------------------------- | ------------------------------------------------------------------------------------------ |
| `CANDIDATE_SVD_RANK=256`    | `--candidate-svd-rank 256` | Retained SVD rank. A positive integer enables the runtime head. Leave empty to disable it. |
| `CANDIDATE_TOP_K=128`       | `--candidate-top-k 128`    | Number of candidate token rows to rescore with the original W. The SVD default is 128.     |

The rank is bounded by `min(hidden_size, draft_vocab_size)` and the candidate count by `draft_vocab_size`. Neither depends on the `SPEC_TOKENS=7` proposal length. Specify the checkpoint and output paths explicitly.

```bash
DRAFT_MODEL=/path/to/existing/leagle/checkpoint \
CANDIDATE_HEAD=auto CANDIDATE_RERANK=auto \
CANDIDATE_SVD_RANK=256 CANDIDATE_TOP_K=128 \
OUTPUT_DIR=eval_leagle_svd_r256_k128 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

The implementation processes vocabulary rows in chunks, accumulating `WᵀW` on the CPU in FP64. Its top R right singular directions Q define the factors `A=WQ` and `B=Qᵀ`. This avoids constructing the full left singular matrix or a complete FP64 copy of the vocabulary weights. It requires neither random initialization nor an NPU FP64 decomposition operator. SVD adds one-time startup computation and CPU workspace. The log reports initialization time in seconds. Each worker computes the decomposition once when loading the model. With `PERSISTENT_WORKERS=1`, it reuses the result across datasets. Restarting the worker recomputes it. The default configuration uses no disk cache.

The original W remains available for exact rescoring. The two additional matrices are runtime buffers and follow the model's device and dtype. For V=151936, H=2560, and R=256, the BF16 factors occupy about 75.4 MiB. Model saves omit both buffers from the weight files and preserve the model configuration. The evaluation provenance, including `eval_command.txt` / `eval_config.json`, records the command, actual rank, number of candidates rescored, and decomposition method.

An explicit SVD rank selects the newly decomposed runtime head even if the checkpoint already has a trained candidate head. Omit the rank to use the usual checkpoint behavior. The evaluator rejects `CANDIDATE_HEAD=0` when SVD is enabled. Candidates are rescored by default. Set `CANDIDATE_RERANK=0` to evaluate the low-rank output alone. In that mode, omit the reranking candidate count and disable sparse candidate sampling. Compare against the full head with the same model, data, and temperature to measure how SVD affects candidate recall and acceptance length.

### Second-stage candidate head training on an existing draft

Use `--from-pretrained CHECKPOINT --candidate-head-only` to train a candidate head on an existing LEAGLE draft. This freezes the backbone, embeddings, normalization layers and original output matrix W. Only the candidate head matrices A and B receive updates. Use a separate output directory to preserve the source checkpoint. If the checkpoint declares a candidate head, training reuses its weights and raises an error if they are missing or corrupt. This stage does not support direct conversion from a checkpoint trained with a low-rank main output head.

When the draft has no candidate head, `--candidate-head-init svd` (the default) initializes its two trainable matrices from the SVD of W. Use `random` for random initialization. SVD runs once when the head is created. Subsequent checkpoints store the learned matrices. The training command and `run.yaml` record the training mode and initialization method. The model configuration records the architecture needed for inference, including `candidate_head=true`, rank and `candidate_rerank=true`.

The loss is `KL(softmax(W h) || softmax(A B h))`, where h comes from the frozen draft's TTT trajectory. The backbone stays in evaluation mode and receives no gradients. This stage skips the main CE/TV loss and the target vocabulary projection. LEAGLE still needs the target's auxiliary hidden states, so the existing vLLM service and prepared dataset can be reused. TTT defaults to seven steps and uses the same packed-document boundaries, loss mask, per-step decay and candidate sampling stride. Validation covers all valid candidate positions. The logs report `loss`, `candidate_kl` and `candidate_recall`. Use offline evaluation to measure acceptance length.

The Bash launcher, `examples/train/leagle_qwen3_4b_700k/train_candidate_head.sh`, sits alongside the end-to-end `train.sh`. Edit its environment, paths and training settings in the script. It calls the shared training entry point and uses the same model and data paths, NPUs 2–7, DDP/FSDP support, background logging, PID file, TensorBoard, checkpointing and resume procedure as the end-to-end launcher.

For a new second-stage run, both the Bash and Python launchers default to multi-device DDP with activation checkpointing off and input noise set to zero. They train for five epochs at a learning rate of 6e-4 with rank 640, top-k 512 and candidate KL chunks of 32 positions. Both enable `LEAGLE_SAFE_OPTIMIZATIONS` and `LEAGLE_NUMERICAL_OPTIMIZATIONS`. Sparse attention uses 2048 positions per chunk and a 2048 MiB attention-mask cache budget per device. The recipes also record a main-loss chunk size of 2048 and a 4096 MiB teacher-cache budget per device. Those settings have no effect in this stage, which computes only candidate KL. To change its projection workspace, adjust `CANDIDATE_HEAD_CHUNK_SIZE`.

The source checkpoint determines the number of layers and loops, vocabulary mapping and auxiliary layers. Leave these settings out of the training arguments. The service must use the source checkpoint's target model and auxiliary layers. This example uses the Qwen3-4B recipe with five auxiliary layers.

```bash
# Use the same output directory for the service and second-stage training (terminal 1).
OUTPUT_DIR=./output/leagle_candidate_r640 \
bash examples/train/leagle_qwen3_4b_700k/server.sh

# Start from a dense draft trained with CANDIDATE_HEAD=0. The launcher enables reranking.
DRAFT_MODEL=/path/to/dense/leagle/checkpoint \
OUTPUT_DIR=./output/leagle_candidate_r640 \
CANDIDATE_HEAD_INIT=svd CANDIDATE_HEAD_RANK=640 CANDIDATE_TOP_K=512 \
bash examples/train/leagle_qwen3_4b_700k/train_candidate_head.sh

# Resume from the second-stage run.yaml and its saved progress.
RESUME=1 OUTPUT_DIR=./output/leagle_candidate_r640 \
bash examples/train/leagle_qwen3_4b_700k/train_candidate_head.sh
```

Set `DRY_RUN=1` to print the full launch command. Before starting, the launcher checks that the output directory is separate from the source checkpoint. On resume it also checks that the saved run is a second-stage candidate-head run. The output directory contains `logs/`, `tensorboard/` and `checkpoints/`. The Bash launcher inherits the saved candidate-head settings (including the KL chunk size), FSDP settings and activation checkpointing setting. The two optimization groups, cache budgets, attention chunk size and main-loss chunk size take their values from the current script.

Use the existing LEAGLE evaluation script on the resulting checkpoint. With `CANDIDATE_HEAD=auto`, evaluation uses the trained matrices. Set `CANDIDATE_HEAD=0` for a full-head baseline. Leave `CANDIDATE_SVD_RANK` empty when evaluating the trained head, since specifying a rank replaces the learned matrices with a fresh SVD for that run. Second-stage training disables main-loss caching, streaming loss and backbone backward optimizations. Applicable KV, attention, candidate-gradient and distributed options remain available. Measure training speed and recall on the target device.

The Python launcher at `examples/train/leagle_candidate_head/train.py` provides the same second-stage defaults with SDPA, seven TTT steps and the prepared 700k dataset. Set `DRAFT_MODEL` and `TRAIN_SETTINGS` at the top of the file or use the corresponding CLI arguments. Relative paths resolve from the repository root. The script starts torchrun in the current Python environment and trains in the foreground. It inherits the source checkpoint's layers, loops and vocabulary and uses the shared training entry point for head distillation and provenance.

```bash
# Use the model and extraction layers from the source checkpoint (terminal 1).
OUTPUT_DIR=./output/leagle_candidate_r640 \
bash examples/train/leagle_qwen3_4b_700k/server.sh

# Run the Python launcher directly in terminal 2. It starts torchrun itself.
python examples/train/leagle_candidate_head/train.py \
    --from-pretrained /path/to/trained/leagle/checkpoint

# Add --dry-run to print the command without loading models or writing a run directory.
# Resume uses all saved training settings, including the source checkpoint, rank and LR.
python examples/train/leagle_candidate_head/train.py \
    --resume --output-dir ./output/leagle_candidate_r640
```

With the Python launcher's `--resume`, only launch paths, devices and the endpoint use current settings. The saved training configuration takes precedence over `TRAIN_SETTINGS` and its CLI overrides. For evaluation, clear `CANDIDATE_SVD_RANK` to use the learned matrices.

### Low-rank candidate output head training (LEAGLE only)

New training runs default to `CANDIDATE_HEAD=1 CANDIDATE_RERANK=0`. LEAGLE saves both learned projections directly in the checkpoint. Use `CANDIDATE_HEAD=0` or `--no-candidate-head` for the frozen dense head. With a shared decoder, use `CANDIDATE_RERANK=1` or `--candidate-rerank` to train a separate retrieval head with auxiliary KL.

| `CANDIDATE_HEAD` | `CANDIDATE_RERANK`     | Output for the main loss    | Auxiliary candidate KL         | Default inference                              |
| ---------------- | ---------------------- | --------------------------- | ------------------------------ | ---------------------------------------------- |
| `0`              | Any                    | Original full head `h × Wᵀ` | None                           | Full head                                      |
| `1`              | `0` (training default) | Low-rank head `h × Bᵀ × Aᵀ` | None                           | Low-rank logits over the full draft vocabulary |
| `1`              | `1`                    | Original full head `h × Wᵀ` | Updates only the low-rank head | Retrieve candidates, then rescore them exactly |

Both evaluation switches default to `auto` and follow the checkpoint's training settings when no SVD rank is specified. For older checkpoints without `candidate_rerank`, the default is `true`. The number of physical layers and loops does not affect how often the output head runs per draft token. With exact rescoring enabled, the head performs these operations:

| Operation                  | Matrix and output shape for one token                                               |
| -------------------------- | ----------------------------------------------------------------------------------- |
| Project to rank R          | `h[1,H] × Bᵀ[H,R] → [1,R]`                                                          |
| Score the draft vocabulary | `[1,R] × Aᵀ[R,V] → [1,V]`                                                           |
| Retrieve candidates        | Select the top M scores to get candidate IDs `[1,M]`                                |
| Rescore                    | Gather `W_C[M,H]` from `W[V,H]` and compute `h × W_Cᵀ → [1,M]`                      |
| Propose                    | Use the rescored logits and assign `-inf` to draft logits outside the candidate set |

Use the same trained candidate-head checkpoint to compare inference modes:

| `CANDIDATE_HEAD` | `CANDIDATE_RERANK` | Inference output                                                                                 |
| ---------------- | ------------------ | ------------------------------------------------------------------------------------------------ |
| `0`              | `0` or `auto`      | Original full head `h × Wᵀ`                                                                      |
| `1`              | `0`                | `h × Bᵀ × Aᵀ` over the full draft vocabulary, skipping top-k selection and candidate W row reads |
| `1`              | `1`                | Low-rank top-k retrieval followed by exact rescoring with the original W rows                    |
| `auto`           | `auto`             | Follow the checkpoint's training settings                                                        |

Evaluation rejects `CANDIDATE_HEAD=0 CANDIDATE_RERANK=1`. With rescoring off, it also rejects `CANDIDATE_TOP_K` and `LEAGLE_SPARSE_CANDIDATES` so the low-rank distribution is never implicitly truncated. The training setting `candidate_rerank` determines the main output and gradient path and is saved in the model's `config.json`. Evaluation overrides are recorded in `eval_config.json` and the evaluation command. The model configuration also omits execution settings such as SAFE and NUMERICAL.

The model retains the frozen `lm_head.weight` and adds `candidate_head.down_proj.weight[R,H]` and `candidate_head.up_proj.weight[V,R]`. Full-vocabulary Qwen3-4B has `H=2560` and `V=151936`. The SlimSpec main head uses `R=320` by default on this model. Auxiliary reranking defaults to `R=256` and `M=128`. `M` counts candidate words per position, independently of the `SPEC_TOKENS=7` draft sequence length. Models with a reduced draft vocabulary retrieve in that vocabulary and use the existing d2t mapping to obtain target token IDs.

Joint training initializes both low-rank matrices randomly. With `CANDIDATE_HEAD=1 CANDIDATE_RERANK=0`, low-rank logits feed the configured main CE/TV or KL loss. Gradients update both the decoder and the low-rank matrices, and gradient clipping treats them as a single group. The target output distribution still supplies supervision. This mode skips the auxiliary objective that imitates the full draft head. W stays frozen and available for inference comparisons or exact rescoring, and training skips the draft's full main projection.

With `CANDIDATE_HEAD=1 CANDIDATE_RERANK=1`, the backbone uses the full head for its main loss. The candidate head learns from `KL(softmax(W·stopgrad(h)) || softmax(A·B·stopgrad(h)))`. Its teacher is the full output distribution for the same draft hidden state. Auxiliary gradients update only the candidate head. Top-k selection is used for recall and inference and has no backward pass. The backbone and candidate head each use `MAX_GRAD_NORM` independently, so auxiliary gradients do not change the backbone's clipping coefficient. Both modes keep the existing learning rate and scheduler. The current script uses AdamW with LR 6e-4. When using Muon, the low-rank output matrices belong to the AdamW group.

Both training modes skip exact rescoring of the candidate W rows. The auxiliary mode adds a low-rank projection over the full draft vocabulary, FP32 softmax/KL, parameter gradients and chunk scheduling. Small chunks reduce matrix multiplication utilization. At auxiliary rank 256, the `256 → 151936` projection contains about 38.896 million parameters, compared with about 655,000 in the `2560 → 256` projection. Using the low-rank head for the main output removes auxiliary KL and replaces the full draft projection with two low-rank projections. It still incurs the full-vocabulary loss, trainable low-rank weight gradients and target output cost. Training speed and acceptance length require measurement.

| Environment variable          | Default                                      | Training argument                              |
| ----------------------------- | -------------------------------------------- | ---------------------------------------------- |
| `CANDIDATE_HEAD`              | `1`                                          | `--candidate-head` / `--no-candidate-head`     |
| `CANDIDATE_RERANK`            | `0`                                          | `--candidate-rerank` / `--no-candidate-rerank` |
| `CANDIDATE_HEAD_RANK`         | Blank (automatic, 320 on Qwen3-4B)           | `--candidate-head-rank`                        |
| `CANDIDATE_TOP_K`             | `128`                                        | `--candidate-head-top-k`                       |
| `CANDIDATE_HEAD_LOSS_WEIGHT`  | `1.0`                                        | `--candidate-head-loss-weight`                 |
| `CANDIDATE_HEAD_CHUNK_SIZE`   | `32`                                         | `--candidate-head-chunk-size`                  |
| `CANDIDATE_HEAD_TRAIN_STRIDE` | Unset (1 for a new run, inherited on resume) | `--candidate-head-train-stride`                |

In YAML these fields belong to the `draft` group. Low-rank main-output training uses native autograd and supports chunked main loss, projection at valid positions and teacher caching. `LEAGLE_LOSS_CHUNK_SIZE` controls its chunk size and defaults to 2048 in the 4B script. `CANDIDATE_HEAD_LOSS_WEIGHT` and `CANDIDATE_HEAD_CHUNK_SIZE` apply only to auxiliary KL. For the low-rank main output, `CANDIDATE_TOP_K` applies only to optional inference rescoring. In this mode the two optimization groups automatically disable auxiliary candidate-gradient optimizations, candidate chunk alignment and `stream_main_loss`, which requires a frozen output matrix. Explicitly forcing those options raises an error.

In the auxiliary mode's default forward-accumulation path, candidate KL reuses the dense logits already computed for the backbone in the same TTT step. Each token chunk needs one low-rank forward pass. The first-order gradients for both matrices are computed from `q-p` and accumulated across TTT steps in shared FP32 buffers. One autograd node passes the gradients to the parameters, preserving ordinary synchronization, loss weighting and clipping. This path avoids saving full-sequence vocabulary activations, calling backward inside forward, or recomputing the candidate head or full teacher during backward. It supports first-order training gradients only. Select `leagle_candidate_backward_recompute` to use native backward recomputation instead.

The gradient buffers occupy `4 × R × (V+H)` bytes, about 151 MiB for Qwen3-4B with auxiliary rank 256, independent of token count and TTT steps. Chunked projections, probabilities and gradient matrix multiplications also require temporary device memory. Increasing `CANDIDATE_HEAD_CHUNK_SIZE` from its default of 32 reduces the number of chunk calls and increases temporary memory use. The speed trade-off depends on the device. The full-vocabulary KL, mask, per-step decay, rank and candidate count agree with the original implementation. BF16 matrix shapes and gradient accumulation precision and order can produce rounding differences. Training still needs the full output head and candidate KL, so inference speedup alone does not establish a training speedup.

To retain low-rank retrieval, top-k selection and exact W-row rescoring with fewer auxiliary training positions, use `CANDIDATE_HEAD=1 CANDIDATE_RERANK=1 CANDIDATE_HEAD_TRAIN_STRIDE=8`. The full head still provides the main supervision. The default stride of `1` uses every valid position. A stride of `8` selects every eighth valid position at each TTT step and rotates the starting offset between steps. Valid positions exclude padding, cross-document predictions and positions without supervision. Every nonempty step contributes at least one position. Sampling is deterministic and leaves the backbone mask, main loss and independent gradient clipping unchanged. The auxiliary KL retains its loss weight and is normalized by the number of positions selected at that step. Both streaming and recomputing candidate paths skip low-rank projection at unselected positions. Ranks with no supervision produce zero parameter gradients under DDP/FSDP.

Changing stride changes the amount of candidate supervision and can affect recall and acceptance length. SAFE and NUMERICAL leave the stride at its configured value. Training logs report `candidate_kl` and `candidate_recall` for the sampled positions, while backbone metrics cover all valid positions in the current draft trajectories. Validation uses stride 1. When `MAX_ANCHORS` is set, validation loss and `checkpoint_best` use a fixed sample of trajectories. Stride is recorded in the `draft` group of `run.yaml` and in the training command. It is omitted from `config.json` and has no effect on inference settings. On resume, set stride to `1` to restore full supervision or leave it empty to inherit the saved setting. Low-rank main-output training has no auxiliary KL and rejects strides greater than 1.

On long sequences, stride 8 reduces the number of tokens processed for candidate projection, KL and their gradients to about one eighth. The backbone, target output, main loss, fixed parameter-gradient buffers and communication still contribute to step time. End-to-end speed depends on chunk size and device utilization. Measure end-to-end step time on the target device. Chunk size controls execution and can be tuned independently of the supervision stride.

Start the existing service and training scripts in separate terminals with the same `OUTPUT_DIR` so they share a hidden-state directory.

```bash
OUTPUT_DIR=./output/leagle_candidate_r256 \
bash examples/train/leagle_qwen3_4b_700k/server.sh

OUTPUT_DIR=./output/leagle_candidate_r256 CANDIDATE_HEAD=1 \
CANDIDATE_RERANK=1 CANDIDATE_HEAD_RANK=256 CANDIDATE_TOP_K=128 \
bash examples/train/leagle_qwen3_4b_700k/train.sh
```

For the default low-rank main output, choose a new matching output directory for both scripts and omit the head switches. Set `CANDIDATE_HEAD=0` for the baseline without a candidate head. Keep data, seed, layer count, loops, learning rate and epochs the same across runs. With the same seed, candidate-head initialization preserves the RNG streams for backbone initialization and training. `RESUME=1` restores switches and parameters from the original `run.yaml`. Resuming requires the same candidate-head presence, rank and main-output training mode. Joint training does not implicitly convert an existing dense checkpoint. For an existing draft, use the `--candidate-head-only` second-stage entry point above to train the candidate head, or use the runtime SVD head for inference.

Auxiliary mode logs three additional aggregate metrics. `draft_loss` is the original backbone loss, `candidate_kl` is the mean auxiliary KL over valid tokens and `candidate_recall` is the fraction of candidate sets that contain the full head's top-1 token. Total `loss` adds the weighted candidate loss to the backbone loss, using TTT's per-step decay for the candidate term. Standard validation reports the same metrics. Low-rank main-output mode reports only the main loss in `loss` and omits the three auxiliary metrics. Both select `checkpoint_best` by validation `loss`. `accept_len/eal` comes from teacher-forced trajectories with the training output head (full for auxiliary mode, low-rank for main-output mode). Use offline evaluation for actual acceptance length.

To compare dense, low-rank and candidate inference on one trained checkpoint, specify the checkpoint and evaluation output directory for each run.

```bash
# Dense baseline with the trained candidate head disabled.
DRAFT_MODEL=/path/to/checkpoints/4 CANDIDATE_HEAD=0 \
OUTPUT_DIR=eval_leagle_dense bash examples/evaluate/leagle_qwen3_4b_700k.sh

# Use low-rank logits directly, skipping retrieval and exact W rescoring.
DRAFT_MODEL=/path/to/checkpoints/4 CANDIDATE_HEAD=1 CANDIDATE_RERANK=0 \
OUTPUT_DIR=eval_leagle_lowrank bash examples/evaluate/leagle_qwen3_4b_700k.sh

# Use low-rank retrieval with exact W rescoring. Temperature defaults to 1.
DRAFT_MODEL=/path/to/checkpoints/4 \
CANDIDATE_HEAD=1 CANDIDATE_RERANK=1 OUTPUT_DIR=eval_leagle_candidate128 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh

# Change the candidate count at evaluation time. Changing rank requires a new training run.
DRAFT_MODEL=/path/to/checkpoints/4 CANDIDATE_RERANK=1 CANDIDATE_TOP_K=256 \
OUTPUT_DIR=eval_leagle_candidate256 bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

When calling the evaluator directly, the checkpoint determines whether the head is enabled by default. Use `--no-candidate-head` or `--candidate-head` to override it, `--no-candidate-rerank` for direct low-rank logits, `--candidate-rerank` for exact candidate rescoring, or `--candidate-top-k M` to select the number of candidates to rescore. Each NPU worker receives these arguments. `eval_config.json` records the effective switches, rank, candidate count and probability support. Forcing a head on a model without one raises an error. Loading also rejects missing, incorrectly shaped or non-finite low-rank weights. The candidate head is supported only for LEAGLE in this evaluator.

At `temperature>0` with exact rescoring, q is the temperature-scaled distribution renormalized over the rescored candidate logits. Outside the candidates, q=0. In direct low-rank mode q uses low-rank logits over the full draft vocabulary. Verification uses the actual q for acceptance and residual correction, so the target can still generate tokens outside the draft support. At `temperature=0`, greedy target verification corrects candidate errors. Candidate misses and low-rank score errors can reduce acceptance length. Even with a fixed seed, sampled text may differ from the dense draft. Evaluation overrides affect proposals and leave the checkpoint's training configuration intact.

Both modes are experiments in joint training from scratch. Using the low-rank head for the main output changes training gradients and the draft distribution, so measure acceptance length separately. You can change inference modes on the same checkpoint. Training the low-rank main output does not constrain its scores to match W, so switching back to exact W rescoring or the dense head may not improve results. The implementation keeps the full W matrix plus both low-rank matrices. It uses PyTorch projections and retains full-vocabulary-shaped logits by default. NPU training memory and inference throughput have not been benchmarked.

```bash
PYTHONPATH=src:hs_connectors/src python -m pytest tests/unit/models/test_leagle.py -q
PYTHONPATH=src:hs_connectors/src python -m pytest tests/unit/evaluate/test_leagle_offline_eval.py -q
PYTHONPATH=src:hs_connectors/src python -m pytest tests/unit/evaluate/test_eagle_inference_cache.py -q
PYTHONPATH=src:hs_connectors/src python -m pytest tests/unit/models/test_leagle_candidate_head.py tests/unit/evaluate/test_leagle_candidate_head.py -q
PYTHONPATH=src:hs_connectors/src python -m pytest tests/unit/models/test_leagle_candidate_loss.py -q
PYTHONPATH=src:hs_connectors/src python -m pytest tests/unit/models/test_leagle_training_diagnostics.py -q
```

The tests cover forward and gradient equivalence between shared loops and unrolled independent layers, cache length, isolation between packed documents and from future features, SDPA and eager attention, vocabulary mapping, agreement between autoregressive and parallel training trajectories, and activation checkpointing. Evaluation tests cover full acceptance, KV and feature rollback after rejection at the first or a later position, EOS and length boundaries, generation agreement on small Qwen3 models with different depths, loop counts and vocabularies, and the complete path from a saved checkpoint to JSONL results.

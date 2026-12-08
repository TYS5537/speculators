"""Independent Hugging Face greedy validation for DSpark evaluation."""

import torch
from transformers import GenerationConfig


@torch.inference_mode()
def check_greedy_output(
    target_model, input_ids, response, max_new_tokens, stop_token_ids
):
    """Audit against independent HF generation, with ordinary greedy settings."""
    if max_new_tokens == 0:
        expected = input_ids
    else:
        expected = target_model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            generation_config=GenerationConfig(
                do_sample=False,
                max_new_tokens=max_new_tokens,
                eos_token_id=stop_token_ids or None,
                pad_token_id=stop_token_ids[0] if stop_token_ids else 0,
                use_cache=True,
            ),
        )
    if not torch.equal(expected, response.output_ids):
        raise RuntimeError(
            "Speculative output differs from target-only greedy generation; "
            "check target numerical precision and attention backend"
        )

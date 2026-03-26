from typing import Tuple

import torch
from transformer_lens.HookedTransformer import HookedTransformer


def compute_function_vector(
    informative_activations: torch.Tensor,
    aies: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    flat = aies.flatten()
    topk_vals, topk_indices = torch.topk(flat, top_k)
    coords = torch.unravel_index(topk_indices, aies.shape)
    top_aie_indices = list(zip(*[c.tolist() for c in coords]))

    function_vector = torch.zeros(informative_activations.shape[-1])
    for layer, head in top_aie_indices:
        function_vector += informative_activations[layer, head, :]
    return function_vector


def intervene_with_function_vector(
    model: HookedTransformer,
    prompt: str,
    target_token: str,
    function_vector: torch.Tensor,
    layer: int,
    alpha: float = 1.0,
) -> Tuple[float, bool, str]:
    tokens = model.to_tokens(prompt)
    target_token_id = model.to_single_token(" " + target_token)

    def hook_fn(value, hook):
        value[0, -1, :] += alpha * function_vector
        return value

    with torch.no_grad():
        logits = model.run_with_hooks(
            tokens,
            fwd_hooks=[(f"blocks.{layer}.hook_resid_post", hook_fn)],
        )

    probs = torch.softmax(logits[0, -1, :], dim=-1)
    target_prob = probs[target_token_id].item()

    top_token_id = logits[0, -1, :].argmax().item()

    is_top_choice = top_token_id == target_token_id
    top_token_str = model.to_string(top_token_id)

    return target_prob, is_top_choice, top_token_str

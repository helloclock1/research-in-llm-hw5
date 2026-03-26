import torch
from transformer_lens import HookedTransformer


def get_head_activations(model: HookedTransformer, prompt: str) -> torch.Tensor:
    model.cfg.use_attn_result = True
    tokens = model.to_tokens(prompt)
    # activations = torch.zeros(model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_head)
    activations = torch.zeros(model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_model)

    hooks = []
    for l in range(model.cfg.n_layers):

        def make_hook(layer):
            def hook_fn(value, hook):
                activations[layer] = value[0, -1, :, :].detach()

            return hook_fn

        hooks.append((f"blocks.{l}.attn.hook_result", make_hook(l)))

    with torch.no_grad():
        model.run_with_hooks(tokens, fwd_hooks=hooks)

    model.cfg.use_attn_result = False

    return activations


def get_token_prob(model: HookedTransformer, prompt: str, target_token: str) -> float:
    tokens = model.to_tokens(prompt)
    target_token_id = model.to_single_token(" " + target_token)
    with torch.no_grad():
        logits = model(tokens)
    probs = torch.softmax(logits[0, -1, :], dim=-1)
    return probs[target_token_id].item()


def patch_and_get_prob(
    model: HookedTransformer,
    prompt: str,
    target_token: str,
    layer: int,
    head: int,
    patch: torch.Tensor,
) -> float:
    model.cfg.use_attn_result = True

    tokens = model.to_tokens(prompt)
    target_token_id = model.to_single_token(" " + target_token)

    def hook_fn(value, hook):
        value[0, -1, head, :] = patch
        return value

    with torch.no_grad():
        logits = model.run_with_hooks(
            tokens, fwd_hooks=[(f"blocks.{layer}.attn.hook_result", hook_fn)]
        )
    probs = torch.softmax(logits[0, -1, :], dim=-1)

    model.cfg.use_attn_result = False

    return probs[target_token_id].item()

from typing import List, Tuple

import torch
from tqdm import tqdm
from transformer_lens.HookedTransformer import HookedTransformer

from activations import get_token_prob, patch_and_get_prob


def compute_aie(
    model: HookedTransformer,
    informative_prompts: List[Tuple[str, str]],
    uninformative_prompts: List[Tuple[str, str]],
    informative_activations: torch.Tensor,  # [n_layers, n_heads, d_head]
) -> torch.Tensor:
    baselines = []
    for up in uninformative_prompts:
        prompt, answer = up
        baselines.append(get_token_prob(model, prompt, answer))
    aies = torch.zeros((model.cfg.n_layers, model.cfg.n_heads))
    with tqdm(
        total=model.cfg.n_layers * model.cfg.n_heads, desc="Computing AIE"
    ) as pbar:
        for layer in range(model.cfg.n_layers):
            for head in range(model.cfg.n_heads):
                mean_activation = informative_activations[layer, head, :]
                cies = []
                for i, (prompt, answer) in enumerate(uninformative_prompts):
                    baseline = baselines[i]
                    patched = patch_and_get_prob(
                        model,
                        prompt,
                        answer,
                        layer,
                        head,
                        mean_activation,
                    )
                    cie = patched - baseline
                    cies.append(cie)
                aies[layer, head] = torch.mean(torch.tensor(cies))
                pbar.update(1)
    return aies

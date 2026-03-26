import random
from typing import List, Tuple

from transformer_lens import HookedTransformer


def load_pairs(path: str) -> List[Tuple[str, str]]:
    pairs = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def is_answer_single_token(model: HookedTransformer, pair: Tuple[str, str]) -> bool:
    _, answer = pair
    tokens = model.to_tokens(" " + answer, prepend_bos=False)[0]
    if len(tokens) == 1:
        return True
    return False

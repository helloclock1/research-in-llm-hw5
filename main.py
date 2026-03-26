import random

import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer

from activations import get_head_activations
from aie import compute_aie
from data import is_answer_single_token, load_pairs
from fv import compute_function_vector
from prompts import sample_informative_prompt, sample_uninformative_prompt

random.seed(1489)
torch.manual_seed(1489)


N_INFORMATIVE_PROMPTS = 100
N_UNINFORMATIVE_PROMPTS = 25
DATASETS = {
    "adj_ant": {
        "train": "datasets/adjective-pairs.train.antonyms",
        "test": "datasets/adjective-pairs.test.antonyms",
    },
    "adj_syn": {
        "train": "datasets/adjective-pairs.train.synonyms",
        "test": "datasets/adjective-pairs.test.synonyms",
    },
    "noun_ant": {
        "train": "datasets/noun-pairs.train.antonyms",
        "test": "datasets/noun-pairs.test.antonyms",
    },
    "noun_syn": {
        "train": "datasets/noun-pairs.train.synonyms",
        "test": "datasets/noun-pairs.test.synonyms",
    },
    "verb_ant": {
        "train": "datasets/verb-pairs.train.antonyms",
        "test": "datasets/verb-pairs.test.antonyms",
    },
    "verb_syn": {
        "train": "datasets/verb-pairs.train.synonyms",
        "test": "datasets/verb-pairs.test.synonyms",
    },
}

# model = HookedTransformer.from_pretrained("qwen2.5-0.5b")
# model_name = "gpt2-medium"
# model_name = "qwen3-0.6b-base"
model_name = "gpt2"
# model_name = "gpt2-xl"
model = HookedTransformer.from_pretrained(model_name)
print("Model loaded")
print(model.cfg.n_params)


fvs = {}
for name, datasets in DATASETS.items():
    train_pairs = load_pairs(datasets["train"])
    words = [pair[0] for pair in train_pairs] + [pair[1] for pair in train_pairs]
    test_pairs = load_pairs(datasets["test"])
    informative_prompts = []
    uninformative_prompts = []
    with tqdm(total=N_INFORMATIVE_PROMPTS, desc="Sampling informative prompts") as pbar:
        while len(informative_prompts) < N_INFORMATIVE_PROMPTS:
            done = False
            while not done:
                prompt, answer = sample_informative_prompt(train_pairs, test_pairs, 10)
                done = is_answer_single_token(model, (prompt, answer))
            tokens = model.to_tokens(prompt)
            logits = model(tokens)
            next_token_raw = logits[0, -1, :].argmax().item()
            next_token = model.to_single_str_token(next_token_raw)
            if next_token.strip() == answer.strip():
                informative_prompts.append((prompt, answer))
                pbar.update(1)

    with tqdm(
        total=N_UNINFORMATIVE_PROMPTS, desc="Sampling uninformative prompts"
    ) as pbar:
        while len(uninformative_prompts) < N_UNINFORMATIVE_PROMPTS:
            done = False
            while not done:
                prompt, answer = sample_uninformative_prompt(words, test_pairs, 10)
                done = is_answer_single_token(model, (prompt, answer))
            uninformative_prompts.append((prompt, answer))
            pbar.update(1)

    informative_activations = []
    for prompt, _ in informative_prompts:
        activations = get_head_activations(model, prompt)
        informative_activations.append(activations)
    informative_activations = torch.stack(informative_activations)
    mean_activations = informative_activations.mean(dim=0)

    aies = compute_aie(
        model,
        informative_prompts,
        uninformative_prompts,
        mean_activations,
    )
    torch.save(aies, f"{model_name}_aie_{name}.pt")

    fv = compute_function_vector(
        mean_activations,
        aies,
        int(model.cfg.n_layers * model.cfg.n_heads * 10 / (28 * 16)),
    )  # scaling with roughly the same ratio as the paper

    torch.save(fv, f"{model_name}_fv_{name}.pt")

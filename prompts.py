import random
from typing import List, Tuple


def build_prompt(
    pairs: List[Tuple[str, str]], final_query: Tuple[str, str]
) -> Tuple[str, str]:
    prompt = ""
    for query, answer in pairs:
        prompt += f"Q: {query}\nA: {answer}\n\n"
    query_f, answer_f = final_query
    prompt += f"Q: {query_f}\nA:"
    return prompt, answer_f


def sample_informative_prompt(
    train_pairs: List[Tuple[str, str]],
    test_pairs: List[Tuple[str, str]],
    examples_per_prompt: int,
) -> Tuple[str, str]:
    sampled_train = random.sample(train_pairs, k=examples_per_prompt)
    sampled_test = random.choice(test_pairs)
    return build_prompt(sampled_train, sampled_test)


def sample_uninformative_prompt(
    words: List[str],
    test_pairs: List[Tuple[str, str]],
    examples_per_prompt: int,
) -> Tuple[str, str]:
    sampled_train = []
    for _ in range(examples_per_prompt):
        w1, w2 = random.sample(words, k=2)
        sampled_train.append((w1, w2))
    sampled_test = random.choice(test_pairs)
    return build_prompt(sampled_train, sampled_test)

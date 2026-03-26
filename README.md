# HW №5, Research in LLM

## Task 1, Induction Heads

We successfully construct induction head tandem, try to interpret the weight matrices and manually perform a forward pass for one of the examples.

## Task 2, Function Vectors

We observe that GPT-2 has some slight abilities of performing ICL, which emerges in different degree across both the task itself (finding a synonym/antonym) and the part of speech involved. We demonstrate that, to GPT-2, distinguishing between the two tasks is surprisingly difficult, with basically the same heads performing the tasks. We also show that applying same kind of techniques to a slightly larger model (specifically, Qwen 2.5 0.5B) does show slightly better ICL results.

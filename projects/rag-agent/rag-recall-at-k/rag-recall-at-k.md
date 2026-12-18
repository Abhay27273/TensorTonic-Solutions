## Evaluate retrieval before generation

If the answer model never receives the required evidence, prompt changes cannot recover it. Retrieval evaluation isolates this earlier stage so engineers know where the failure occurred.

## Ground truth

For each evaluation question, expected_ids records the source chunks that contain the evidence needed for a correct answer. These labels can be written by people or created from a trusted dataset.

## Recall@k

Let $R_k$ be the first k retrieved source ids and $E$ be the expected evidence ids:

$$
\operatorname{Recall@k} = \frac{|R_k \cap E|}{|E|}
$$

- The numerator counts expected sources found in the first k results.
- The denominator counts all unique sources required by the question.
- A score of 1.0 means all expected evidence was retrieved.
- A score of 0.0 means none of it was retrieved.

## Tiny example

Suppose:

- $R_2 = \{returns\text{-}01, shipping\text{-}02\}$
- $E = \{returns\text{-}01, warranty\text{-}01\}$

The intersection contains one of the two expected sources:

$$
\operatorname{Recall@2} = \frac{1}{2} = 0.5
$$

## Why k matters

Increasing k can improve recall because more results are inspected, but passing more chunks to the language model costs context space and may introduce distracting evidence. Evaluation helps choose that tradeoff using data.

## Complexity

Creating the two sets and their intersection takes O(k + |E|) expected time.
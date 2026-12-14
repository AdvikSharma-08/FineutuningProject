# Context: Learning Neural Networks and BERT for Weight-Space Research

## Purpose

This file captures the current learning discussion so it can be
continued in Codex CLI. The goal is to build a sound mathematical and
practical understanding of neural networks, tensors, and BERT before
implementing experiments for a small-budget model weight-editing /
adaptation research project.

## Learning preferences and approach

-   Explain concepts step by step, starting from the user's current
    understanding.
-   Use mathematics and explicit tensor dimensions throughout.
    Dimensions are especially important.
-   Explain what each matrix/tensor represents, how it is produced, and
    how it is consumed by the next operation.
-   Prefer conceptual understanding and small worked examples before
    introducing large codebases or opaque libraries.
-   Do not rush into weight editing or an LLM-based optimiser. First
    understand the model, establish baselines, and learn to inspect
    tensors in PyTorch.
-   Correct misconceptions carefully; distinguish simplified
    illustrations from exact implementation details.

## User's current understanding of a basic neural network

The user described a neural network as follows:

1.  Encode input data into numbers.
2.  Feed the numerical representation into an input layer.
3.  In a fully connected network, neurons connect to neurons in the next
    layer.
4.  A neuron computes an activation such as `activation_fn(w*x + b)`.
5.  Repeat through hidden layers until the output layer.
6.  Calculate a loss, likely cross-entropy for classification.
7.  Backpropagate using the chain rule to calculate derivatives of the
    loss with respect to weights.
8.  Update weights using a learning rate / gradient-based optimisation.

This is a good high-level understanding. Clarify that gradient descent
updates parameters (weights and biases), not neurons themselves. For a
batch, matrix notation is often more useful than describing individual
neurons.

## Research project context

The broader research interest is reducing the cost of
adapting/fine-tuning models for business tasks.

Ideas under consideration: - Inspect activations and model architecture
to give a future optimiser more informative input. - Explore
weight-space editing, potentially guided by a larger model. - Explore
selective retraining / selective LoRA informed by activation analysis. -
Compare intervention costs and task performance rather than assuming
weight editing is always best.

The immediate plan is deliberately more basic: 1. Choose a manageable
task and public checkpoints. 2. Reproduce baseline performance
consistently. 3. Learn tensors, model internals, and activation
inspection. 4. Compare correct and incorrect examples and inspect
internal representations. 5. Only then consider editing weights or
selectively training parameters.

A previously proposed initial task is SST-2 sentiment classification,
with two public BERT-family checkpoints of different
sizes/performance: - `gokuls/BERT-tiny-sst2` -
`textattack/bert-base-uncased-SST-2`

Treat model-card accuracy figures as reference points only.
Independently evaluate both under the same dataset split, tokenizer,
maximum sequence length, and checkpoint revision. Verify model
configurations and label mappings before running experiments.

## Concepts already covered: BERT architecture

### 1. Tokenisation and input dimensions

Example sentence:

> The movie was absolutely brilliant.

Illustrative token sequence:

``` text
[CLS] The movie was absolutely brilliant [SEP]
```

For this illustration: - Batch size: `B = 1` - Number of tokens
including special tokens: `T = 7` - Hidden dimension for the
illustrative BERT-Tiny configuration: `d = 128`

Token IDs have shape:

``` text
(B, T) = (1, 7)
```

Token IDs are integer lookup indices, not meaningful continuous
representations themselves.

### 2. Embeddings

The token embedding table is:

``` text
E_token: (V, d)
```

where `V` is vocabulary size and `d` is hidden dimension.

Looking up the embedding for each token produces:

``` text
E_token_lookup: (B, T, d) = (1, 7, 128)
```

BERT also adds positional embeddings because word order matters, and
segment/token-type embeddings in the standard BERT input representation.

Conceptually:

``` text
X_0 = E_token + E_position + E_segment
```

All terms are broadcast/constructed to compatible dimensions, giving:

``` text
X_0: (B, T, d) = (1, 7, 128)
```

### 3. Self-attention

This is the central architectural difference from a conventional FCN.
Each token can dynamically gather information from other tokens in the
same sequence.

Given:

``` text
X: (B, T, d)
```

Learned projection matrices:

``` text
W_Q, W_K, W_V: (d, d)
```

Produce:

``` text
Q = X W_Q
K = X W_K
V = X W_V
```

Each has shape:

``` text
(B, T, d)
```

Attention scores are calculated by:

``` text
S = Q K^T / sqrt(d_k)
```

For a single head in the illustrative example:

``` text
Q: (1, 7, 128)
K^T: (1, 128, 7)
S: (1, 7, 7)
```

Apply softmax along the key-token dimension:

``` text
A = softmax(S)
```

Each row of `A` sums to 1. `A[i, j]` represents how much query token `i`
weights key token `j`.

Then:

``` text
O = A V
```

Dimensions:

``` text
(1, 7, 7) @ (1, 7, 128) -> (1, 7, 128)
```

The output representation for each token now incorporates information
from the other tokens.

The earlier displayed attention matrix was only illustrative, not a real
attention matrix from a checkpoint.

### 4. Multi-head attention

For hidden dimension `d = 128` and `h = 2` heads:

``` text
d_head = d / h = 64
```

Each head produces an output of shape:

``` text
(B, T, 64)
```

Concatenating the two heads restores:

``` text
(B, T, 128)
```

A final output projection maps the concatenated result back into the
model hidden dimension.

For BERT-Base, the commonly used configuration is hidden dimension 768
and 12 heads, so each head has dimension 64.

### 5. Feed-forward network (FFN)

After attention, a position-wise feed-forward network processes each
token independently, sharing the same weights across token positions.

For the illustrative BERT-Tiny dimensions, with intermediate dimension
512:

``` text
W_1: (128, 512)
W_2: (512, 128)
```

Conceptually:

``` text
H = GELU(O W_1 + b_1)
Y = H W_2 + b_2
```

Shapes:

``` text
(B, T, 128) -> (B, T, 512) -> (B, T, 128)
```

The FFN does not mix information between tokens; self-attention does
that. The FFN transforms features within each token representation.

Transformer blocks also use residual connections and layer normalisation
around the attention and FFN sublayers.

### 6. One Transformer layer

Simplified flow:

``` text
Input hidden states                 (B, T, d)
        |
Multi-head self-attention           (B, T, d)
        |
Residual connection + LayerNorm
        |
Feed-forward network                (B, T, d_intermediate)
        |
Projection back to hidden size      (B, T, d)
        |
Residual connection + LayerNorm
        |
Output hidden states                (B, T, d)
```

The output shape matches the input shape, allowing Transformer layers to
be stacked.

The illustrative BERT-Tiny setup has 2 Transformer layers; BERT-Base has
12. Confirm the actual config of each selected checkpoint rather than
relying only on a generic architecture description.

### 7. Sentiment classification head

For SST-2, the final hidden states have shape:

``` text
H_final: (B, T, d)
```

The representation at the `[CLS]` position is selected:

``` text
h_CLS: (B, d)
```

A classification head maps it to two logits:

``` text
W_classifier: (d, 2)
logits = h_CLS W_classifier + b
logits: (B, 2)
```

Softmax can convert logits into class probabilities. Cross-entropy loss
compares the logits with the ground-truth class during training.

When fine-tuning the whole model, gradients flow through the
classification head and back through the Transformer layers and
embeddings. During inference, weights are fixed and activations are
computed for each input.

## Important distinction: weights vs activations

-   **Weights/parameters** are learned values stored in the model. They
    are generally fixed during inference.
-   **Activations** are intermediate values produced when a particular
    input passes through the network. They vary with the input.
-   A layer's output hidden-state tensor is one kind of activation, but
    not the only one. Q, K, V, attention scores, attention outputs, and
    intermediate FFN values are also tensors/activations.
-   For a Transformer hidden-state output, a typical shape is
    `(batch, tokens, hidden_dimension)`.
-   To inspect internal activations beyond layer outputs, use
    model-specific module access or PyTorch forward hooks.

## Important implementation note

For classification evaluation, use:

``` python
AutoModelForSequenceClassification
```

For example, to obtain classification logits and hidden states together,
load the sequence-classification model with `output_hidden_states=True`
(subject to the checkpoint's supported architecture).

`AutoModel` gives the base Transformer outputs and can be useful for
inspecting hidden states, but it does not necessarily include the
sequence-classification head or produce sentiment logits.

Do not assume every checkpoint has exactly the same model
class/configuration. Inspect its Hugging Face config and model card.

## Current next learning step

The next topic proposed is **how BERT is pretrained**, especially masked
language modelling (MLM), before being fine-tuned for SST-2
classification.

A good teaching sequence: 1. Explain the pretraining objective
intuitively. 2. Show how tokens are masked/replaced and how labels are
constructed. 3. Work through tensor dimensions for input IDs, attention
masks, hidden states, vocabulary logits, and MLM loss. 4. Explain why
bidirectional context matters and contrast it with next-token
prediction. 5. Explain how pretrained weights are reused for downstream
classification. 6. Then implement a small PyTorch/Transformers
inspection exercise and print actual tensor shapes from the selected
checkpoint.

## Suggested initial project structure

``` text
weight-space-lab/
├── models/
├── data/
├── experiments/
├── results/
├── src/
│   ├── load_models.py
│   ├── evaluate.py
│   └── metrics.py
└── README.md
```

Suggested Python environment:

``` bash
python -m venv .venv
source .venv/bin/activate
pip install torch transformers datasets scikit-learn matplotlib pandas
```

Start with baseline evaluation and record: - Exact checkpoint and
revision - Tokenizer - Dataset split - Maximum sequence length - Label
mapping - Accuracy and per-example predictions -
Confidence/probabilities - Inference time (with a consistent measurement
method)

Do not modify model weights until baseline results are reproducible.

## Teaching style for the continuation

Continue from the user's current understanding. The user explicitly
asked to step back and first explain everything they know about neural
networks before moving into BERT architecture. They have now given a
reasonable FCN/backpropagation explanation, and the BERT architecture
walkthrough above has been provided. Continue with the next topic only
after checking understanding where useful. Keep equations and dimensions
central, and distinguish illustrative dimensions from the exact
configuration of a real checkpoint.

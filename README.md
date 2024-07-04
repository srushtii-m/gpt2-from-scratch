# GPT-2

A GPT-2 style transformer trained on Tiny Shakespeare, scaling up from nanoGPT with real BPE tokenization, GELU activations, and flash attention optimization.

Follows Andrej Karpathy's [GPT-2 from scratch](https://github.com/karpathy/build-nanogpt) lecture.


```bash
# Standard GPT-2 training
python train_gpt2.py

# Flash attention optimized variant
python gpt2_train.py
```

## Architecture

GPT-2 style transformer with:
- **CausalSelfAttention** — scaled dot-product attention with bias mask
- **MLP** — feedforward with GELU activation (smoother than ReLU, used in GPT-2)
- **LayerNorm** — pre-norm style

**Hyperparameters**

| Parameter | Value |
|-----------|-------|
| `n_layer` | 12 |
| `n_head` | 12 |
| `n_embd` | 768 |
| `block_size` | 1024 |
| `vocab_size` | 50257 |

## Files

| File | Purpose |
|------|---------|
| `train_gpt2.py` | Main GPT-2 implementation |
| `gpt2_train.py` | Flash attention variant (`F.scaled_dot_product_attention`) |
| `bigram.py` | Baseline bigram model |
| `tokenization.ipynb` | Deep dive into BPE tokenization |
| `gpt-dev.ipynb` | Step-by-step development walkthrough |
| `play.ipynb` | Generation and testing |
| `encoder.json` / `vocab.bpe` | GPT-2 BPE tokenizer files |

## What I Learned

- How Byte Pair Encoding (BPE) tokenization works vs. character-level
- Why GELU outperforms ReLU in practice for transformers
- Flash attention — memory-efficient attention without storing the full attention matrix
- How GPT-2's architecture differs from the original "Attention Is All You Need" paper

## Tech Stack

Python · PyTorch

## References

- [Andrej Karpathy — Let's reproduce GPT-2 (YouTube)](https://youtu.be/l8pRSuU81PU)
- [Language Models are Unsupervised Multitask Learners — GPT-2 paper (Radford et al., 2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

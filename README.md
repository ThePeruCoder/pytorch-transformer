pytorch-transformer
===================

A Transformer written from scratch in PyTorch ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)), trained to translate English to Italian on [opus_books](https://huggingface.co/datasets/Helsinki-NLP/opus_books).

Quick Start
===========

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ThePeruCoder/pytorch-transformer
cd pytorch-transformer
uv sync
```

In `config.py`, change `"preload" : "None"` to `"preload" : None`. Then:

```bash
uv run train.py
cp weights/tmodel_19.pt .        # no trained weights are included
uv run validate.py
uv run translate.py "The whole family was assembled at dinner."
```

Use `uv run tensorboard --logdir runs` to watch the loss, and `attention_visualization.ipynb` to inspect attention.

Files
=====

* `model.py`: the Transformer (start here)
* `dataset.py`: padding and masks
* `train.py`: tokenizers, training loop, checkpoints
* `validate.py`: validation loss and sample translations
* `translate.py`: greedy decoding of one sentence
* `config.py`: settings and paths

Model and training
==================

| Model | Value |
| --- | --- |
| Encoder / decoder layers | 3 / 3 |
| Model dimension | 256 |
| Attention heads | 8 |
| Feed-forward dimension | 1024 |
| Normalization | Pre-norm |
| Dropout | 0.1 |
| Tokenizer | Word-level |
| Maximum sequence length | 350 tokens |
| Trainable parameters | 21,064,161 (about 21.1M) |

| Training | Value |
| --- | --- |
| Hardware | T4 GPU (Google Colab) |
| Epochs | 20 |
| Batch size | 16 |
| Optimizer | Adam, fixed learning rate 1e-4 |
| Label smoothing | 0.1 |
| Train / validation split | 90 / 10, random |

Results
=======

Validation loss is **3.7569**. This is optimistic: the split is not seeded, so many validation pairs were probably seen in training.

* Yes, sir. → Sì , signore .
* The whole family was assembled at dinner. → Tutta la famiglia era stata in casa .
* And I am a hard woman,--impossible to put off. → E io sono un ' donna che non possa essere .

Cross-attention, layer 0, heads 0 and 1 (columns: English; rows: Italian reference, which may not match the tokens that produced the weights):

![Cross-attention heatmaps](docs/cross_attention.png)

Known issues
============

* `preload = "None"` breaks fresh training (workaround above).
* Resuming does not restore model weights.
* `translate.py <index>` fails: it reads `tgt_text` instead of `target_text`.
* The validation split changes on every run.
* Notebook decoder labels come from the reference, but attention comes from the model's output.
* `train.py` hardcodes model sizes instead of reading `config.py`.

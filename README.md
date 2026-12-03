# Text-to-LoRA — Fine-Tuning with LoRA, Then Generating LoRA Weights from Text

![Text-to-LoRA](text-to-lora.svg)

Two hands-on experiments in one notebook: first, ordinary LoRA fine-tuning of a classifier; then a from-scratch re-implementation of the Text-to-LoRA idea — a hypernetwork that turns a plain-English description into LoRA weights, no training data required.

## What it does

**Part 1 — basic LoRA fine-tuning.** A DistilBERT sentiment classifier is fine-tuned on a small slice of IMDB with LoRA adapters, and the notebook compares accuracy before and after.

**Part 2 — Text-to-LoRA, mimicked.** A hypernetwork reads a text description (e.g. "Answer formally like a science professor"), generates LoRA adapter weights from it, injects them into a GPT-2 model, and the notebook compares the base model's output with the adapted model's output on the same prompt ("Why is the sky blue?").

## How it works

**Part 1.** `distilbert-base-uncased` is loaded for sequence classification (2 labels) on a 200-train / 50-test slice of IMDB. LoRA is attached with `peft` (`r=8`, `lora_alpha=16`, targets `q_lin`/`k_lin`/`v_lin`/`out_lin`, dropout 0.05), then trained for 1 epoch (AdamW, lr 2e-4, batch size 8, linear warmup). A baseline prediction is shown before training and the test accuracy after.

**Part 2.** GPT-2 is loaded as the base model with an untrained LoRA adapter (`r=4`, `lora_alpha=8`, targets `c_attn`/`c_proj`). A `LoRAHyperNet` (a small MLP: text embedding → 512 → `2 × hidden × r`) converts the mean token embedding of a description into base LoRA matrices A and B; fixed seeded random projections map those into each target layer's shapes, and `apply_hyper_lora` writes the scaled (0.05) weights into the model's `lora_A`/`lora_B` parameters. Generation is then compared side by side.

## How to run it

Open `Text_To_LoRA.ipynb` in Google Colab (or Jupyter) and run the cells top to bottom. It installs `transformers`, `datasets`, `accelerate`, `peft` and `torch`; it runs on CPU but is faster on GPU.

## Notes

- The hypernetwork in Part 2 is **not trained** — it is randomly initialized, so the demo shows the mechanism (description → weights → changed output), not a production-quality Text-to-LoRA model. Training the hypernetwork is left as the natural next step.
- Part 1 uses a deliberately tiny dataset (200 training examples, 1 epoch) as a quick demo; accuracy gains are small and illustrative.

## Origin

This project was split out of the [shilpathota/AI_ML](https://github.com/shilpathota/AI_ML) collection, where it lived as `Text_To_LoRA.ipynb`.

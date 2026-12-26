---
language:
  - en
  - id
license: apache-2.0
library_name: timm
pipeline_tag: image-classification
tags:
  - vision-transformer
  - agriculture
  - modernization
  - research-artifact
---

<h1 align="center">🍃 Mango Pest Identifier — Vision Transformer Adaptation</h1>

<p align="center">
  An unofficial, modernized re-implementation of a mango pest classification pipeline, updated from a VGG-16 + classical-augmentation baseline to a <strong>Vision Transformer</strong> with current training code.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="timm" src="https://img.shields.io/badge/timm-0077B5">
  <img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue">
  <img alt="Hugging Face" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-ffcf4b">
</p>

---

## 🔗 Relationship to Published Work

This repo builds on the problem domain of the ScienceDirect article (`S0168169919320800`), where the published study used **VGG-16** and classical/manual augmentation. Here, the task is re-implemented with a **Vision Transformer** architecture and updated training/augmentation code.

> ⚠️ **Status:** Unofficial modernized re-implementation — <em>not</em> a direct 1:1 port of the original VGG-16 pipeline.

## 🔍 Differences vs. Paper Baseline

| Aspect | This Repo | Published Article |
|--------|-----------|-------------------|
| **Architecture** | Vision Transformer | VGG-16 |
| **Augmentation & Training** | Modern transforms, resolution, optimizer, split (see code) | Classical/manual augmentation |
| **Verification** | Confirm exact dataset licensing & redistribution before publishing weights publicly | — |

## 📂 Dataset & Model

- **Dataset:** [Mendeley Data — 94jf97jzc8](https://data.mendeley.com/datasets/94jf97jzc8/1)
- **Model (weights):** [artha-agastya/mango-pest-classifier](https://huggingface.co/artha-agastya/mango-pest-classifier) on Hugging Face Hub

## ⚖️ Scope & Licensing

Portfolio / research benchmark only; no commercial warranty or redistribution of third-party raw datasets. Dataset licenses and terms were not independently cleared for commercial packaging — confirm before redistributing.

## 🛠 Usage

See `train_mango_pest.py` and the companion notebook for training and inference. Install dependencies with:

```bash
pip install -r requirements.txt
```

## 🤝 Commercial Inquiries

For custom edge distillation, evaluation pipelines, or enterprise deployments, see [SleepyNeuron](https://github.com/SleepyNeuron).

---

<p align="center">
  Built with 🇮🇩 by <a href="https://github.com/arthaAgastya">I Made Artha Agastya, Ph.D.</a> · Apache-2.0
</p>

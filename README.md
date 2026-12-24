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
dataset: https://data.mendeley.com/datasets/94jf97jzc8/1
model: https://huggingface.co/artha-agastya/mango-pest-classifier
Scope: Portfolio / research benchmark only; no commercial warranty or redistribution of third-party raw datasets.
Source check: Dataset licenses and terms were not independently cleared for commercial packaging.
---

# Mango Pest Identifier — Vision Transformer Adaptation

**Author:** I Made Artha Agastya, Ph.D.  
**Status:** Unofficial modernized re-implementation (not a direct 1:1 port of the original VGG-16 pipeline).

## Relationship to Published Work
This repository builds on the problem domain of the ScienceDirect article (`S0168169919320800`), where the published study used **VGG-16** and classical/manual augmentation. Here, the task is re-implemented using a **Vision Transformer** architecture and updated training/augmentation code.

## Differences vs. Paper Baseline
* **Architecture:** Vision Transformer (this repo) vs. VGG-16 (published article).
* **Augmentation & Training:** Document exact transforms, image resolution, optimizer, and dataset split here.
* **Verification:** Confirm exact dataset licensing and redistribution terms before publishing weights publicly.

## Commercial Inquiries
For custom edge distillation, evaluation pipelines, or enterprise deployments, see [SleepyNeuron](https://github.com/SleepyNeuron).

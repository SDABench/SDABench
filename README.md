<h1 align="center">SDABench</h1>
<p align="center"><strong>Are LLMs Ready for Scientific Discovery? A Capability-Oriented Benchmark for AI Scientists</strong></p>
<p align="center">
  <a href="https://arxiv.org/pdf/2607.11079"><img src="https://img.shields.io/badge/Paper-arXiv:2607.11079-B31B1B" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/SDABench/SDA-Synth"><img src="https://img.shields.io/badge/Dataset-SDA--Synth-326C83" alt="SDA-Synth"></a>
  <a href="https://huggingface.co/datasets/SDABench/SDA-Real"><img src="https://img.shields.io/badge/Dataset-SDA--Real-326C83" alt="SDA-Real"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-555555" alt="License"></a>
</p>

SDABench evaluates LLMs across **six scientific data analysis capabilities** (descriptive, exploratory, inferential, predictive, causal, mechanistic) and **five domains** (biology, chemistry, environment, geography, physics) in paired open-ended (OEQ) and multiple-choice (MCQ) formats.

<p align="center"><img src="assets/pipeline.png" alt="SDABench overview" width="100%"></p>

## Benchmark Overview

| Collection | Instances | Datasets | Capability Coverage | Split |
| --- | ---: | ---: | --- | --- |
| [SDA-Synth](https://huggingface.co/datasets/SDABench/SDA-Synth) | 6,000 | 50 | 1,000 each | `train` 3,600 · `test` 2,400 |
| [SDA-Real](https://huggingface.co/datasets/SDABench/SDA-Real) | 527 | 22 | 103 / 98 / 107 / 76 / 63 / 80 | Evaluation only (`test`) |

## Quick Start

```bash
git clone https://github.com/SDABench/SDABench && cd SDABench
python -m pip install -r requirements.txt huggingface_hub

hf download SDABench/SDA-Synth --repo-type dataset --local-dir sda_synth
hf download SDABench/SDA-Real --repo-type dataset --local-dir sda_real
```

Set `LLM_API_KEY` (any OpenAI-compatible chat-completions endpoint) and run:

```bash
# SDA-Synth OEQ (use --sample-per-task -1 for full test split; --dry-run to verify setup)
python evaluate.py --config configs/default_eval.json --model gpt-4o \
  --sample-per-task -1 --output-dir outputs/synth_oeq

# SDA-Real MCQ
python evaluate.py --config configs/default_eval.json --model gpt-4o \
  --questions sda_real/questions/questions_mcq.json \
  --answer-key sda_real/questions/answer_key_mcq.json \
  --data-root sda_real/data --sample-per-task -1 --output-dir outputs/real_mcq
```

Run tests: `python -m unittest discover -s tests`.

> **Note:** Model-generated Python runs locally; use a container or VM for live evaluations.

## Scoring

Only the final `answer` is scored. MCQ checks exact option label (`A`–`D`). OEQ uses deterministic validators (5% relative tolerance for numeric/sequence outputs; displayed precision for inferential statistics and causal effects; numerical equivalence on held-out grids for symbolic laws), with an optional GPT-4o textual fallback (`--no-llm-evaluator` disables it). See the [paper](https://arxiv.org/pdf/2607.11079) for details.

## License

Code: MIT. `SDA-Synth` and SDABench-authored questions/keys: CC BY 4.0. `SDA-Real` tables inherit upstream licenses (non-commercial research use only, with attribution). See [LICENSE](LICENSE).

## Citation

```bibtex
@article{sdabench2026,
  title   = {Are LLMs Ready for Scientific Discovery? A Capability-Oriented Benchmark for AI Scientists},
  author  = {The SDABench Authors},
  journal = {arXiv preprint arXiv:2607.11079},
  year    = {2026},
  url     = {https://arxiv.org/pdf/2607.11079}
}
```

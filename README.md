# Multi-turn cart tracking

Benchmark and code for testing how reliably small language models (0.8B to 12B) keep a shopping cart correct over a conversation.

After every message of a customer, the cart must be right. We compare three ways of keeping it:

| Setup | The model reads | The model writes |
| --- | --- | --- |
| A | the conversation so far | the whole cart |
| B | the conversation so far | only the changes (operations), and a program applies them |
| C | its own previous cart and the new message | only the changes (operations), and a program applies them |

Seven models are tested with three example conversations in the prompt (few-shot), and six of them also after LoRA training. The paper describes the method in full.

## Example

| Customer | Correct cart after the message |
| --- | --- |
| Alright, I'm going to buy 9 wool mittens by hespuro. | 9 mittens (hespuro, wool) |
| Alright, set the mittens to 12 in total. | 12 mittens (hespuro, wool) |
| Buy the same as the hespuro wool mittens again, but by klarvesta, then we continue. | 12 mittens (hespuro, wool), 12 mittens (klarvesta, wool) |

The products have three levels of detail: product and quantity (L1), also a unit (L2), and also brand, size and variant (L3). Everything the customer did not say is `null` in the cart.

## Folders

| Folder | Content |
| --- | --- |
| `data/benchmark-1.0` | the test set: 7,600 conversations, 38,800 messages |
| `data/training-1.0` | 4,000 training and 400 validation conversations |
| `data/catalog` | products with their units, sizes, variants and invented brands |
| `data/sentences` | the sentences with gaps that the messages are made from |
| `data/raw`, `data/styles` | the product names, and descriptions of speaking styles |
| `prompts` | example conversations for few-shot, and prompts of an unused local writer |
| `results` | model answers, scores and figures (see below) |
| `src/sim` | makes conversations and computes the correct cart after every message |
| `src/writer` | turns the operations into messages and adds typing errors and spoken style |
| `src/training` | LoRA training, and merging an adapter into its model |
| `src/evaluation` | system prompts, running the models, scoring, tables and figures |
| `jobs` | job scripts and the exact package versions |
| `tests` | tests |

## Data

The conversations are synthetic. A program draws the operations and computes the correct carts. A large language model wrote sentences with gaps in advance, and a program fills in products and amounts. The paper names the model and describes the checks.

- The test set uses products, brands and sentences that are not in the training set. The only exception is the part named `seen`, which has training products on purpose.
- Benchmark 1.0 is frozen. The hash of `test.jsonl` is in `manifest.json`, and a test fails if the file changes.

Each line of a `.jsonl` file is one conversation. `messages[i].text` is what the customer says, `conversation.turns[i].ops` are the correct operations, and `conversation.turns[i].cart` is the correct cart after that message.

Both sets can be built again and come out identical. Each command needs a folder that does not exist yet:

```bash
export PYTHONPATH=src
python3 -m writer.benchmark 1.0 --seed 2028 --out rebuilt-benchmark
python3 -m writer.training 1.0-rebuilt --seed 2029    # writes data/training-1.0-rebuilt
```

## Tests

The tests need Python 3.12 and pytest, and no GPU.

```bash
python3 -m pip install pytest
python3 -m pytest
```

## Running the models

The scripts in `jobs` were written for a PBS cluster with NVIDIA A100 GPUs (40 GB), and every run uses one GPU. On another system, change the `#PBS` lines, the `module` lines and the CUDA paths, or run the Python commands inside them directly.

1. Build the environments: `jobs/install_serve.sh` (vLLM, for running models), `jobs/install_train.sh` (training) and `jobs/install_plot.sh` (figures).
2. Download the models from Hugging Face. The exact versions are at the top of `src/evaluation/run.py`. The jobs work offline and read them from the cache.
3. Submit the jobs from the main folder:

```bash
# Few-shot, all three setups
qsub -v MODEL=qwen3.5-2b,DATA=data/benchmark-1.0/test.jsonl,OUT=results/benchmark-1.0,GOLD=core- jobs/eval.pbs

# LoRA training of one setup (A, B or C) with one seed (we used 42, 43 and 44)
qsub -v MODEL=qwen3.5-2b,SETUP=B,SEED=42 jobs/train.pbs

# Test of the trained models, after all three setups are trained
qsub -v MODEL=qwen3.5-2b,SEED=42,DATA=data/benchmark-1.0/test.jsonl,OUT=results/benchmark-1.0-lora-seed42,GOLD=core- jobs/eval_trained.pbs

# Time and energy per message
qsub -v MODEL=qwen3.5-2b,KIND=few-shot jobs/cost.pbs
```

Model names: `qwen3.5-0.8b`, `qwen3.5-2b`, `llama3.2-3b`, `qwen3.5-4b`, `llama3.1-8b`, `qwen3.5-9b` and `gemma4-12b` (few-shot only).

`GOLD=core-` also runs the main part of the benchmark with a correct history, where the model's earlier answers are replaced by the correct ones. This separates the effect of earlier mistakes from the effect of conversation length.

## Results

Messages with a fully correct cart (%), main part of the benchmark, each model continuing from its own answers. LoRA: the mean of three seeds, with the lowest and highest seed in brackets.

| Model | Few-shot A | Few-shot B | Few-shot C | LoRA A | LoRA B | LoRA C |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5 0.8B | 18.8 | 32.2 | 23.5 | 82.9 (81.8 to 83.6) | 83.2 (82.0 to 84.8) | 81.1 (78.9 to 83.0) |
| Qwen3.5 2B | 45.4 | 66.2 | 60.1 | 86.0 (83.8 to 87.3) | 86.9 (85.8 to 87.9) | 82.6 (80.1 to 84.4) |
| Llama 3.2 3B | 52.7 | 61.0 | 67.3 | 86.5 (85.6 to 87.9) | 86.7 (85.3 to 87.5) | 88.4 (88.1 to 88.9) |
| Qwen3.5 4B | 82.0 | 80.6 | 85.4 | 85.3 (84.1 to 86.7) | 88.3 (86.8 to 89.6) | 86.8 (85.9 to 87.6) |
| Llama 3.1 8B | 70.3 | 76.2 | 64.5 | 86.9 (83.9 to 91.5) | 87.9 (86.7 to 89.7) | 86.1 (83.2 to 89.8) |
| Qwen3.5 9B | 86.7 | 88.4 | 89.8 | 89.7 (89.0 to 90.4) | 85.7 (83.3 to 87.2) | 86.6 (85.3 to 88.8) |
| Gemma 4 12B | 90.3 | 91.9 | 90.6 |  |  |  |

| Folder | Content |
| --- | --- |
| `results/analysis` | the final numbers (`numbers.json`), the same as tables (`analysis.md`, `cost.md`), and the figures |
| `results/lenient-score` | the same numbers with the lenient score, and both scores side by side (`both.md`) |
| `results/few-shot` | answers and tables of the seven models without training |
| `results/lora-seed42`, `-seed43`, `-seed44` | answers and tables of the trained models |
| `results/cost` | answers with time and GPU energy per message (LoRA: seed 42) |

In `numbers.json`, `lora` is the mean of the three seeds, `by seed` holds every seed, and `setups` compares the three setups. `free` means that the model continued from its own answers, `gold` that it got the correct history.

**Strict and lenient score.** The product lists do not always split name and variant in the same way: "fresh basil" is a product name, but for cilantro "fresh" is a variant. The strict score is the main one. With it, "tea" with the variant "jasmine" is wrong for "jasmine tea". The lenient score compares the words of name and variant together and accepts this. Everything else has to be correct as before. It was added after the first results were known. All numbers in this README use the strict score.

**Figures of the paper**, all in `results/analysis`, with the strict score:

| Figure | File |
| --- | --- |
| 1 | `accuracy_by_length_and_detail.png` |
| 2 | `accuracy_by_message.png` |
| 3 | `energy_per_message.png` |
| 4 | `mistakes_after_lora.png` |

The two figures that start with `extra_` are not in the paper. They show references and corrections, and values that the user never said.

There is one packed file of answers per model, setup and mode. The `.json` file next to it records the exact model version, prompts, package versions and training settings of the run. The `git_commit` in these records belongs to our internal repository. `SHA256SUMS` holds the hashes of the unpacked files.

All numbers can be computed again from the answers, without a GPU:

```bash
find results -name "*.jsonl.xz" -exec xz -dk {} +
export PYTHONPATH=src
R=results
ANSWERS="few-shot=$R/few-shot lora=42:$R/lora-seed42,43:$R/lora-seed43,44:$R/lora-seed44"
python3 -m evaluation.analysis data/benchmark-1.0/test.jsonl rebuilt $ANSWERS
python3 -m evaluation.analysis data/benchmark-1.0/test.jsonl rebuilt-lenient $ANSWERS --lenient
python3 -m evaluation.two_scores rebuilt rebuilt-lenient > rebuilt-lenient/both.md
python3 -m evaluation.cost_tables rebuilt few-shot=$R/cost/few-shot lora=$R/cost/lora
python3 -m evaluation.figures rebuilt          # these two need matplotlib
python3 -m evaluation.extra_figures rebuilt
```

## Licence

MIT, see [LICENSE](LICENSE).

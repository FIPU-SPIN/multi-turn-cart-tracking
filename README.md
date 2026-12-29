# Multi-turn cart tracking

Benchmark and code for testing how reliably small language models (0.8B to 12B) keep a shopping cart correct over a conversation.

After every message of a customer, the cart must be right. We compare three ways of keeping it:

| Setup | The model reads | The model writes |
| --- | --- | --- |
| A | the conversation so far | the whole cart |
| B | the conversation so far | only the changes (operations), and a program applies them |
| C | its own previous cart and the new message | only the changes (operations), and a program applies them |

Seven models are tested with three example conversations in the prompt (few-shot), and six of them also after LoRA training. The paper describes the method in full.

**Status:** code and data are complete. The model answers, scores and figures will be added when all training runs are finished.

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
| `data/raw`, `data/styles` | product names of the earlier study, and descriptions of speaking styles |
| `prompts` | example conversations for few-shot, and prompts of an unused local writer |
| `src/sim` | makes conversations and computes the correct cart after every message |
| `src/writer` | turns the operations into messages and adds typing errors and spoken style |
| `src/training` | LoRA training, and merging an adapter into its model |
| `src/evaluation` | system prompts, running the models, scoring, tables and figures |
| `jobs` | job scripts and the exact package versions |
| `tests` | tests |

## Data

The conversations are synthetic. A program draws the operations and computes the correct carts. A large language model wrote sentences with gaps in advance, and a program fills in products and amounts. The paper names the model and describes the checks.

- The product names come from [noisy-json-parsing](https://github.com/FIPU-SPIN/noisy-json-parsing).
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

# LoRA training of one setup (A, B or C) with one seed
qsub -v MODEL=qwen3.5-2b,SETUP=B,SEED=42 jobs/train.pbs

# Test of the trained models, after all three setups are trained
qsub -v MODEL=qwen3.5-2b,SEED=42,DATA=data/benchmark-1.0/test.jsonl,OUT=results/benchmark-1.0-lora,GOLD=core- jobs/eval_trained.pbs

# Time and energy per message
qsub -v MODEL=qwen3.5-2b,KIND=few-shot jobs/cost.pbs
```

Model names: `qwen3.5-0.8b`, `qwen3.5-2b`, `llama3.2-3b`, `qwen3.5-4b`, `llama3.1-8b`, `qwen3.5-9b` and `gemma4-12b` (few-shot only).

`GOLD=core-` also runs the main part of the benchmark with a correct history, where the model's earlier answers are replaced by the correct ones. This separates the effect of earlier mistakes from the effect of conversation length.

## Licence

MIT, see [LICENSE](LICENSE).

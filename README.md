# HyPIC

This repository contains the offitial implementation of the NeurIPS'26 paper "Bridging the Gap: Position-Independent Cache Reuse
for Hybrid SSM-Attention Architectures".

## 1. Environment & Installation

All supported models share a **single unified Python 3.12 environment**:

```bash
uv venv --python 3.12
source .venv/bin/activate

# Install PyTorch, Transformers (>=5.3.0), FLA, Mamba-SSM, Causal-Conv1d, and HyPIC
uv pip install -e .
uv pip install causal-conv1d==1.6.1 mamba-ssm==2.3.1
```

Core package versions:

- `torch==2.10.0`
- `transformers==5.3.0`
- `fla-core==0.4.0`
- `mamba-ssm==2.3.1`
- `causal-conv1d==1.6.1`

## 2. Prepare the Datasets

Processed benchmark files are stored under `datas/` (`hotpotqa`, `musique`, `narrativeqa`, `samsum`, `lcc`, `passkey`, `kv_retrieval`, `longbook_qa_eng`).

To regenerate them from raw [LongBench](https://huggingface.co/datasets/zai-org/LongBench) or [InfiniteBench](https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench) `.jsonl` files:

```bash
uv pip install -e ".[preprocess]"

python scripts/preprocess_longbench.py \
    --input_dir /path/to/longbench \
    --output_dir datas \
    --embedding_model /path/to/bge-base-en-v1.5

python scripts/preprocess_infinitebench.py \
    --input_dir /path/to/InfiniteBench \
    --output_dir datas \
    --embedding_model /path/to/bge-base-en-v1.5
```

## 3. Run Evaluation

Use the unified `benchmarks/evaluate.py` script (or the `hypic-eval` CLI command). Model architecture is automatically detected from `--model_id` (or can be specified explicitly with `--model_type`):

Supported `--eval_algo` values are `full_recompute`, `hypic`, `average`, and `a_decay`. The `--anchor_k` option applies only to `hypic`.

### Kimi-Linear

```bash
CUDA_VISIBLE_DEVICES=0,1 python benchmarks/evaluate.py \
    --model_id /path/to/Kimi-Linear-48B-A3B-Instruct \
    --dataset hotpotqa \
    --eval_algo hypic \
    --k 5 \
    --anchor_k 64
```

### Nemotron-H

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/evaluate.py \
    --model_id /path/to/Nemotron-H-8B-Reasoning-128K \
    --dataset hotpotqa \
    --eval_algo hypic \
    --k 5 \
    --anchor_k 64
```

### Qwen3.5 / Qwen3.5-MoE

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/evaluate.py \
    --model_id /path/to/Qwen3.5-9B \
    --dataset hotpotqa \
    --eval_algo hypic \
    --k 5 \
    --anchor_k 64

CUDA_VISIBLE_DEVICES=0,1,2,3 python benchmarks/evaluate.py \
    --model_id /path/to/Qwen3.5-122B-A10B \
    --dataset hotpotqa \
    --eval_algo hypic \
    --k 5 \
    --anchor_k 64
```
# KV cache compression: accuracy (PyTorch)

Accuracy of five KV cache compression methods on Llama 3.1 8B-Instruct, Qwen 3.5 9B and CodeLlama 7B, with the code, the
compression maps and our results. The compression is simulated in PyTorch: dropped or rounded values are replaced in
the cache, and the model runs as usual.

| Method | What it stores | Folder |
|---|---|---|
| vector | per value: the largest-magnitude values of each 128-value vector, and a 1-bit-per-value mask | `vector_spatial_quant/` |
| spatial | adjacent tokens merged in pairs: their mean direction plus 0, 16 or 32 entries of the half-difference, chosen per 32-token window | `vector_spatial_quant/` |
| quant | int4 per value in blocks of 32, with one int8 outlier per block (5.0 bits per value) | `vector_spatial_quant/` |
| checksparse | per KV head: tiles of 8 values, the lowest-L1 tiles dropped | `checksparse_sparsify/` |
| sparsify | 4:8: in every tile of 8 values, the 4 largest kept | `checksparse_sparsify/` |

Models and tasks: Llama 3.1 and Qwen 3.5 (thinking off) on C-Eval (5-shot), GSM8K and HumanEval; CodeLlama 7B on HumanEval.

## Setup and running

```bash
./setup.sh                      # .venv with the pinned versions (requirements.txt), then the CPU tests
source .venv/bin/activate
hf auth login                   # Llama 3.1 and CodeLlama are gated: first accept their terms on Hugging Face

./run.sh --ours                                   # our results as tables (no GPU)
./run.sh --method vector --model llama            # evaluate our maps: dense, then each map, on the model's tasks
./run.sh --method checksparse                     # all three models
./run.sh --method spatial --model qwen --calibrate    # search the maps again first, then evaluate them
```

You need Linux with NVIDIA GPUs for the runs; `--ours` and the tests run without one. Each GPU holds one copy of the
model (14 to 19 GB of weights in bfloat16, plus the cache); our results were produced on A100s. Every GPU in
`CUDA_VISIBLE_DEVICES` (or every GPU, when it is unset) takes part. Runs resume: a finished run is skipped when the
command is started again.

**HumanEval executes code written by the model.** Run it on a machine or in a container where that is acceptable.

## Maps and calibration

A map says how much each layer's K and V are compressed (vector, spatial, checksparse, sparsify). Every map was
found by a greedy search that keeps the KL divergence to the dense model low on a calibration set of 512 examples
from four domains (WikiText-2, ARC-Challenge, GSM8K train, MBPP train), none of them an evaluation benchmark. The
maps and the calibration sets are included, so `--calibrate` is optional. A search takes many GPU hours: on 4 A100s
from hours (sparsify) to about a day (checksparse on Llama 3.1 or CodeLlama). Quant has no map: its format is the
same everywhere.

Spatial weights each key dimension's error by the mean squared query in that dimension and KV head, E[q²], measured on two WikiText-2 train
prefixes of 1536 tokens (`official_<model>/query_weights.pt`; minutes on one GPU). `--calibrate` measures them again
before its search and keeps the shipped file as `query_weights_shipped.pt`; on its own:
`python compression_topics/spatial/scripts/query_weights.py --model llama --replace` (in `vector_spatial_quant/`).

## What differs between the two folders

The two folders were developed separately and are shipped as they produced their results. Two choices differ:

| | `vector_spatial_quant/` | `checksparse_sparsify/` |
|---|---|---|
| Uncompressed tokens | vector: the first 4 tokens and each query's 32 most recent keys are read uncompressed, also inside the prompt (as `checksparse_sparsify/`'s `--window`); spatial: the newest incomplete 32-token window, with the prompt's earlier tokens read compressed. | with `--window` results: the first 4 tokens and each query's 32 most recent keys are read uncompressed, also inside the prompt |
| Reported saving | nominal: the map's saving as if every token were compressed (net of the format's metadata) | net: after the mask and the tokens read uncompressed |

## Where things are

| Path | What it is |
|---|---|
| `run.sh`, `setup.sh`, `requirements.txt` | the entry point, the environment |
| `vector_spatial_quant/compression_topics/` | the methods (`vector/`, `spatial/`, `mixed_precision/`) and the scripts behind each result: `kl_greedy/scripts/rerun.py` (vector, and spatial's KL scores), `spatial/scripts/pytorch_spatial.py`, `mixed_precision/scripts/report.py` |
| `vector_spatial_quant/engine/` | the cache hook, the map search and the task runner (lm-eval) |
| `vector_spatial_quant/catalog/` | models, tasks, calibration sets |
| `vector_spatial_quant/ours/` | our results: tables per model and method, the mixed precision report, `results.json` (every run's identity and scores) |
| `checksparse_sparsify/` | its own README: methods, maps, results (`results/summary.csv`), map search |
| `VERSION` | the code version of this package |

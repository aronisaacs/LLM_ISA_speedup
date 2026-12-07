# Mixed-precision accuracy results

Per-question logs (`*.samples.jsonl`), `results.json` and timings from the DGX. Llama 3.1 8B-Instruct, Qwen3.5-9B, CodeLlama 7B; every layer's K and V quantized post-RoPE; no calibration, no exact window; query at full precision.

- `report/`: the reported numbers. Dense vs int4 + 1 int8 per block, every model and contract task, full sets (DGX job 3149; `scripts/report.py`, whose `--summary` prints the paired table).
- Exploratory studies, whose scripts and variants were deleted once the format was fixed (last on main at 9aa4b4c78):
  - `int4_first/` (job 3087): Llama, dense / plain int4 / int3 / int2; GSM8K first 400.
  - `outliers_first/` (job 3101): Llama, dense / int4 + 0, 1, 2 int8 per block; GSM8K first 400.
  - `outliers_models/` (job 3135): Qwen and CodeLlama, the same variants.
  Their tags: `int4` / `int4_o0` = plain q4_0, `int4_oK` = K int8 outliers per block, `int3` / `int2` = 3- / 2-bit codes.

# RPent Multi-Turn Qwen3.5-4B SFT Guide (`rpent-qwen3.5-sft`)

This branch (`rpent-qwen3.5-sft` on `zhexuanxu/ms-swift`, branched from upstream `modelscope/ms-swift`) contains targeted fixes and a production training recipe so that **RPent multi-turn multimodal agent trajectories** (with dynamic compaction-chain splitting and per-message `loss: false` masking) train cleanly on **Qwen3.5-4B** up to **65,536 context length** and hand off bit-accurately to **RLinf / SGLang Async GRPO**.

---

## What This Branch Fixes (7 Targeted Patches)

1. **`LossScale` trailing `SUFFIX` mask leak** (`swift/loss_scale/base.py`):
   - Upstream reset `loss = None` when rendering `ContextType.SUFFIX` (`<|im_end|>\n`), causing the final `<|im_end|>\n` of a turn marked `"loss": false` to still receive `loss_scale = 1.0`.
   - Fix: Track `last_response_loss` from the preceding `ContextType.RESPONSE` and propagate `loss = False` to its immediately following `ContextType.SUFFIX`.

2. **Arrow `None` padding shadowing `tool_call` `loss: false`** (`swift/template/base.py`):
   - HuggingFace Datasets / PyArrow pads optional dict fields (`loss`, `loss_scale`) with `None` across rows. Upstream `_preprocess_tool_call` checked `if key in msg and key not in merged_message`, so a leading `None` shadowed an explicit `False` on subsequent parallel `tool_call` messages.
   - Fix: Only propagate non-`None` values (`if msg.get(key) is not None and merged_message.get(key) is None`).

3. **Multimodal `<tool_response>` follow-up `user` messages vs `last_user_index`** (`swift/template/base.py`):
   - RPent attaches tool-returned camera images inside `<tool_response>...</tool_response>` user turns (matching Qwen3.5's native `chat_template.jinja`). Upstream unconditionally treated `tool + user` follow-ups as a new human user boundary (`_get_last_user_index`), diverging from Qwen3.5 HF `chat_template.jinja`.
   - Fix: Exclude `<tool_response>...</tool_response>` user turns from `_get_last_user_index` while preserving `_tool_user_followup` prompt rendering.

4. **Zero-valid-token micro-batch `NaN` protection** (`swift/template/base.py`):
   - When all tokens in a micro-batch are masked (`-100`), `CrossEntropyLoss` returns `NaN`, and `NaN * (0 / num_items_in_batch)` yields `NaN` gradients.
   - Fix: Short-circuit `valid_tokens == 0` in `compute_sft_loss` to `logits.sum() * 0.0` (finite zero loss with exact zero gradients).

5. **Sequence Parallelism (`sp > 1, dp > 1`) `eval_loss` reduction group** (`swift/trainers/seq2seq_trainer.py`, `swift/loss/causal_lm.py`):
   - Upstream called `dist.all_reduce(num_items_in_batch)` over the default global world group instead of `sequence_parallel.sp_group`, dividing `eval_loss` by `dp_world_size`.
   - Fix: Pass `group=sequence_parallel.sp_group` and clamp the denominator to `>= 1`.

6. **Bit-identical HF/SGLang image preprocessing (`SWIFT_USE_HF_IMAGE_PROCESSOR=1`)** (`swift/template/templates/qwen.py`):
   - Upstream `qwen_vl_utils.fetch_image` resizes with PIL `BICUBIC` and defaults to `512x512` `max_pixels` when `MAX_PIXELS` is unset, whereas HF/SGLang uses `Qwen2VLImageProcessorFast` (`shortest_edge=65536`, `longest_edge=16777216`, `torchvision` resize).
   - Fix: Add `SWIFT_USE_HF_IMAGE_PROCESSOR=1` to load raw RGB images and delegate resize/normalization directly to `processor.image_processor(..., do_resize=True)` (100% bit-identical `pixel_values` & `image_grid_thw` with RLinf SGLang). Also inherit `min_pixels` / `max_pixels` from `processor.image_processor.size` when env vars are unset.

7. **SGLang / RLinf Megatron checkpoint compatibility** (`swift/model/models/qwen.py`, `swift/trainers/mixin.py`):
   - Add `additional_saved_files=['chat_template.jinja', 'video_preprocessor_config.json']` on `qwen3_5` `ModelMeta`.
   - In `_save`, restore `use_cache: true` in the saved `config.json` (previously left `false` by gradient checkpointing) and set `mtp_num_hidden_layers: 0` when no `mtp.*` weights are present in the saved checkpoint.

---

## Expected Dataset Format (from `RPent/robots/rl/sft_export.py`)

Export RPent `schema_version: 3` compaction-chain trajectories to `ms-swift` JSONL:

```bash
python -m robots.rl.sft_export \
    --input /path/to/sft_data \
    --output /path/to/sft_export/ms_swift_train.jsonl \
    --format ms_swift \
    --split-compaction-chains \
    --mask-retry-turns \
    --mask-empty-thinking \
    --drop-truncated-final-turn \
    --drop-infra-errors \
    --max-seq-tokens 65536 \
    --verify-tokenizer /path/to/Qwen3.5-4B \
    --verify-ms-swift \
    --ms-swift-repo /path/to/ms-swift
```

Each JSONL line represents one compaction-chain training sample (`tools`, `messages`, `images`). Carried-over prefix turns from prior chains and retry turns carry `"loss": false` so the model only trains on newly generated valid turns in each chain while conditioning on the exact compacted context seen during RL rollout.

---

## Launching Training (8× H100, 64K Context)

```bash
MODEL_PATH=/path/to/Qwen3.5-4B \
DATASET_PATH=/path/to/sft_export/ms_swift_train.jsonl \
OUTPUT_DIR=/path/to/outputs/qwen3_5_4b_rpent_sft \
bash examples/train/multimodal/rpent_qwen3_5_4b_sft.sh
```

### Critical Constraints for Qwen3.5-4B

- **`--sequence_parallel_size 4` (never `8`)**: `Qwen3.5-4B` has `num_key_value_heads=4`; `sp=8` crashes `Qwen3_5GatedDeltaNet`.
- **`CELOSS_PARALLEL_SIZE=2048`**: Required whenever `sequence_parallel_size > 1` on Qwen3.5 (`vocab_size=248320`) to avoid 24.4 GiB logits OOM at 64K context.
- **`--lazy_tokenize false` + `--truncation_strategy delete`**: With default `lazy_tokenize=true`, `ms-swift` replaces over-length samples with random retries instead of dropping them cleanly.
- **`--preserve_thinking true`**: Keeps `<think>...</think>` blocks across all multi-turn assistant messages (matching SGLang / RLinf Qwen3.5 rollout).
- **`--deepspeed zero2`**: Preserves FP32 `linear_attn.A_log` and norm parameters stably.

---

## Running Unit Tests

```bash
pytest tests/template/test_rpent_qwen3_5.py -v
```

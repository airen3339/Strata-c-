# OMP-v3 LoRA exporter path audit

Date: 2026-12-09

## Executive result

**Resolved at the source/pipeline level.** The 30-pair discrepancy between the PEFT Safetensors inventory (250 A/B pairs) and the published LoRA GGUF inventory (220 A/B pairs) is explained by OMP-v3's explicit post-conversion `merge-qkv-gate` transformation. It is not a missing-weight defect and it is not performed by the generic llama.cpp LoRA converter.

The GGUF inventory contains one `attn_qkv_gate` A/B pair per linear-attention block, while the Safetensors inventory contains separate `in_proj_qkv` and `in_proj_z` pairs. Their shapes are consistent with concatenation, but the current exporter path explicitly avoids the normal shared-input fusion for LoRA tensors.

Therefore, the earlier statement that the 30 pairs were fused by the exporter must remain a hypothesis, not a confirmed explanation.

## Source evidence

Pinned source files inspected from `ggml-org/llama.cpp` master:

- `convert_lora_to_gguf.py`, blob `a6c9002aa6e78e8d87a52c0c40ef4ab23dc34c2e`
- `conversion/qwen.py`, blob `f65aea3569828d3793785562a66080cbace65c21`
- `conversion/qwen4exp.py`, blob `409fe405c4c070f4c2f96c093e291ef4230f9aae`

The Qwen4 model class declares the shared-input mapping:

- GGUF `ATTN_QKV_GATE` is the concatenation of the `ATTN_QKV` and `ATTN_GATE` model tensors for linear-attention blocks.
- The generic `_LinearAttentionVReorderBase._merge_shared_input()` normally concatenates the two halves along dimension 0.

However, that method has an explicit bypass condition:

`hasattr(data, "get_lora_A_B")`

The LoRA converter wraps each A/B pair in `LoraTorchTensor`, which exposes `get_lora_A_B()`. Consequently, this current code path yields the LoRA tensor without applying the shared-input merge. The converter then writes the mapped tensor's `.lora_a` and `.lora_b` components separately.

This is direct source evidence about the inspected current revision. It does **not** prove which exact llama.cpp revision or exporter implementation produced the already-published OMP-v3 GGUF.

## QSA indexer check: not a blocker for this GGUF runtime packer

The audited MTP GGUF contains three indexer tensors under `blk.40.indexer.*`. The Safetensors path in Strata's `qwen4_mtp_rt.py` optionally packs the HF indexer projection and its two layer norms. The GGUF path does not pack those tensors.

Inspection of `engine/src/core/mtp.cpp` shows the drafter's own attention path is explicitly documented as dense attention with no indexer state read. The required-weight list also does not require indexer tensors. For this runtime implementation, their omission from the GGUF packer's dense output is therefore not evidence of a missing required runtime tensor. Keep the extra source tensors in the audit inventory; do not silently discard them from provenance records.

## Required next verification

1. Recover the exact llama.cpp commit/version and command used to produce the published OMP-v3 LoRA GGUF.
2. Inspect that exact revision's Qwen4 remapping and LoRA converter behavior.
3. Reconstruct the expected `attn_qkv_gate` A/B pair from the Safetensors `in_proj_qkv` and `in_proj_z` pairs only if the historical exporter confirms the operation and ordering.
4. Numerically compare the reconstructed pair with the GGUF tensors, accounting for GGUF's dimension-order convention and any required V-head permutation.
5. If the exact exporter revision cannot be recovered, report the pair-count reconciliation as unresolved. Do not label it a proven fusion or a missing-weight defect.

## Decision

- MTP GGUF indexer omission: not a blocker for the inspected Strata MTP runtime path.
- LoRA GGUF versus PEFT Safetensors: structural counts remain reconcilable in principle, but the 30-pair mapping is **unverified** and current llama.cpp master source does not establish it.
- Do not merge the adapter, alter tensor names, or use this LoRA GGUF as a validated equivalent until the historical exporter path or a numerical comparison closes the gap.


## Confirmed OMP-v3 post-conversion transformation

The original OMP-v3 repository source provides the missing provenance:

- [tools/lora_adapters.py](https://github.com/wolfiesch/omp-lora/blob/4db1d5a80d70f230c5a3c66ad59482e5dbfc2d16/tools/lora_adapters.py), commit `4db1d5a80d70f230c5a3c66ad59482e5dbfc2d16`.
- [docs/pipeline.md](https://github.com/wolfiesch/omp-lora/blob/bac521d9cce5243e50172dace8892c5c4da703bb/docs/pipeline.md), commit `bac521d9cce5243e50172dace8892c5c4da703bb`, explicitly records the order: llama.cpp `convert_lora_to_gguf.py`, then `tools/lora_adapters.py merge-qkv-gate`.
- The [published LoRA model card](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) describes the GGUF as an F16 llama.cpp adapter with merged `attn_qkv_gate` tensors.

### Exact matrix construction

For each linear-attention block, the generic converter emits two independent LoRA updates:

`ΔWq = Bq @ Aq` and `ΔWz = Bz @ Az`, each of rank `r=16`.

The OMP utility creates one adapter for the base model's concatenated projection:

- `Amerged = concat(Aq, Az, axis=0)`, producing rank `2r=32`.
- `Bmerged` is block diagonal, with `Bq` in the upper-left block and `Bz` in the lower-right block.
- It multiplies `Bmerged` by `2.0`.

Thus:

`Bmerged @ Amerged = [Bq @ Aq ; Bz @ Az]` before the scale correction.

The correction is required because llama.cpp applies the adapter scale as `alpha / rank`: doubling the rank from 16 to 32 halves the scale, so doubling `Bmerged` preserves the original effective update at the same `adapter.lora.alpha`. The utility's docstring explicitly explains this scaling, and its implementation performs the concatenation, block-diagonal assembly and multiplication by 2.

### Count reconciliation

- PEFT Safetensors: 250 A/B pairs = 500 individual tensors.
- Generic converter output before OMP fix-up: 250 pairs; the 30 linear-attention blocks have separate QKV and gate pairs.
- OMP fix-up: each of those 30 pairs-of-pairs becomes one fused A/B pair. Four tensors become two per block, a reduction of 60 individual tensors overall.
- Published LoRA GGUF: 220 A/B pairs = 440 individual tensors.

This exactly explains the observed 500-to-440 tensor count. The audited published GGUF has `attn_qkv_gate` A shape `[2048, 32]` and B shape `[32, 12288]` in the audit's GGUF dimension convention, consistent with rank 32.

### What is and is not proven

**Proven by source and artifact structure:** the intended OMP transformation, the exact algebra, the scaling correction, the 30-block scope, the published tensor naming, and the 60-tensor count reduction.

**Not yet independently recomputed from the two local binary files:** a per-layer numerical comparison of each published GGUF A/B pair against the result of applying the OMP utility to the raw converter output. That is a useful integrity check, but the discrepancy itself is no longer unresolved and should not be described as missing weights.

The earlier generic-converter-only conclusion is superseded by this section.

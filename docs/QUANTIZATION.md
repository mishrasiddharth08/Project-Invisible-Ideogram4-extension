# Precision formats and adapter validation

“Loader path” means the code knows how to dispatch a compatible file. “Live-tested” means a real generation was completed. Neither means every conversion, GPU or model family is supported.

## Format matrix

| Format/layout | Diffusion checkpoint | Qwen conditioning encoder | Local Magic Prompt |
|---|---|---|---|
| Plain BF16/FP16 | Direct load, BF16 working compute where available; 4.6 BF16 live-tested | Direct load; BF16 live-tested | Complete BF16 encoder live-tested for text and reference editing |
| Plain FP32 | Direct load/cast to working compute dtype | Direct load/cast | Physical FP32 head accepted; complete FP32 execution not separately live-tested |
| INT8 tensorwise / ConvRot | Forge mixed-precision ops; 4.6 INT8 ConvRot live-tested | Forge mixed-precision ops; local INT8 ConvRot live-tested | Local complete INT8 ConvRot encoder completed real caption expansion and image generation |
| Scaled FP8 E4M3 | Portable weight-only FP8 loader; 4.6 live validation pending | Portable `Fp8Linear`; 4.6 live validation pending | Recognized backend accepted if full vision/head remain; live test pending |
| NF4 bitsandbytes | Prequantized CUDA/bitsandbytes path; exact file/layout required, 4.6 live validation pending | Prequantized language-only CUDA/bitsandbytes path | Rejected: this path discards the unused vision tower and generation support is not verified |
| INT4 ConvRot (`convrot_w4a4`) | Host registry path; model-specific live validation pending | Complete local INT4 ConvRot Qwen encoder live-tested at 512 × 512 with INT8 ConvRot checkpoint | Experimental. Text expansion failed to return a usable caption on the tested prompt. The edit check was interrupted after five minutes. Use BF16 or INT8 for Magic Prompt, or turn it off. |
| NVFP4 / MXFP8 / E5M2 / asymmetric INT formats | Conditional on the installed Forge registry and device kernels | Same host dependency | Recognized loaded host linears only; complete vision/head required, no blanket live-test claim |
| Raw `.gguf` | Rejected | Not a direct GGUF loader | Rejected |
| GGUF-derived safetensors with llama.cpp names | Not an Ideogram DiT conversion path | Remapped language keys supported when shapes/quant descriptors match | A language-only export lacks required vision/head; rejected |
| Sharded HF folder | Not accepted by the checkpoint dropdown workflow | Encoder folder override loader exists | Current Magic header path expects a physical single-file encoder |

Host quantization descriptors are interpreted by Forge rather than guessed or treated as ordinary scales. Unsupported registry entries fail. Storage precision differs from working compute precision: INT8 does not mean every operation executes as INT8.

## Actual local files inspected

All three Qwen files below contain the vision tower and a BF16 `lm_head.weight` of shape `[151936,4096]`:

| File | Decimal size | Header evidence |
|---|---|---|
| `Qwen3-VL-8B-TextEncoder-BF16--For-Ideogram4.safetensors` | 17.53 GB | Plain BF16 |
| `Qwen3-VL-8B-TextEncoder-int8_convrot--For-Ideogram4.safetensors` | 10.43 GB | 260 descriptors; `int8_tensorwise` with ConvRot |
| `Qwen3-VL-8B-TextEncoder-int4_convrot--For-Ideogram4.safetensors` | 6.88 GB | 260 descriptors; `convrot_w4a4` |

Real local checkpoints include `ideogram_4.6_bf16.safetensors` and `ideogram_4.6_int8_convrot.safetensors`. The official local Magic Prompt adapter is `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`. Other Qwen sizes, uncensored exports and unrelated model adapters are not interchangeable merely because their filenames contain Qwen or Ideogram.

## Adapter compatibility

Image adapters and Qwen conditioning adapters use unmerged output hooks. Quantized base weights are not merged/requantized. Multiple compatible tags may be combined; matching tensor dimensions alone do not promise visual quality or cross-model training compatibility.

| Adapter | Supported implementation | Limits |
|---|---|---|
| Image LoRA | Native compatible fused-QKV DiT linear targets | Refuses different-family metadata, 4.0 unconditional/distillation/gray recipes, split-QKV and unsupported targets |
| Image LoKr | Full or ordinary matrix-decomposed factors | Shape/scale validation; no CP/Tucker, convolutional or DoRA variants |
| Qwen conditioning LoRA | Resident language-layer q/k/v/o and MLP linears; Comfy/compatible PEFT prefixes | No vision, generation head, embeddings or norms; no streamed encoder |
| Qwen conditioning LoKr | Same language-layer targets; full or ordinary matrix-decomposed factors | Same decomposition limits as image LoKr |
| Magic Prompt | Official 4.6 caption adapter at weight 1, plus matching sidecars | Separate expansion stage; complete vision/head required, no NF4 or streaming |

General Qwen conditioning adapters accept ordinary resident PyTorch linears, compatible bitsandbytes linear subclasses, the portable FP8 layer and recognized Forge mixed-precision linears. The adapter math and cleanup have CPU checks; a real non-Magic Qwen conditioning adapter has not yet been exercised locally. Do not apply the caption-generation Magic Prompt adapter as a general conditioning adapter.

Malformed/incomplete pairs, non-finite tensors, mismatched shapes, unknown targets, mixed image/text tensors in one file and unsupported scaling configurations fail explicitly. Hook cleanup runs on interruption. Conditioning adapter entry/exit invalidates cached text features. Magic Prompt runs before conditioning hooks, so image style adapters and ordinary text adapters do not change its caption generator.

## Adapter tests on the RTX 5090

On an INT8 ConvRot checkpoint and INT8 ConvRot Qwen encoder, Forge generated 512 × 512 images at 12 steps with a real 204-target image LoKr from a 4.0 collection. Small test adapters exercised image LoRA, Qwen LoRA, Qwen LoKr, and an image LoRA together with a Qwen LoKr. Each changed the fixed-seed image. Removing all adapters restored every pixel. The small test files verify execution and cleanup. They do not measure the quality of a trained style.

## Measured runs

See [speed, memory and community comparisons](../BENCHMARKS.md) for the exact dimensions, precision, timing and cache state.

See [README](../README.md), the [technical guide](IDEOGRAM4_AND_46_GUIDE.md) and [NOTICE](../NOTICE) for setup and attribution.

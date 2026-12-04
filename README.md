# Qwen4-35B-A3B (NVFP4) + DFlash2 on one DGX Spark, with TensorFold

Serves [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on a single NVIDIA DGX
Spark (GB10, 128 GB) with the [TensorFold](https://github.com/ashhart/TensorFold) native CUDA engine and the
[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter, behind an
OpenAI-compatible API.

Upstream TensorFold (commit `c05d9ff3`) does not load this checkpoint: its Flash Next CUDA engine is built for one
shape (2560 wide, 48 layers) and has no DFlash2 drafter. This repository carries four patches that add the 35B shape
as a build option and wire the DFlash2 drafter into that engine, plus a prebuilt binary.

## Measured

One DGX Spark, driver 580.173, CUDA 13.0, 65,536-token context, prompt cache off, thinking on. 600 generated tokens
per request, two passes, tok/s counted after the first token. Measured 2026-12-03/04.

| Request | Plain | Checkpoint's MTP head | **DFlash2 (default)** |
|---|---:|---:|---:|
| Rust function, greedy | 33.1 | 72.4–72.6 | **86.1–94.9** |
| Rust function, sampled | 31.6–31.7 | 73.9–75.8 | **65.9–106.1** |
| 300-word essay, greedy | 33.1–33.2 | 63.7–64.2 | **68.3–71.7** |
| 300-word essay, sampled | 30.8 | 55.2–56.5 | **63.6–73.4** |

"Sampled" is the model card's setting: temperature 1.0, top_p 0.95, top_k 20. The DFlash2 column joins two runs of
the benchmark (four passes a row): one with fixed seeds 1235/1236 and one with this repository's
`scripts/bench.py` on the released binary. Sampled speed moves a lot with the seed, because the number of drafts
accepted does: on the Rust prompt it ranged from 2.5 to 4.0 tokens per round.

| | Plain | MTP head | DFlash2 |
|---|---:|---:|---:|
| Cold prefill, about 2.2k prompt tokens | 4,434–4,527 tok/s | 4,409–4,432 | 4,167–4,380 |
| Cold prefill, about 16k prompt tokens | 4,345–4,364 tok/s | 4,175–4,178 | 4,101–4,154 |
| First token, 2.2k / 16k prompt | 0.5 s / 3.8 s | 0.5 s / 4.0 s | 0.5–0.6 s / 3.7–4.1 s |

- Load takes about 30 s; the model holds 24.5 GiB on the GPU.
- DFlash2 keeps 2.3–4.0 tokens per round on these prompts (maths-style prompts reached 5.0). The drafter's model
  card reports 3.0–5.8 under SGLang.
- Raw rows are in [`results/`](results).

### What was checked

- **Drafted output equals plain output.** Greedy replies with DFlash2 (and with the MTP head) are token-for-token
  identical to `--no-drafts` on seven prompts: code, maths, factual, translation, essay, a 2.2k-token and a
  16.7k-token summarisation.
- **Concurrent equals solo** (five streams) and **step-by-step equals free-running** decoding.
- **Against an independent implementation:** teacher-forced on outputs of Apple's `mlx-lm` running the 6-bit MLX
  conversion of the same model, the top token matches at 677 of 720 positions (94.0%) and is always inside the
  reference's top five. The two use different quantisations, so 100% is not expected.

### What was not checked

- More than one Spark (`--tp 2`), vision input, and contexts above 65,536 tokens on this build.
- Resuming from the prompt cache with the drafter on (every run used `--prompt-cache-gib 0`).
- SGLang on the same box as a baseline: the SGLang fork the model cards name was not reachable.

## Quick start (prebuilt)

On the Spark (aarch64, NVIDIA driver R580 or newer, about 50 GB of free disk, the Hugging Face CLI `hf`):

```sh
git clone https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
cd keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
./oneshot.sh
```

That downloads the two checkpoints (44 GiB + 0.75 GiB), installs the prebuilt server from the
[`v1.0` release](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/releases/tag/v1.0)
(40 MB, SHA-256 pinned in the script) and starts it with the drafter on `http://127.0.0.1:8055/v1`.

```sh
curl http://127.0.0.1:8055/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a linked list."}],
  "max_tokens": 600, "temperature": 1.0, "top_p": 0.95, "top_k": 20}'

python3 scripts/bench.py          # the benchmark behind the table
scripts/serve.sh stop
scripts/serve.sh start            # DFlash2 (default)
scripts/serve.sh start --mtp      # the checkpoint's own MTP head instead
scripts/serve.sh start --plain    # no drafts
```

`scripts/serve.sh` refuses to load when less than 60 GB of memory is available or the port is taken. `PORT`,
`CONTEXT` and `MODELS` are environment overrides; extra `tensorfold-native serve` flags can follow `start`.
`"draft": false` in a request turns drafting off for that request.

## Build from source

```sh
./oneshot.sh --build        # or: scripts/build.sh
```

`scripts/build.sh` clones upstream TensorFold, checks out `c05d9ff3`, applies [`patches/`](patches) and builds with
`-Dflashnext-shape=a3b` (Zig 0.17.0, CUDA 13 `nvcc`, about 5 minutes). The result is a second binary for the 35B
shape; it does not serve the original 2560-wide Flash Next checkpoints, and the stock build does not serve this one.

## What the patches do

1. **A build-time checkpoint shape.** The Flash Next CUDA engine's sizes come from one table with two entries; the
   new one is Qwen4-35B-A3B's (2048 wide, 40 layers, 16 heads, 256 experts with 8 routed, hyper-connection rank
   256). Three kernels take the matching constants.
2. **The MTP head loads.** The checkpoint stores the head's routed experts as fused BF16; they are converted to block
   FP8 at load. This touches the draft head only, so it can change how many drafts are accepted but not the output.
3. **DFlash2 on Flash Next.**
   - The target records the hidden states the drafter reads, for layers 19, 23, 27, 31 and 35, in a ring per stream.
   - The existing DFlash2 drafter (written for another model family) is made generic over a small host interface and
     borrows the target's embedding and output head.
   - This drafter is causal inside its 8-token block, as trained, and its config is admitted.
   - The draft-depth rule is given measured verify costs at load, so it drafts deeper than three tokens when that pays.

Settled by measurement, not from reference source: which reduction of the model's four residual streams the drafter
is fed. The input the next layer's attention reads accepted 3.26 tokens per round on greedy code; the mean of the
four streams accepted 2.58. `TF_FLASHNEXT_TAP` switches it (6, the default, or 0 for the mean), and
`TF_Q35_DFLASH_BLOCK=16` widens the block (measured slower than 8).

## Limits

- The MTP head stays loaded when the drafter is used (about 0.4 GiB): the engine's verify and rollback run through
  its window state. It does not draft.
- The checkpoint was calibrated for 4-bit activations; TensorFold runs activations in BF16, so replies are not
  bit-comparable with SGLang's.
- While a reply's tokens stay inside the drafter code's built-in vocabulary spans, drafts come from those columns
  only. This is inherited behaviour and its effect on this tokenizer was not evaluated.
- No expert pruning, no routing change, and no requantisation of the target's weights.

## Credits

- [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and contributors (Apache-2.0): the engine, its
  Flash Next CUDA family and its DFlash2 drafter. This repository is an independent recipe and is not part of
  TensorFold.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Apache-2.0).
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 quantisation (made with NVIDIA Model Optimizer) and the
  DFlash2 drafter (trained with SpecForge).
- [SGLang](https://github.com/sgl-project/sglang), whose DFlash implementation was read for the drafter's block
  layout and causal attention.
- [mlx-lm](https://github.com/ml-explore/mlx-lm) and
  [mlx-community/Qwen4-35B-A3B-6bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit) for the reference
  outputs used in the correctness check.

Licence: Apache-2.0 (see `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`). The model weights are not redistributed
here and keep their own licences. Questions and reports: please use this repository's Issues.

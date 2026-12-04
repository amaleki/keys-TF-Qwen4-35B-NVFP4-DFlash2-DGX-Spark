# Qwen4-35B-A3B (NVFP4) + DFlash2 on one DGX Spark, with TensorFold

Serves [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on a single NVIDIA DGX
Spark (GB10, 128 GB) with the [TensorFold](https://github.com/ashhart/TensorFold) native CUDA engine and the
[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter, behind an
OpenAI-compatible API.

Upstream TensorFold (commit `c05d9ff3`) does not load this checkpoint: its Flash Next CUDA engine is built for one
shape (2560 wide, 48 layers) and has no DFlash2 drafter. This repository carries seven patches that add the 35B shape
as a build option, wire the DFlash2 drafter into that engine and speed up prompt processing, plus a prebuilt binary.

## Measured

One DGX Spark, driver 580.173, CUDA 13.0, 65,536-token context, prompt cache off, thinking on, started with
`scripts/serve.sh` and its defaults. 600 generated tokens per request, two passes, tok/s counted after the first
token. Measured 2026-12-04 on the v1.1 release binary.

| Request | Plain | Checkpoint's MTP head | **DFlash2 (default)** |
|---|---:|---:|---:|
| Rust function, greedy | 31.3–33.7 | 69.7–74.6 | **91.8–94.5** |
| Rust function, sampled | 32.2–32.8 | 58.8–67.9 | **66.7–77.8** |
| 300-word essay, greedy | 33.7–33.8 | 63.7 | **69.9** |
| 300-word essay, sampled | 33.5–33.6 | 56.3–56.9 | **63.0–68.0** |

"Sampled" is the model card's setting: temperature 1.0, top_p 0.95, top_k 20. Every column is one run of this
repository's `scripts/bench.py` (two passes a row, seeds 1235/1236); the DFlash2 column no longer joins two runs, and
the plain and MTP columns now come from the same script as it does. Sampled speed moves a lot with the seed, because
the number of drafts accepted does: on the Rust prompt DFlash2 kept 2.6 to 3.0 tokens per round sampled and 3.5 to
3.6 greedy.

| | Plain | MTP head | DFlash2 |
|---|---:|---:|---:|
| Cold prefill, 2,324 prompt tokens | 4,539–4,622 tok/s | 4,512–4,559 | 4,416–4,462 |
| Cold prefill, 15,274 prompt tokens | 4,539–4,564 tok/s | 4,509–4,514 | 4,502–4,542 |
| First token, 2.3k / 15k prompt | 0.51–0.52 s / 3.36–3.37 s | 0.51–0.52 s / 3.39–3.40 s | 0.52–0.53 s / 3.37–3.40 s |

- Load takes 30 to 37 s. With the defaults the server holds 28.8 GiB (plain), 29.8 GiB (MTP head) or 30.3 GiB
  (DFlash2) on the GPU after load, and up to 32.2 GiB after the benchmark's requests. GPU memory is the machine's
  memory on a Spark: the memory available fell from 104 GB to 72–74 GB at load (71 GB at the end of a run), of which
  the process's own host pages are about 1 GiB. `scripts/serve.sh` refuses to load under 60 GB available, which
  leaves about 27 GB after load.
- DFlash2 keeps 2.4–3.6 tokens per round on these prompts (maths-style prompts reached 5.0). The drafter's model
  card reports 3.0–5.8 under SGLang.
- Raw rows are in [`results/`](results); v1.0's are in [`results/v1.0/`](results/v1.0).

What the two settings `scripts/serve.sh` turns on buy, on the same v1.1 binary (cold prefill, tok/s, two passes;
"off" is `TF_FLASHNEXT_CHUNK_SOLO=3072 TF_FLASHNEXT_PREFILL_MTP_LEAN=0`):

| | Plain off → on | MTP head off → on | DFlash2 off → on |
|---|---:|---:|---:|
| 2,324 prompt tokens | 4,483–4,666 → 4,539–4,622 | 4,259–4,507 → 4,512–4,559 | 4,394–4,581 → 4,416–4,462 |
| 15,274 prompt tokens | 4,408–4,409 → 4,539–4,564 | 4,245–4,250 → 4,509–4,514 | 4,420–4,428 → 4,502–4,542 |
| First token, 15k prompt | 3.47–3.48 s → 3.36–3.37 s | 3.60–3.61 s → 3.39–3.40 s | 3.46 s → 3.37–3.40 s |
| GPU memory after load | 23.8 → 28.8 GiB | 24.7 → 29.8 GiB | 25.2 → 30.3 GiB |

The settings pay on long prompts (+3% plain, +6% MTP head, +2% DFlash2 at 15k) and do nothing at 2.3k, where the two
passes of one run differ by more than the settings do. They cost about 5 GiB.

### What was checked

All of this ran on the v1.1 release binary, started with `scripts/serve.sh` and its defaults.

- **Drafted output equals plain output.** Greedy replies with DFlash2 (and with the MTP head) are token-for-token
  identical to `--plain` on seven prompts: code, maths, factual, translation, essay, a 2.2k-token and a
  16.7k-token summarisation. The plain replies are also the ones v1.0 gave.
- **Concurrent equals solo** (five streams) and **step-by-step equals free-running** decoding (48 of 48 steps on two
  prompts), in all three modes.
- **Resumed equals fresh.** With `--prompt-cache-gib 2`, a second turn that reuses 2,204 of its 2,277 prompt tokens
  from memory gives the reply a cache-less server gives, with DFlash2 and with the MTP head.
- **The disk prompt cache** (`--prompt-cache-disk DIR`): a DFlash2 server wrote a conversation, was restarted and
  read 2,273 of 2,277 tokens back from disk, with the fresh reply. A server in the other mode pointed at the same
  directory does not reuse that state (0 tokens cached, same reply) and keeps its own store beside it; checked in both
  directions.
- **Against an independent implementation:** teacher-forced on outputs of Apple's `mlx-lm` running the 6-bit MLX
  conversion of the same model, the top token matches at 677 of 720 positions (94.0%) and is always inside the
  reference's top five. The two use different quantisations, so 100% is not expected.

### What was not checked

- More than one Spark (`--tp 2`), vision input, and contexts above 65,536 tokens on this build.
- Prefill speed on prompts longer than about 16k tokens.
- Bit-level equality of the paired attention kernel with the single-row one: the evidence is equal replies, on cold
  prompts and on prompts resumed at even and odd positions, with `TF_FLASHNEXT_ATTN_PAIRS` 1 and 0. That comparison
  ran on a development build of the same source, not on the release binary.
- The other TensorFold engines that share the DFlash2 drafter code patch 5 touches.
- SGLang on the same box as a baseline: the SGLang fork the model cards name was not reachable.

## Quick start (prebuilt)

On the Spark (aarch64, NVIDIA driver R580 or newer, about 50 GB of free disk, the Hugging Face CLI `hf`):

```sh
git clone https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
cd keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
./oneshot.sh
```

That downloads the two checkpoints (44 GiB + 0.75 GiB), installs the prebuilt server from the
[`v1.1` release](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/releases/tag/v1.1)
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

`scripts/serve.sh` turns two engine settings on unless the environment already sets them:

| Setting | Default here | To turn off | Effect |
|---|---|---|---|
| `TF_FLASHNEXT_CHUNK_SOLO` | `16384` | `TF_FLASHNEXT_CHUNK_SOLO=3072` | A prompt that arrives while no other stream is decoding is read in passes of 16,384 rows instead of 3,072. About 5 GiB more GPU memory. |
| `TF_FLASHNEXT_PREFILL_MTP_LEAN` | `1`, with `--mtp` only | `TF_FLASHNEXT_PREFILL_MTP_LEAN=0` | The MTP head keeps only its caches while a prompt is read. It does nothing with the drafter or with `--plain`, where the head reads no prompt, so the script does not set it there. Drafts are the same: the benchmark accepted the same number with it on and off. |

For example `TF_FLASHNEXT_CHUNK_SOLO=3072 scripts/serve.sh start` starts as v1.0 did. A third switch,
`TF_FLASHNEXT_ATTN_PAIRS=0`, turns off the paired attention of patch 7 (below); it is on in the engine itself.

## Build from source

```sh
./oneshot.sh --build        # or: scripts/build.sh
```

`scripts/build.sh` clones upstream TensorFold, checks out `c05d9ff3`, applies [`patches/`](patches) (on a tree an
earlier run of the script left, only the patches it does not hold yet) and builds with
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

4. **A prompt chunk reaches the drafter's window only** (patch 5). The drafter reads the last 2,048 rows; rows of a
   long prompt that will have left that window when the prompt ends are no longer projected.
5. **With the drafter, the MTP head reads no prompt** (patch 6). The head stays loaded for its verify windows and
   drafts nothing, so its pass over every prompt was unread work. A prompt state kept on disk is keyed by which of
   the two wrote it.
6. **Dense prompt rows take attention in pairs** (patch 7). For the first 2,051 positions every row reads the same
   keys, so two rows share one program's key and value loads. Each row's sums are unchanged.

Where the remaining prompt time goes, as an estimate from tensor shapes and not from hardware counters: a
3,072-row pass moves about 71 GB through memory, a third of it the experts' per-slot outputs, which at the GB10's
roughly 273 GB/s is about 0.26 s of a 0.69 s pass. The rest is spread over many stages with none above 17%, so
further gains from kernel tuning alone are small.

Settled by measurement, not from reference source: which reduction of the model's four residual streams the drafter
is fed. The input the next layer's attention reads accepted 3.26 tokens per round on greedy code; the mean of the
four streams accepted 2.58. `TF_FLASHNEXT_TAP` switches it (6, the default, or 0 for the mean), and
`TF_Q35_DFLASH_BLOCK=16` widens the block (measured slower than 8).

## Limits

- With the 16,384-row passes the server admits fewer streams at once at a 65,536-token context: its start-up line
  said 6 or 7 with DFlash2 (8 in v1.0), 8 with the MTP head and plain. `TF_FLASHNEXT_CHUNK_SOLO=3072` gives the
  memory back.
- In one earlier measurement with 16,384-row passes, the first 16.7k-token prompt after start took 3.99 s and the
  next ones 3.71 s. The release benchmark did not show it (its two passes are within 1%), so no warm-up was added.
- The release binary ships without the grammar library: structured output and `tool_choice: "required"` answer
  HTTP 400. `zig build grammar` in a source build adds it.
- The MTP head stays loaded when the drafter is used (about 0.4 GiB): the engine's verify and rollback run through
  its window state. It does not draft.
- The checkpoint was calibrated for 4-bit activations; TensorFold runs activations in BF16, so replies are not
  bit-comparable with SGLang's.
- While a reply's tokens stay inside the drafter code's built-in vocabulary spans, drafts come from those columns
  only. This is inherited behaviour and its effect on this tokenizer was not evaluated.
- No expert pruning, no routing change, and no requantisation of the target's weights.

## Changes

- **v1.1** (2026-12-04): faster prompt processing, same replies. Measured before → after on cold prompts of 2,208
  and 16,755 tokens, tok/s, on a development build of the same source with the engine's own pass size:
  - with DFlash2 the MTP head no longer reads the prompt: 4,300 → 4,600 at 2.2k, 4,140 → 4,400 at 16k;
  - a prompt chunk reaches the drafter's last window only: 4.045 s → 4.004 s at 16k with DFlash2;
  - dense prompt rows take attention in pairs: 4,480–4,640 → 4,600–4,780 at 2.2k, within noise at 16k;
  - `scripts/serve.sh` turns on 16,384-row passes and, with `--mtp`, the lean head prefill (table above);
  - the prompt cache with the drafter on, in memory and on disk, is now checked; `scripts/build.sh` brings a v1.0
    build tree up to date.
- **v1.0** (2026-12-04): the 35B shape, the MTP head and the DFlash2 drafter on TensorFold's Flash Next CUDA engine.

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

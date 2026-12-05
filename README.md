# Qwen4-35B-A3B (NVFP4) + DFlash2 on one DGX Spark, with TensorFold

Serves [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on a single NVIDIA DGX
Spark (GB10, 128 GB) with the [TensorFold](https://github.com/ashhart/TensorFold) native CUDA engine and the
[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter, behind an
OpenAI-compatible API.

Upstream TensorFold (commit `c05d9ff3`) does not load this checkpoint: its Flash Next CUDA engine is built for one
shape (2560 wide, 48 layers) and has no DFlash2 drafter. This repository carries nine patches that add the 35B shape
as a build option, wire the DFlash2 drafter into that engine, speed up prompt processing and add an optional looped
mode, plus a prebuilt binary.

**Powered by [TensorFold](https://github.com/ashhart/TensorFold).** An optional mode runs the model as
[Looped Qwen4](#looped-qwen4-optional) (its middle layers two or three times, with a small published adapter). It is
off by default, costs speed and memory, and showed no quality gain in the measurements made here.

## Measured

One DGX Spark, driver 580.173, CUDA 13.0, 65,536-token context, prompt cache off, thinking on, started with
`scripts/serve.sh` and its defaults. 600 generated tokens per request, two passes, tok/s counted after the first
token. Measured 2026-12-05 on the v1.2 release binary (the drafts-off column on the v1.1 binary, 2026-12-04).

| Request | **This recipe (DFlash2)** | Drafts off (v1.1 binary) |
|---|---:|---:|
| Rust function, greedy | **92.9–94.3** | 31.3–33.7 |
| Rust function, sampled | **70.0–79.8** | 32.2–32.8 |
| 300-word essay, greedy | **68.1–70.0** | 33.7–33.8 |
| 300-word essay, sampled | **66.4–72.8** | 33.5–33.6 |

"Sampled" is the model card's setting: temperature 1.0, top_p 0.95, top_k 20. Each column is one run of this
repository's `scripts/bench.py` (two passes a row, seeds 1235/1236). "Drafts off" is the same server started with
`--no-drafts`; it is the baseline the drafted replies are checked against, not a mode this recipe offers. Sampled
speed moves a lot with the seed, because the number of drafts accepted does: on the Rust prompt DFlash2 kept 2.6 to
3.0 tokens per round sampled and 3.4 to 3.5 greedy. The v1.1 binary, run in the same session, gave 88.7–93.9,
68.5–79.0, 67.9–68.8 and 65.3–70.4 on the four rows and the same replies: v1.2 without `--loop` is v1.1.

| | This recipe (DFlash2) |
|---|---:|
| Cold prefill, 2,324 prompt tokens | 4,432–4,530 tok/s |
| Cold prefill, 15,274 prompt tokens | 4,531–4,533 tok/s |
| First token, 2.3k / 15k prompt | 0.52–0.53 s / 3.38 s |

- Load takes 30 to 37 s. With the defaults the server holds 30.3 GiB
  on the GPU after load, and up to 32.2 GiB after the benchmark's requests. GPU memory is the machine's
  memory on a Spark: the memory available fell from 104 GB to 72–74 GB at load (71 GB at the end of a run), of which
  the process's own host pages are about 1 GiB. `scripts/serve.sh` refuses to load under 60 GB available, which
  leaves about 27 GB after load.
- DFlash2 keeps 2.3–3.5 tokens per round on these prompts (maths-style prompts reached 5.0). The drafter's model
  card reports 3.0–5.8 under SGLang.
- Raw rows are in [`results/`](results); earlier releases' are in [`results/v1.1/`](results/v1.1) and
  [`results/v1.0/`](results/v1.0). On v1.2 the GPU held 30.3 GiB after load and 32.2 GiB at the end of the
  benchmark and checks; the other load and memory figures above are v1.1's.

What the setting `scripts/serve.sh` turns on buys, on the v1.1 binary (cold prefill, tok/s, two passes; "off"
is `TF_FLASHNEXT_CHUNK_SOLO=3072`):

| | Off → on |
|---|---:|
| 2,324 prompt tokens | 4,394–4,581 → 4,416–4,462 |
| 15,274 prompt tokens | 4,420–4,428 → 4,502–4,542 |
| First token, 15k prompt | 3.46 s → 3.37–3.40 s |
| GPU memory after load | 25.2 → 30.3 GiB |

The setting pays on long prompts (+2% at 15k) and does nothing at 2.3k, where the two passes of one run differ by
more than the setting does. It costs about 5 GiB.

### What was checked

On the v1.2 release binary, started with `scripts/serve.sh` ([`results/gates-v1.2.txt`](results/gates-v1.2.txt)):
drafted equals drafts off (seven prompts), concurrent equals solo (five streams), step-by-step equals free-running
(48 of 48, two prompts) and resumed equals fresh (2,204 tokens reused from memory), each without the loop and at loop
depth 2 and 3; and without `--loop` the seven replies are the v1.1 binary's. The items below ran on the v1.1 release
binary, before the script lost its `--mtp` and `--plain` modes (see Changes); the disk prompt cache and the `mlx-lm`
comparison were not repeated on the v1.2 release binary.

- **Drafted output equals plain output.** Greedy replies with DFlash2 are token-for-token identical to
  `--no-drafts` on seven prompts: code, maths, factual, translation, essay, a 2.2k-token and a
  16.7k-token summarisation. The plain replies are also the ones v1.0 gave.
- **Concurrent equals solo** (five streams) and **step-by-step equals free-running** decoding (48 of 48 steps on two
  prompts).
- **Resumed equals fresh.** With `--prompt-cache-gib 2`, a second turn that reuses 2,204 of its 2,277 prompt tokens
  from memory gives the reply a cache-less server gives.
- **The disk prompt cache** (`--prompt-cache-disk DIR`): a DFlash2 server wrote a conversation, was restarted and
  read 2,273 of 2,277 tokens back from disk, with the fresh reply. A server drafting with the MTP head instead,
  pointed at the same directory, does not reuse that state (0 tokens cached, same reply) and keeps its own store
  beside it; checked in both directions.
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
[`v1.2` release](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/releases/tag/v1.2)
(40 MB, SHA-256 pinned in the script) and starts it with the drafter on `http://127.0.0.1:8055/v1`.

```sh
curl http://127.0.0.1:8055/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a linked list."}],
  "max_tokens": 600, "temperature": 1.0, "top_p": 0.95, "top_k": 20}'

python3 scripts/bench.py          # the benchmark behind the table
scripts/serve.sh stop
scripts/serve.sh start
```

`scripts/serve.sh` refuses to load when less than 60 GB of memory is available or the port is taken. `PORT`,
`CONTEXT` and `MODELS` are environment overrides; extra `tensorfold-native serve` flags can follow `start`.
`"draft": false` in a request turns drafting off for that request.

`scripts/serve.sh` turns one engine setting on unless the environment already sets it: `TF_FLASHNEXT_CHUNK_SOLO=16384`.
A prompt that arrives while no other stream is decoding is read in passes of 16,384 rows instead of 3,072, for about
5 GiB more GPU memory.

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

7. **Looped Qwen4** (patches 8 and 9, `--loop DIR --loop-depth N`; see the section below). A further pass's sixteen
   layers are layers of their own to every cache, rollback and kept prompt state, sharing the checkpoint's weights
   on the GPU; the engine's layer counts become run-time values. The adapter's bridges are three small kernels and
   two low-rank products each. A prompt state kept on disk is keyed by the adapter and depth that wrote it. Without
   `--loop` nothing changes.

Where the remaining prompt time goes, as an estimate from tensor shapes and not from hardware counters: a
3,072-row pass moves about 71 GB through memory, a third of it the experts' per-slot outputs, which at the GB10's
roughly 273 GB/s is about 0.26 s of a 0.69 s pass. The rest is spread over many stages with none above 17%, so
further gains from kernel tuning alone are small.

Settled by measurement, not from reference source: which reduction of the model's four residual streams the drafter
is fed. The input the next layer's attention reads accepted 3.26 tokens per round on greedy code; the mean of the
four streams accepted 2.58. `TF_FLASHNEXT_TAP` switches it (6, the default, or 0 for the mean), and
`TF_Q35_DFLASH_BLOCK=16` widens the block (measured slower than 8).

## Looped Qwen4 (optional)

```sh
./oneshot.sh --loop                         # also fetches the adapter (two 23 MB bundles) and starts at depth 3
scripts/serve.sh start --loop               # depth 3
scripts/serve.sh start --loop --loop-depth 2
```

**What it is.** [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) by Jason Titus
is a small adapter (MIT) that runs the model's middle 16 layers (12 to 27) two or three times with the same frozen
weights, while layers 0 to 11 and 28 to 39 run once. Each further pass has its own attention, indexer and recurrent
caches. Between passes, trained low-rank bridges rewrite the model's four residual streams: an entry bridge that
starts the pass from the state the middle layers first received plus a little of what they last produced, and a
mixer before layers 15, 19, 23 and 27. The base weights are untouched and the adapter holds no LoRA. Depth 3 runs 72
layer evaluations a token instead of 40, depth 2 runs 56. It is meant as a quality mode: more computation a token.

**What its author reports** (his measurements, on `Qwen4-35B-A3B-FP8` under vLLM, from the
[adapter's model card](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)): at depth 3, an average of
81.1% against 75.4% over eight benchmark suites (681 problems), with LiveCodeBench v6 at 66.7% against 48.3%
(60 problems), AIME 2024 at 93.3% against 86.7% and AIME 2025 at 90.0% against 86.7% (30 problems each); and a
validation loss of 0.1545 nats per token against 0.1621.

**What was measured here, on the NVFP4 weights: no gain.** Two checks, both on this engine.

*1. A paired task benchmark* on the three suites above, stock against depth 3, both with DFlash2 (drafted replies
equal undrafted ones, so the drafter only buys time). Problem selection, prompts, settings and grading follow the
author's scripts: his 60 LiveCodeBench v6 problems (15 easy, 18 medium, 27 hard), all 30 problems of each AIME year,
thinking on at effort `xhigh`, temperature 0.6, top_p 0.95, top_k 20, seed 42 + problem index, at most 28,672 new
tokens, and a reply that reaches that limit counts as wrong. One sampled run per arm.

| Suite | Stock | Depth 3 | Both right | Stock only | Depth 3 only | Both wrong | Exact sign test |
|---|---:|---:|---:|---:|---:|---:|---:|
| LiveCodeBench v6 (60) | 35 (58.3%) | 35 (58.3%) | 30 | 5 | 5 | 20 | p = 1.00 |
| AIME 2024 (30) | 25 (83.3%) | 27 (90.0%) | 24 | 1 | 3 | 2 | p = 0.63 |
| AIME 2025 (30) | 29 (96.7%) | 24 (80.0%) | 24 | 5 | 0 | 1 | p = 0.06 |
| All (120) | 89 | 86 | 78 | 11 | 8 | 23 | p = 0.65 |

| | Stock | Depth 3 |
|---|---:|---:|
| Replies that hit the token limit (LiveCodeBench / AIME 2024 / AIME 2025) | 19 / 4 / 1 | 16 / 2 / 4 |
| Mean reply tokens (same order) | 11,939 / 8,363 / 7,918 | 10,935 / 6,743 / 11,092 |
| Generation time (same order; 7 streams stock, 5 at depth 3) | 63 / 22 / 20 min | 94 / 27 / 44 min |

The author's +14 / −3 on LiveCodeBench did not appear (+5 / −5 here); AIME 2024 moved his way by two problems and
AIME 2025 the other way by five; none of it is statistically distinguishable from no effect at this size, and with
one sampled run per arm seed noise is not separated out. Our stock scores (58.3%, 83.3%, 96.7%) sit near his (48.3%,
86.7%, 86.7%), within what 30 to 60 problems, another sampler and other weights explain. Where this run differs from
his: NVFP4 weights instead of FP8; this engine's sampler, so the same seeds draw differently; prompts rendered from
the checkpoint's chat template and sent as token ids; and generated code run inside a network-less, resource-limited
container on this machine's ARM cores (his timeouts: 12 s a problem, 3 s a test), not on his host. Per-problem
outcomes, without any problem text or reply, are in [`results/loop-taskbench/`](results/loop-taskbench).

*2. Loss on held-out text* (average negative log-likelihood, nats per token; lower is better; the same token
positions at every depth; a development build of the same source):

| Held-out text | Tokens | Stock | Depth 2 | Depth 3 |
|---|---:|---:|---:|---:|
| The stock 6-bit model's own greedy replies (twelve prompts) | 768 | 0.2319 | 0.2202 | 0.2241 |
| 45 GSM8K reasoning replies written by another Qwen model | 14,986 | 0.5492 | 0.5493 | 0.5496 |
| Human-written Python (the head of CPython's `heapq.py`) | 2,914 | 0.2554 | 0.2585 | 0.2625 |
| This server's own sampled replies to the 45 GSM8K questions, right answers only (42) | 10,759 | 0.1557 | 0.1584 | 0.1587 |
| This server's own greedy replies to them, right answers only (43) | 9,866 | 0.0719 | 0.0734 | 0.0734 |

The one set where the loop is lower (the first, 768 tokens) is not distinguishable from no difference (paired 95%
intervals include zero); the others are level or slightly higher. The last two rows are text the stock model wrote
itself, which favours it by construction.

**In plain words: on these weights the loop did not improve task accuracy or loss in these measurements, and it
costs a third to a half of the speed. This recipe makes no claim of a quality gain;** the mode is here for people
who want to try the adapter on a Spark or measure it on their own tasks.

**What it costs** (v1.2 release binary, `scripts/bench.py`, two passes, one session):

| | Stock | Depth 2 | Depth 3 |
|---|---:|---:|---:|
| Rust function, greedy, tok/s | 92.9–94.3 | 67.0–67.5 | 53.3–55.6 |
| Rust function, sampled | 70.0–79.8 | 53.4–54.0 | 45.4–50.6 |
| 300-word essay, greedy | 68.1–70.0 | 52.2–53.9 | 46.1–46.2 |
| 300-word essay, sampled | 66.4–72.8 | 47.6–49.6 | 39.0–41.7 |
| Cold prefill, 2,324 prompt tokens, tok/s | 4,432–4,530 | 3,182–3,213 | 2,467–2,523 |
| Cold prefill, 15,274 prompt tokens | 4,531–4,533 | 3,223–3,227 | 2,495–2,500 |
| First token, 2.3k / 15k prompt | 0.52–0.53 / 3.38 s | 0.73 / 4.74–4.75 s | 0.92–0.95 / 6.12–6.13 s |
| DFlash2 tokens per round, greedy Rust | 3.37–3.45 | 3.28–3.33 | 3.37–3.39 |
| DFlash2 drafts accepted, greedy Rust | 45–49% | 40–43% | 38% |
| GPU memory after load / at the end of the run | 30.3 / 32.2 GiB | 31.3 / 33.5 GiB | 31.3 / 33.8 GiB |
| Streams admitted at 65,536 context | 8 | 7 | 6 |
| One stream's state at 65,536 context | 2.37 GiB | 3.01 GiB | 3.66 GiB |
| Layer evaluations a token | 40 | 56 | 72 |

- With drafts off (a development build, greedy, the seven check prompts) a stream decoded at 23.2–24.8 tok/s at
  depth 2 and 19.0–20.0 at depth 3, against 31–34 stock: 1.3 to 1.4 and 1.6 to 1.7 times the stock cost a token,
  under the 1.4 and 1.8 that layer count alone gives. Prefill costs 1.4 and 1.8 times.
- The drafter was not trained on looped states. It reads the last pass's states for its three taps inside the
  looped layers and keeps about as many tokens a round as on the stock model. Feeding it the first pass's states
  instead (`TF_FLASHNEXT_LOOP_TAPS_FIRST=1`) made no clear difference on seven prompts.
- In the task benchmark, with 7 streams (stock) and 5 (depth 3) at once, a stream decoded at 33–38 and 27–31 tok/s
  on average.

**What was checked with the loop on** ([`results/gates-v1.2.txt`](results/gates-v1.2.txt)):

- On the v1.2 release binary, at depth 2 and depth 3: drafted equals drafts off (seven prompts), concurrent equals
  solo (five streams), step-by-step equals free-running, resumed equals fresh from the memory prompt cache.
- On development builds of the same source: `--loop-depth 1` gives the stock replies; an adapter whose gates are set
  to do nothing gives the stock replies at depth 3 (so each pass's caches, rollback and prompt states are right);
  the bridges' outputs equal the reference's numpy arithmetic on 99.4–99.7% of BF16 values and are within one BF16
  step on 99.94% or more; a prompt state on disk written at one depth or bundle is not reused at another or without
  the loop, and is reused by the depth that wrote it; and teacher-forced on the greedy replies of the MLX reference
  implementation of the adapter (on other, 4-bit weights) the top token matches at 714 of 759 positions (depth 2)
  and 713 of 759 (depth 3), against 727 of 759 for stock on the stock reference.

**Limits of the looped mode.**

- LoopCD (the adapter's optional inference-time contrast between passes) is not implemented; a bundle that asks for
  it is refused, and the published bundles have it off.
- Refused rather than half-run: a bundle with LoRA tensors or any tensor the engine does not use, layer-tap mixers,
  the `sushi_compat` export, and `--loop` together with `--tp 2`, `--slide` or `TF_FLASHNEXT_KV_PAGES`.
- `scripts/serve.sh` offers the two trained depths, each with its own bundle (`mlx/default_t3`, `mlx/default_t2`).
  The two bundles differ: depth 2 from the depth-3 bundle (`--loop-depth 2` given to the binary directly) is another
  model than `default_t2`.
- Not measured: depth 2 on the task benchmark, more than one sampled run per arm, a greedy run, and any other suite.

## Limits

- With the 16,384-row passes the server admits fewer streams at once at a 65,536-token context: its start-up line
  said 6 to 8 depending on the memory free at start (8 in v1.0). `TF_FLASHNEXT_CHUNK_SOLO=3072` gives the memory back.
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

- **v1.2** (2026-12-05): an optional looped mode (`scripts/serve.sh start --loop [--loop-depth 2|3]`,
  `./oneshot.sh --loop`), off by default; see [Looped Qwen4 (optional)](#looped-qwen4-optional) for what it is, what
  it costs and what was (not) gained. Without `--loop` the v1.2 binary gives v1.1's replies and speed. v1.1's result
  files moved to `results/v1.1/`.

- **DFlash2 only** (2026-12-04, scripts and README; the v1.1 binary is unchanged): the `--mtp` and `--plain` start
  modes are gone, and with them the `TF_FLASHNEXT_PREFILL_MTP_LEAN` default, which only acted with `--mtp`. On this
  Spark the checkpoint's MTP head decoded at 56–75 tok/s and the server without drafts at 31–34, against 63–95 with
  DFlash2; prefill was within 5% across the three. The binary still drafts with the MTP head when no `--drafter` is
  given and accepts `--no-drafts`, for anyone who runs it directly; the MTP rows remain in the repository's history.
- **v1.1** (2026-12-04): faster prompt processing, same replies. Measured before → after on cold prompts of 2,208
  and 16,755 tokens, tok/s, on a development build of the same source with the engine's own pass size:
  - with DFlash2 the MTP head no longer reads the prompt: 4,300 → 4,600 at 2.2k, 4,140 → 4,400 at 16k;
  - a prompt chunk reaches the drafter's last window only: 4.045 s → 4.004 s at 16k with DFlash2;
  - dense prompt rows take attention in pairs: 4,480–4,640 → 4,600–4,780 at 2.2k, within noise at 16k;
  - `scripts/serve.sh` turns on 16,384-row passes (table above);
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
- [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) by Jason Titus (MIT): the
  adapter the optional mode loads, and its method. The bridges, pass order and cache layout were written from
  [loopedqwen-next](https://github.com/jasontitus/loopedqwen-next) (`src/looped_qwen_next/mlx_sidecar.py`,
  `vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py`) and
  [loopedqwen](https://github.com/jasontitus/loopedqwen) (`docs/QWEN4_ENGINE_OPTIMIZATIONS.md`); the task benchmark
  follows loopedqwen's `scripts/vllm_eval_v4_six_arm.py` and `scripts/eval_public_coding.py`. No code of those
  repositories is included.
- The benchmark data: [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) (v6),
  [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) and
  [AIME 2025](https://huggingface.co/datasets/yentinglin/aime_2025); for the loss table,
  [GSM8K](https://github.com/openai/grade-school-math) questions and the head of CPython's `heapq.py`. None of their
  text is in this repository.
- [mlx-lm](https://github.com/ml-explore/mlx-lm) and
  [mlx-community/Qwen4-35B-A3B-6bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit) for the reference
  outputs used in the correctness check.

Licence: Apache-2.0 (see `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`). The model weights are not redistributed
here and keep their own licences. Questions and reports: please use this repository's Issues.

# Qwen4 on a P100 and an RTX 4060 together

How Qwen4-35B-A3B went from about 45 to 70 to 80 tokens a second on two cards
used as one, with a context of 262,144 tokens and its own draft head (MTP), and
how to do it again.

Hardware: Tesla P100 16 GB in the x16 slot, limited to 150 W; RTX 4060 8 GB in
an x4 slot; 8-core Ryzen; 64 GB DDR4. No model or service is tied to one card.

## Result

Measured with `real.py`-style prompts (greedy, thinking off), with speech
running on the same cards. "Read" is a 20,000 token file read from scratch.

| Setup | write code | edit code | essay | read |
|---|---|---|---|---|
| Stock engine, original file | 61.6 | 64.5 | 50.3 | not measured |
| Patched engine, original file, cache 150 | 62.8 | 70.9 | 50.7 | not measured |
| Stock engine, true Q4 file | 57.3 | 72.5 | 58.9 | not measured |
| Patched engine, true Q4 file, no cache | 71.2 | 74.1 | 58.5 | 466 |
| Patched engine, our own true Q4 file, cache 200 | 70.4 | 79.8 | 59.4 | 415 |
| **Patched engine, published 4 bit file (ISTA), cache 200** | **72.1** | **82.1** | **58.9** | **407** |

The first 200 tokens on a new subject run at about 43 a second while the cache
fills. Deep in a 20,000 token conversation it writes code at 73 and text at 65.
All files answered 16 of 16 short test questions correctly. That is a check for
damage, not a full quality benchmark.

## Long benchmark, 24 December 2026

The 67 tests of Alpaca's own suite, new file (ISTA) against the file used
before (UD-Q4_K_XL), both through the proxy with Jarvis reachable. One try per
test.

| Group | Tests | Score before | Score now | Tokens/s before | Tokens/s now |
|---|---|---|---|---|---|
| Instructions, home, life, logic, math | 22 | 95.5 | 100 | 34 | 65 |
| Creative | 4 | 99.5 | 80 | 35 | 63 |
| Code, database, shell | 5 | 96.4 | 96.4 | 35 | 65 |
| Diagnostics and tools | 12 | 97.2 | 97.3 | 37 | 70 |
| Games | 24 | 52.6 | 65.6 | 39 | 70 |
| **All** | **67** | **80.7** | **85.7** | **36** | **67** |

What the numbers hide:

- **One try says little.** Second tries: a jump and run 20, then 98; a road
  crossing game 45, then 98; a shooter 45, then 98; an illuminated page 20,
  then 98 and 45; Space Invaders 56, then 0.
- **The game scores are too kind and too strict.** Played for 16 seconds with
  random keys, 12 of the 19 Python games of the old file ran without a crash,
  and all 19 of the new one. Two of the old crashing games had 98 and 89 points.
  A new game that scored 73 lost all lives in the first four seconds.
- **Weak spots of the new file:** long programs in Go and C++ did not compile.
  The Rust result does not count, it was checked with the wrong compiler.

## The same coding job here and hosted

One real job (9 hidden tests, all passed by all three, no lint errors):

| Model | Time | Attempts |
|---|---|---|
| Qwen4 on these two cards | 30 min | 1 |
| Hosted, iceman-free | 37 min | 2 |
| Hosted, GLM 5.3 flash | 65 min | 6, because of rate limits |

## What made the difference

1. **The file was not really Q4.** The one called `UD-Q4_K_XL` keeps its
   attention at 8 bit and most experts at 5 or 6 bit. A copy with those parts at
   4 bit gave the largest gain. No importance matrix was used for our copy. The
   file in use now is a published one that is really 4 bit:
   `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` by ISTA-DASLab, tuned after quantizing. Its
   authors report no loss against the full model on their four benchmarks.
2. **An engine built for the P100.** Stock builds leave the P100 on slow paths.
   53 public patches fix that and add an expert cache: the experts used most
   stay on the card, the others stay in main memory.
3. **Our own change to that cache.** It only worked when every layer ran on one
   card. Now it covers the layers whose experts are in main memory and that run
   on the first card, and leaves the layers on the second card alone
   (`engine/p100/70-moe-cache-with-a-second-card.patch`).
4. **Settings.** `n-cpu-moe 24`, `tensor-split 31,11`, batch 1024, two drafted
   tokens, `q4_0` for the context, 150 cache places in each layer. Fewer expert
   layers in main memory with a smaller cache beat the other way round, and
   answers on a new subject start faster (50 instead of 43 a second).

## Do it again

```sh
scripts/build-p100-engine.sh
```

Download the first part of `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (Q4_K_S). Its
second part holds only the per-layer word table; ours is the 4 bit one that came
with the original file. Both parts need links in the router folder that end in
`-00001-of-00002.gguf` and `-00002-of-00002.gguf`. To make a 4 bit copy yourself:

```sh
scripts/make-true-q4.sh <first part> <second part> <empty folder>
```

Then in `.env`:

```sh
LLAMA_MAIN_BASE_IMAGE=localhost/llama.cpp:server-cuda12-v1.1.0-p100
LLAMA_MOE_CACHE=150
```

and in the model's profile (`<model>--latest.profile.json`), because every new
index of the models writes `models.ini` from it:

```ini
ctx-size = 294912
kv-unified-per-slot = 262144
parallel = 2
cache-idle-slots = false
cache-type-k = q4_0
cache-type-v = q4_0
cache-type-k-draft = q4_0
cache-type-v-draft = q4_0
flash-attn = on
spec-type = draft-mtp
spec-draft-n-max = 2
spec-draft-n-ubatch = 64
n-cpu-moe = 24
mmproj = /router-models/companions/mmproj-Qwen4-35B-A3B-BF16.gguf
tensor-split = 31,11
batch-size = 1024
ubatch-size = 1024
override-tensor = per_layer_token_embd=CPU
```

To go back, choose the original model again, remove both lines from `.env` and
rebuild `llama-server`.

## A question while a long task runs

The model has two lanes on one shared context. Each may use the full 262,144
tokens, and 32,768 more are there so that a full coding task leaves room for a
short question. Three things keep the voice assistant quick:

1. A long prompt used to fill every reading step (1024 tokens, 2.5 seconds), and
   anybody else waited for each of them. Now it takes 28 tokens a step while
   somebody is being answered or has less left to read, and full steps otherwise
   (`engine/p100/80-long-prompts-share.patch`, `LLAMA_PROMPT_SHARE`).
2. The proxy lets background work (priority low: coding agents, benchmarks) take
   a lane only while another one stays free.
3. A voice question cancels background work only when every lane is taken.
4. Voice goes first, then Bible, devotional and study questions, then other
   chats, then background work.
5. Background work always runs in the last lane. The voice assistant's system
   prompt is about 12,000 tokens, and reading it again takes 30 seconds, so its
   lane must keep it. The prompt keeper refreshes it beside background work.
   `cache-idle-slots = false` keeps the engine from emptying a lane that is idle.

## The order of the work

1. Ran the stock engine on both cards at the full context, with MTP: 50 to 65.
2. Looked for people with the same cards and found the P100 patches.
3. Built the patched engine, first for the P100 alone: 36.7 stock, 53 to 58.8
   patched with the cache.
4. Added the 4060 again. The cache did nothing useful there, because it expected
   one card. Changed it (point 3 above).
5. Tried a larger cache, more threads, more drafted tokens, sampling on the card,
   polling, and `f16` and `q8` for the context. None helped: the P100 itself was
   busy for most of each step.
6. Read what the file is made of and found the 5, 6 and 8 bit parts. Made the
   true Q4 copy: 70 to 80 on code.
7. Tried it on the stock engine, hoping to drop the custom one. Writing code
   stayed at 55 to 58, so the custom engine stays.
8. Compared answers, long conversations and batch sizes. Batch 1024 reads new
   text at 415 instead of 283 tokens a second and writes just as fast.
9. Compared our copy with the published 4 bit file at the same settings. The
   published one was slightly faster and is tuned by its authors, so it is used.

## What did not help

| Tried | Outcome |
|---|---|
| Three drafted tokens | slower: 62 code, 56 essay |
| Drafting only when sure (0.75, 0.5, 0.3) | slower or the same |
| Batch 2048 | reads at 541, but slower in long conversations |
| No cache, 5 expert layers in main memory | as fast, but the P100 was full and speech stopped working |
| `FUSE_PRE_ADD`, `FUSE_ADD_UNARY_MUL` | no gain, and answers differ between runs |

## Checking that the right engine runs

A test can quietly use the stock engine. Two proofs:

```sh
docker exec llama-server sh -c 'grep -o "/p100/[^ ]*" /proc/[0-9]*/maps | sort -u'
docker logs llama-server 2>&1 | grep "expert cache"
```

The second must name the number of places, the number of layers and the card.

## When the P100 becomes slow

This was a fault in the open source driver, and it is fixed there since
24 December 2026 (local commit `251f9d1`, "a way back that misses goes one rung
lower instead of ending the clock plan").

What happened: the driver keeps the power limit by moving the clock up and down
one point at a time, and accepts a clock that is at most 0.20 % off. A P100 that
had been hot for hours came back 0.30 % low (2624 MHz where 2632 was asked).
A step up did not arrive, the step back missed as well, and the driver ended its
clock control for good (kernel log: note `4c4703d9` with outcome 1, then
`4c4703ca` with reason 4). The card then reported no clock and no power, and
answers dropped to about 19 tokens a second.

What it does now: a step back that misses goes one point lower and tries again,
at most four times. Clock and voltage only ever go down on that way. The point
that failed is left out for ten minutes. The kernel log then says "the move up
to ... did not arrive" and the card carries on.

The repair without a restart stays as a safety net: `scripts/gpu/gpu-recover`
stops the card's services, releases both cards, loads the driver again and
starts the services, in under a minute. `gpu-watch` checks every minute and does
this by itself, at most once every 15 minutes, and after a failed repair again
after two hours.

The proxy is frozen during the repair. Otherwise it sees the language model
disappear, starts it again within three seconds and the driver cannot be
released. Requests wait meanwhile instead of failing. First repair of a real
fault: 24 December 2026, 40 seconds, from 29 back to about 70 tokens a second.
The first answer after a reload is slower, because part of the model is read
from disk again.

The driver's display parts are switched off, because the desktop runs on the
Ryzen graphics. With them loaded the driver could not be released.

Install on the host:

```sh
sudo scripts/gpu/install.sh
```

## Pictures, music and speech on both cards at once

Every task uses all cards; the others wait, the more important one goes next. No setting changes that.

**Pictures.** The engine gives each card its layers of the drawing model. The cards take turns within
a step: one calculates its layers and hands the result to the other. What went wrong on the way:

1. Drawing on two cards crashed the P100 with an illegal memory access and left it stuck. This was a
   fault in stable-diffusion.cpp (report 2225): a calculation was given to the second card after the
   first had it. It is fixed since change 2262, so `SD_CPP_COMMIT` must not go back behind that.
2. Then every picture came out white. The P100 has no fast whole-number products, so the engine
   multiplied in half precision, and the numbers in a picture model are too large for that. Scaling
   them down (`--linear-scale`, `--attn-scale`) did not help. `sd-entrypoint.sh` now sets
   `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` when a card older than 2017 is fitted.
3. The engine shares a model by memory, which left half of the faster RTX 4060 empty. Our patch
   (`patches/sdcpp-fill-the-fast-card.patch`, `SD_FIRST_CARD_FILL`) fills it first: 8.1 instead of 9.0
   seconds a step at 1216x832.
4. A swap with two photos and two LoRAs then ran out of memory, because the engine always keeps 2 GB
   free. The patch keeps free what the job really needs, measured from its own calculation.

**Queue.** A queued chat could get onto the language model at the moment it was being unloaded for a
picture, and the engine loaded it again on top. Now nobody gets in once a model is told to leave.

**Voice first.** A picture takes one to eight minutes, and until 24 December 2026 the voice assistant
gave no answer in that time. Now a request of priority HIGH or above interrupts a picture or song: it
gives up the cards, the voice gets them, and when nobody has said anything for `VOICE_QUIET_S` (25)
seconds it is made again from the start. After three interruptions it is finished all the same. Chats
and background work wait until it is done.

**Music.** `patches/acestep-every-card.patch` puts whole layers of every step on each card.

**Speech** is a small model. A text of several sentences is spoken by all cards that have room, each
taking the next sentence. Beside Qwen4 only the P100 has that room (a voice needs about 0.8 GB; the
RTX 4060 has 0.5 GB left), so an answer of the voice assistant is spoken by one card.

## Sources

- <https://github.com/shinbunbun/llama-cpp-p100-patches>
- <https://github.com/ggml-org/llama.cpp>
- <https://github.com/natkal-coder/p100-moe-llamacpp>
- <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>

## Letting Qwen4 see

The model reads pictures itself once its picture encoder is next to it (`mmproj`, 0.9 GB, from the page the
model came from). Before, a page went to the separate vision model, which has to work on the processor while
Qwen4 holds the cards.

| Same picture | Separate model on the processor | Qwen4 with its encoder |
| --- | --- | --- |
| Two-page PDF | gave up after 300 s | 21 s, every checked word right |
| Poster | gave up after 300 s | 6 s |

The encoder leaves the P100 almost full. At `n-cpu-moe 21` writing was as fast as without it (58 tokens a second
for code, 80 on the repeat), but that was measured while speech was idle. Speech rests at 1.0 GB and needs more
while it speaks, and it failed for lack of memory. So the setting is `n-cpu-moe 24`:

- Speaking a text of 1,200 characters takes 2.1 s with Qwen4 loaded, and at least 766 MB stay free meanwhile.
- Code is written at 66 to 75 tokens a second, and at about 30 while speech runs at the same moment.
- If the card is full all the same, speech carries on with the processor and returns to the card later.

Measure free memory while speech runs, never while it is idle.

## Other mixture models

Models of this kind do not need the work above. Without its own `n-cpu-moe` or `n-gpu-layers` a model gets
`n-gpu-layers = auto` and `fit = on`: llama.cpp measures the cards it finds and fills them. Measured with speech
loaded, on the two models whose saved numbers came from the time with one 8 GB card (24 December 2026):

| Model | Saved numbers | Fitted | Reading a 9,357-token text |
| --- | --- | --- | --- |
| kat-coder v2.5 (35B), 64K context | 21.8 tokens a second, 7.5 of 24 GB used | 72.2, 21.3 GB used | 270 to 844 tokens a second |
| Qwen 3.6 35B with its draft model, 128K context | 24.8 | 43.9 | 409 to 626 tokens a second |

The fitting does not count the memory of a built-in draft model: Qwen 3.6 failed to load with the usual 1 GB
left free, so such models leave 2 GB (`fit-target = 2048`). A profile with its own numbers is never changed;
Qwen4 keeps the ones above, which were measured with speech and the picture encoder in use.

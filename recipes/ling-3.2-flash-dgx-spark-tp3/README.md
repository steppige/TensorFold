# Recipe: Ling-3.2-flash EXL3 3.4 bpw on 3× DGX Spark (TP=3 over ConnectX-7, MTP)

This branch (`ling-3.2-flash-spark-tp3`) serves
[inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) (text model) quantized to EXL3
3.4 bpw on **three NVIDIA DGX Spark (GB10, 128 GB)** with TensorFold, tensor parallel 3 over ConnectX-7, with
MTP drafting and YaRN ×4 up to 430,080 tokens of context per chat.

- **Weights** (227 GB, ~76 GB per node):
  [steppi/Ling-3.2-flash-EXL3-3.4bpw](https://huggingface.co/steppi/Ling-3.2-flash-EXL3-3.4bpw)
- **Engine changes**: one commit on top of `536eb68b` (branch `ling-850-f` of
  [ajensenwaud/TensorFold](https://github.com/ajensenwaud/TensorFold), the Ling port). The same change is published
  as a patch in the model repository (`serving/patches/tensorfold-ling-tp3-mtp.patch`); `git diff 536eb68b` on this
  branch, outside `recipes/`, is identical to it.
- **This folder**: the scripts to build the engine, start the three ranks and repeat the measurements.

## What the engine changes do

They touch only the Ling family, two environment-rule files and the Ling TP test:

- **TP over 3 ranks**: head pairs split 22/22/20, 128-wide expert blocks, N-way reduce.
- **MTP** (`zig/src/families/ling/mtp.zig`): the model's MTP layer (layer 72: MLA + MoE + full lm_head) lives on
  rank 0, absorbs the prompt during prefill and drafts one token per step. The trunk verifies drafts in its exact
  16-row window, so the served tokens are always the trunk's.
- **Prompt cache** that also saves and restores the MTP rows.
- **`TF_LING_MOE_EXTRA`**: rotating split of the 10th expert block (1280-wide experts = 10 blocks of 128 over 3 ranks);
  without it the last rank carried ~23 GB more.
- **`TF_LING_YARN`**: YaRN past the trained 262,144 tokens with the `rope_scaling` of inclusionAI's model card
  (factor 4, original 262,144); cos/sin scaled by 0.1·ln4+1, softmax scale unchanged (`mscale_all_dim=0`).
- Per-rank memory estimates and logs.

## Measured

3× DGX Spark linked by ConnectX-7 (RoCE, switchless triangle), TP=3, otherwise idle. Decode in tokens/s.

| configuration | 1 chat | 4 chats (total) | 4 chats at ~16K context (total) |
|---|---:|---:|---:|
| MTP off | 27.0 | 54.9 | 52.7 |
| **MTP on (1 draft)** | **~42** (41.8–42.1) | **71.4** | **68.9** |

- At temperature 0 the output with MTP on is **identical token for token** to MTP off on all 7 test prompts
  (5 chats, a tool-call round trip, a 34,658-token prompt), checked twice (`check/identity.py`).
- Prefill: ~600 tok/s on a 35K-token prompt. It slows down on very long prompts: 400K tokens took 28.6 minutes.
- `CONTEXT=262144 PARALLEL=8`: 8 chats decode 89 tok/s in total.
- 2 drafts: 42.9 tok/s for one chat, slower with several, so 1 draft is the default.

## What you need

- **3× DGX Spark (GB10, 128 GB)**, aarch64, Docker with the NVIDIA container runtime, and
  `nvcr.io/nvidia/pytorch:26.07-py3` pulled on all three nodes (the engine runs in it, mounted read-only).
- **ConnectX-7 between the nodes.** Measured on a switchless triangle (each node cabled to both others, one CX7 port
  per peer, each link in its own subnet). With a switch, set `NCCL_HCAS`/`ROCE_HCAS` to your devices.
- Any IP network shared by the three nodes for the NCCL bootstrap, and passwordless ssh from node 0 to nodes 1 and 2.
- The weights (227 GB) at the same path on every node, ideally on local NVMe.
- Nothing else large on the GPUs: each node holds ~76 GB of weights plus the KV cache.

## Quick start

```bash
# on all three nodes
hf download steppi/Ling-3.2-flash-EXL3-3.4bpw --local-dir /models/Ling-3.2-flash-EXL3-3.4bpw
docker pull nvcr.io/nvidia/pytorch:26.07-py3

# on node 0
git clone --branch ling-3.2-flash-spark-tp3 https://github.com/steppige/TensorFold
cd TensorFold/recipes/ling-3.2-flash-dgx-spark-tp3
./setup.sh                                          # Zig 0.17.0 + libtfgrammar (TensorFold 1.3.10 release)
./build.sh                                          # builds tensorfold-native from this checkout in the NGC image
cp settings.env.example settings.env && $EDITOR settings.env   # NODE0_IP, NODE1_IP, NODE2_IP, PACK_DIR, PORT
./run.sh secret                                     # shared rank key on all nodes (once)
./run.sh start                                      # syncs out/ to nodes 1 and 2, starts 3 ranks, waits for /v1/models
python3 check/chat.py "Hello! Introduce yourself in three lines."
```

The server speaks the OpenAI API (`/v1/chat/completions`, streaming, tool calls) on node 0 at `PORT`.
`./run.sh stop | status | logs [rank] | print` (`print` shows the exact `docker run` of each rank). For systemd or
another supervisor, point it at `serve.sh` (it stops the three ranks on SIGTERM). Loading takes a few minutes.

## Settings

In `settings.env` (or the environment, which wins). Recommended values:

| variable | recommended | meaning |
|---|---|---|
| `CONTEXT` | 430080 | tokens per slot. Past 262144 YaRN ×4 turns on (`YARN=auto`) |
| `PARALLEL` | 4 | slots (concurrent chats). 4 at 430080 leaves ~11 GiB of prompt cache |
| `MTP` | 1 | one MTP draft per step on rank 0. `0` = off |
| `MOE_EXTRA` | 11,25,32 | MoE layers in which each rank holds the 10th expert block (memory balance) |
| `RESERVE_GIB` | 4 | GiB left to the OS on each node |
| `PREFILL_SHARE` | 0.85 | share of time given to prefill while other chats decode |
| `YARN` | auto | YaRN factor 4 only past 262144 |

## Checks

```bash
python3 check/identity.py mtp-on                     # with MTP=1
MTP=0 ./run.sh start && python3 check/identity.py mtp-off
python3 check/identity.py --compare mtp-on mtp-off   # 7/7 identical expected
python3 check/mtpbench.py run1 1,4,8                 # decode tok/s, short prompts
python3 check/needle.py 400000                       # needs CONTEXT >= 430080
```

`LING_URL` (default `http://127.0.0.1:8000/v1/chat/completions`) and `LING_MODEL` point the checks elsewhere.

## Known limits

- Built and measured for **exactly three nodes**; other node counts are untested.
- **Prefill is slow on long prompts**: minutes for 100K+ tokens, 28.6 minutes for 400K. The prompt cache avoids paying
  it again on the next turn of the same conversation.
- **8 slots × 430,080 do not fit on three nodes**: the MLA latent cache is replicated on every rank. Up to ~290K
  context 8 slots fit; at 430,080 at most 6 (4 recommended).
- **Beyond 262,144 tokens** (the trained window) quality has only been checked with needle-in-a-haystack tests
  (found at 161K and 400K tokens).
- MTP with more than one draft is slower as soon as two chats run.
- The vision tower of Ling-3.2-flash is not included in the weights.

## Credits and licenses

- **Model**: [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash), MIT license; the
  quantized weights follow it.
- **Engine**: [TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0, © 2026 TensorFold contributors (code
  before 0.6.0 keeps its MIT notice, see `LICENSES/` and `THIRD_PARTY_NOTICES.md`).
- **Ling port**: Anders Jensen-Waud, branch `ling-850-f` of
  [ajensenwaud/TensorFold](https://github.com/ajensenwaud/TensorFold), which this branch builds on.
- **Quantizer**: [exllamav3](https://github.com/turboderp-org/exllamav3) by turboderp (MIT).
- The changes on this branch and the scripts in this folder are Apache-2.0, like TensorFold. Zig and the NGC
  PyTorch container are downloaded by the scripts under their own terms and are not part of this recipe.

Contributions welcome: issues and pull requests on this fork (other node counts, switch topologies, measurements)
are appreciated.

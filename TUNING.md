# What to tune on the two-Spark profile

Keep one loaded pair for [request-level experiments](BENCHMARK.md). Start
with end-to-end time for a correct answer. Measure decode, time to first
text, queueing under load and long-input prefill separately. Publishing
a single tokens-per-second number hides those differences.

## Which changes can run together

The shipped profile uses one RoCE rail, the 2.92 bpw mul1 pack, two
slots, full routing and rank-local Engram. It can test request-level
drafting and supplied predictions without rebuilding. Use a separate
profile for changes to the context, pool, prefill chunks or expert
settings. Regenerate matching assets and recheck the profile digest,
rank programs and quality suite for each one.

| Experiment | Mechanism and code | Decision rule |
| --- | --- | --- |
| DSpark and copy drafting | [Draft settings](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/scripts/config.sh) and [draft code](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/draft) | Hold sampling, output length and prompt constant. Track accepted tokens per step. Score predictions separately from ordinary completions. |
| Prefill on GB10 | [Mia kernels](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/1035d447827b390a0c5e188dbb744d1b74265940/zig/patches-upstream) and [C1 preset](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/scripts/local.sh.c1-example) | Regenerate matching AOT kernels for 4K prefill. Time long cold prompts and check for regressions on concurrent decode. |
| Engram on NVMe | [Packed rows](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/engram_rows_linux.zig) and [in-place alternative](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/ENGRAM-INPLACE.md) | Measure cold and warm reads, I/O latency and disk footprint. Keep local tables on each rank. |
| Active KV | [Layout](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/kv/layout.zig), [budget](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/kv/budget.zig), [split](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/kv/split.zig) | Mia defaults to replicated FP8 MLA. At 1,790 bytes/token the 1,572,864-token shared pool costs 2.62 GiB per rank. 1,048,576 per request is a ceiling. Four independent million-token requests exceed the pool. Adjust `POOL_TOKENS` explicitly. |
| Prefixes and disk sessions | [TensorFold sessions](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/sessions_gpu.zig), [snapshot](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/session_snapshot.zig), [resume test](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/tools/resume_bench.py) | Only test with synthetic or consented inputs. Record cold TTFT, restore TTFT, hit rate and bytes written separately. A saved session can contain recoverable prompt data. |
| Expert top-p | [Runtime switch and tool troubleshooting](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md#tool-call-troubleshooting) | Compare empty with 0.85 under identical inputs. This skips expert work, keeps the checkpoint intact and can change output. Reject repeated calls or quality loss. |
| REAP | [Method](https://arxiv.org/abs/2510.13999), [Cerebras implementation](https://github.com/CerebrasResearch/reap/blob/1970473c51ca3caeb98c10392f15b3a08a672974/src/reap/main.py), [LibertAI guide](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/README.md), [vision data](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/scripts/build_calib_vl.py), [calibration](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/scripts/reap_calibrate.py), [pruning](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/scripts/prune_experts.py), [verification](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/scripts/verify_prune.py) | Separate checkpoint experiment. Measure saliency on representative text and images, mask first, evaluate on a holdout, then export to a new directory. Recheck router shapes, expert mapping, tokenizer and engine support. Infrequent experts can still matter. |
| Cold experts and SSD-backed KV | [ds41-fast TP2](https://github.com/knapcio/ds41-fast/blob/329734c7e8132c1db2000a86f826eac54fe3931b/docs/tp2.md), [architecture](https://github.com/knapcio/ds41-fast/blob/329734c7e8132c1db2000a86f826eac54fe3931b/docs/architecture.md), [expert offload](https://github.com/knapcio/ds41-fast/blob/329734c7e8132c1db2000a86f826eac54fe3931b/src/tp2_expert_offload.cpp), [NVMe KV control](https://github.com/knapcio/ds41-fast/blob/329734c7e8132c1db2000a86f826eac54fe3931b/scripts/nvme_kv_ctl.py), [interference test](https://github.com/knapcio/ds41-fast/blob/329734c7e8132c1db2000a86f826eac54fe3931b/tests/bench_nvme_kv_interference.cpp) | Separate engine. Measure miss rate, tail latency and competition with Engram I/O. Verify the engine supports the exact on-disk format. |
| Headless memory | [spark-attic design](https://github.com/bertholomus/spark-attic/blob/47c6d47aab3c59ad832ba3add5f8aafd51ed4d49/README.md), [installation](https://github.com/bertholomus/spark-attic/blob/47c6d47aab3c59ad832ba3add5f8aafd51ed4d49/INSTALL.md), [benchmark](https://github.com/bertholomus/spark-attic/blob/47c6d47aab3c59ad832ba3add5f8aafd51ed4d49/scripts/attic-bench.py) | Kernel module and privileged daemon. Leave off unless memory pressure justifies a separate driver and recovery review. No guaranteed memory gain from a display flag. |

## Other serving paths

- [jayleaton 1214 installation](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/blob/5e5598003aba781f2a272eb8b93c9ca9317ae58c/docs/INSTALL.md),
  [Spark settings](https://github.com/jayleaton/deepseek-v41-tensorfold-spark/blob/5e5598003aba781f2a272eb8b93c9ca9317ae58c/config/prod-zig-flash1214.env.example)
  and [2.25 bpw pack](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw).
  Test the smaller pack on the same quality suite before switching.
- [sfxnz vLLM guide](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/4e0707f5ac43c33c3e3d530d51fcbc68cda2b3f8/README.md),
  [recipe](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/4e0707f5ac43c33c3e3d530d51fcbc68cda2b3f8/recipe.yaml), [KV audit](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/4e0707f5ac43c33c3e3d530d51fcbc68cda2b3f8/docs/KV_CAPACITY_AUDIT.md),
  [DSpark residency](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/4e0707f5ac43c33c3e3d530d51fcbc68cda2b3f8/docs/DSPARK_RESIDENCY.md) and
  [2.78 bpw pack](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3).
  Keep the MCG pack and its loader together.
- [REAP 256E](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-REAP-256E),
  [272E](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-REAP-272E)
  and [256E two-node deployment](https://github.com/Reederey87/deepseek-v41-flash-reap-2x-dgx-spark/blob/4ccddc8801757e3f26b162688ddd6bcdd0668bdb/README.md).
  Verify the parent revision before using either as a 1214 comparator.
- [0xBakeer keep sets](https://github.com/0xBakeer/deepseek-v41-flash-spark/blob/45a0caffc8f080f8fd32d22f4e3d4e9122e25e5f/docs/keep-sets.md),
  [expert reader](https://github.com/0xBakeer/deepseek-v41-flash-spark/blob/45a0caffc8f080f8fd32d22f4e3d4e9122e25e5f/engine/experts.py) and
  [AgentSparko 1017](https://github.com/AgentSparko/DSV4.1-Flash-1017-REXL3-Spark-vision-experts-offload/blob/fbea348190f30a10839e20fe8a4abdef45d38ff7/docs/ENGINEERING_NOTES.md)
  are single-node references. The latter uses an older model.
- [Mia’s earlier vLLM path](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/blob/6f7d1590ad49a2b8995188e45d7b9db31e677452/README.md) and
  [0xSero launcher](https://github.com/0xSero/DeepSeek-V4.1-Flash-Two-Sparks/blob/ee688184827e50f296bfdaf4215e04d3a4f942c3/scripts/launch.sh) use different setups.
  Do not mix their checkpoint layouts or speed figures into this baseline.

## Compare with the reference

Use [Mia's pinned benchmark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/tools/bench.py)
for the reference prompt. The
[upstream results](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md)
report 55.9 tokens/s for a greedy stream, 119.3 total at four streams
and 86–93 on sampled code. Their run uses two rails and expert top-p
0.85. Our recipe uses one rail and retains full routing. Record the
sampling settings, corpus, context length, concurrency, timing window
and accepted drafts before comparing speed.

### What fits in the pool

The 262,144-token pool at 1,790 bytes per token accounts for 447.5 MiB
per rank in the replicated layout before allocator overhead and other
attention state. It allows two slots with a 131,072-token cap. Input
and generated tokens share that limit. Moving historical prefixes to
disk could improve repeated sessions. It does not increase the amount
of active context a request can use. Keep saved sessions disabled for
shared traffic until retention and separation have been decided.

### What pruning changes

An expert with no selections in one trace might be vital for other
prompts. First save a full-routing baseline for held-out coding, tools,
multilingual and long-context tests. Compare per-layer expert usage under
a mask, then check the smaller checkpoint with its matching loader.
Keep the original weights and any new export separate. The EXL3 reader
here accepts the locked layout. A 256-expert checkpoint needs an
independent compatibility check before it can replace those weights.

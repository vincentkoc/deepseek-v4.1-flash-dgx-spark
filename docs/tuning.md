# Tuning references

Start with [our results](results.md) and [Mia's settings](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/scripts/config.sh).
Change one setting at a time and keep the model, prompt set, concurrency
and clocks fixed. Measure long-input latency separately from decode.

- **Prefill.** [Mia's C1 preset](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/scripts/local.sh.c1-example)
  uses 4,096-row kernels. Rebuild matching assets and check both long
  prompts and interactive latency under load.
- **NVMe.** Both ranks already stream local [Engram rows](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/engram_rows_linux.zig).
  [Saved sessions](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/session_snapshot.zig)
  can reuse prefixes across requests. They may retain prompt content and
  leave the active context limit unchanged. Use synthetic inputs first.
- **Experts.** Runtime top-p can change answers without changing the
  checkpoint. Test tools, code, multilingual text and retrieval before
  trying [REAP](https://github.com/Libertai/deepseek-v41-flash-reap/blob/210ccebac92172fb58655c7b95f6a6776f57a641/README.md).
  Pruning creates a new checkpoint and needs a compatible loader.

[Full reference list with code and guides](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/f6c2a39120878047428f9dd41ff6637f6d0c97b4/TUNING.md)

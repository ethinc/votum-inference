# votum-inference

Inference code for Ethinc's Votum decision models, as used for their Decision Index 0.3 submissions:

| Model | Base model | Public index | This repo at |
| --- | --- | ---: | --- |
| [Ethinc/Votum-4B-bidir](https://huggingface.co/Ethinc/Votum-4B-bidir) | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 62.62 | `main` |
| [Ethinc/Votum-E4B-bidir](https://huggingface.co/Ethinc/Votum-E4B-bidir) | [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) | 61.46 | commit [`91f2854`](https://github.com/ethinc/votum-inference/tree/91f2854) |

Both are LoRA adapters read through the base model's own output layer. Each submitted run is reproduced with the
commit in its row: the modules are copied unchanged from the commit that produced it.

| File | Role |
| --- | --- |
| `src/nizpertus/zeroshot.py` | The engine (`nizpertus.zeroshot:Engine`), a subclass of the kit's `Engine` |
| `src/nizpertus/readout.py` | Option scoring, packed/tree attention masks, bidirectional prompt reading, adapter scaling |
| `src/nizpertus/linear_tree.py` | The request's tree through Qwen3.5's linear-attention (Gated DeltaNet) layers |
| `src/nizpertus/bench_suite.py` | The batched runner that produced the submitted results |

## Install

```bash
pip install -e .   # CUDA build of torch 2.14.1 recommended (the runs used cu130)
```

Qwen3.5's linear-attention layers need the Gated DeltaNet kernel of
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention). The run used fla 0.5.1 as vendored in
`unsloth-zoo` 2026.10.7, which this package installs; an installed `fla` is used first if there is one. Without
either, the engine falls back to a much slower torch scan.

## Votum-4B-bidir

### Reproduce the submitted run (batched)

```bash
python -m nizpertus.bench_suite run \
  --out runs/votum-4b-bidir \
  --suite-dir <decision-index suite-0.3 dir> \
  --engine nizpertus.zeroshot:Engine \
  --model Ethinc/Votum-4B-bidir \
  --max-tokens 16384 --batch-tokens 65536 --max-batch 512 \
  --option attn=flex pack=true compile=default linear_closed=32

python -m decision_index score --edition 0.3 --results runs/votum-4b-bidir/results.jsonl
```

The temperatures (choice 0.8775, noul 0.8155), `adapter_scale` 0.7 and `bidirectional` true are read from the
model repo's `readout.json`. The model runs in bfloat16, with thinking off in the chat template. The prompt is read
both ways in the 8 full-attention layers; the 24 linear-attention layers stay causal, and with `linear_closed=32`
they read questions of at most 32 tokens, options included, in closed form. Prompts longer than 16,384 tokens are
refused as unsupported, never truncated. In the submitted run, 2 scoreable requests were refused this way.

The run's `environment.json` names the model `Ethinc/Votum-Qwen3.5-4B-bidir`, the repo's name at the time; it was
renamed to `Ethinc/Votum-4B-bidir` and the old name redirects.

### One request at a time (kit runner)

The engine also runs under the kit's own runner, one request per call, for example to measure single-request latency:

```bash
python -m decision_index run --edition 0.3 --engine nizpertus.zeroshot:Engine \
  --model Ethinc/Votum-4B-bidir --option max_tokens=16384 --limit 200
```

Setup used for the submitted run: 1× NVIDIA B300 SXM6, torch 2.14.1+cu130, transformers 5.17.0, CUDA 13.0.

## Votum-E4B-bidir

Check out commit `91f2854`, whose README has the commands of that run (batch_tokens 32,768, no `linear_closed`).

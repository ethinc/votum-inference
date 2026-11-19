# votum-inference

Inference code for [Ethinc/Votum-E4B-bidir](https://huggingface.co/Ethinc/Votum-E4B-bidir), a LoRA adapter on
[nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), as used for its
Decision Index 0.3 submission.

The three modules are copied unchanged from the commit that produced the submitted run:

| File | Role |
| --- | --- |
| `src/nizpertus/zeroshot.py` | The engine (`nizpertus.zeroshot:Engine`), a subclass of the kit's `Engine` |
| `src/nizpertus/readout.py` | Option scoring, packed/tree attention masks, bidirectional prompt reading, adapter scaling |
| `src/nizpertus/bench_suite.py` | The batched runner that produced the submitted results |

## Install

```bash
pip install -e .   # CUDA build of torch 2.14.1 recommended (the run used cu130)
```

## Reproduce the submitted run (batched)

```bash
python -m nizpertus.bench_suite run \
  --out runs/votum-e4b-bidir \
  --suite-dir <decision-index suite-0.3 dir> \
  --engine nizpertus.zeroshot:Engine \
  --model Ethinc/Votum-E4B-bidir \
  --max-tokens 16384 --batch-tokens 32768 --max-batch 512 \
  --option attn=flex pack=true compile=default

python -m decision_index score --edition 0.3 --results runs/votum-e4b-bidir/results.jsonl
```

The temperatures (choice 0.9908, noul 0.9854), `adapter_scale` 0.7 and `bidirectional` true are read from the
model repo's `readout.json`, and the model runs in bfloat16. Prompts longer than 16,384 tokens are refused as
unsupported, never truncated. In the submitted run, 2 scoreable requests were refused this way.

## One request at a time (kit runner)

The engine also runs under the kit's own runner, one request per call, for example to measure single-request latency:

```bash
python -m decision_index run --edition 0.3 --engine nizpertus.zeroshot:Engine \
  --model Ethinc/Votum-E4B-bidir --option max_tokens=16384 --limit 200
```

Setup used for the submitted run: 1× NVIDIA B300 SXM6, torch 2.14.1+cu130, transformers 5.17.0, CUDA 13.0.

"""Output-layer readout of a base model or a trained one: `--engine nizpertus.zeroshot:Engine`.

Scores like the kit's `transformers` engine (the readout itself is `nizpertus.readout`), faster:
many requests per forward pass through the batched runner (`nizpertus.bench_suite run`), each
request one packed sequence. `--model` is a base model, or a folder or repo with a readout
adapter from `nizpertus-readout` (base + LoRA, and the temperatures fitted on its holdout).
`--option adapter_scale=0.9` runs the adapter at 90% of its trained strength (default: the
readout's `readout.json`, else 1). `--option bidirectional=true` reads prompts both ways in the
full-attention layers (default: the readout's `readout.json`, else false); only for a model
trained so. Speed, the same answers within bf16 noise: `--option pack=true` (flex only) lays a
batch's requests end to end in one sequence instead of padding them to the longest, and
`--option compile=default` compiles each decoder layer (`readout.compile_layers`, dynamic shapes;
minutes of compiling first), as the training run's passes and its stored base's pass do.

`__call__` (the kit's one-request path) answers one request through the same packed path, so the
kit's own runner gets the fast path too. `reference` is the unpacked reference (one causal pass per
question, options continued from a copy of its cache); `run --check N` measures the packed path
against it.
"""

import copy
import json
import os

import torch
from decision_index.engines import Engine as KitEngine
from decision_index.engines import Unsupported

from nizpertus import linear_tree
from nizpertus.readout import (
    FLEX,
    Question,
    Readout,
    Refused,
    compile_layers,
    register_flex,
    scale_adapter,
)

READOUT_CONFIG = "readout.json"  # a trained readout's temperatures, next to its adapter


def readout_config(model, revision=None) -> dict:
    """A trained readout's `readout.json` (local folder or Hub repo); empty for a base model."""
    from transformers.utils import cached_file

    path = cached_file(
        model,
        READOUT_CONFIG,
        revision=revision,
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=False,
    )
    return json.loads(open(path, encoding="utf-8").read()) if path else {}


def flag(value) -> bool:
    """A boolean option from the command line (`true`, `1`, ...) or a config."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off", "none", ""):
        return False
    raise ValueError(f"expected true or false, not {value!r}")


def end_key_mode(value) -> bool | str:
    """`Readout.end_key` from an option or a trained readout's config: `"auto"` when unset."""
    text = str(value).lower()
    if value is None or text == "auto":
        return "auto"
    if text in ("true", "1", "yes", "always"):
        return True
    if text in ("false", "0", "no", "never"):
        return False
    raise ValueError(f"end_key must be auto, true or false, not {value!r}")


class Engine(KitEngine, Readout):
    name = "zeroshot"
    latency = (
        "Batched: one forward pass per batch of requests, each request one sequence with its "
        "shared state prefix encoded once; excludes model loading."
    )

    def __init__(
        self,
        model,
        revision=None,
        max_tokens=None,
        device=None,
        dtype=None,
        attn=None,
        chat_template=True,
        end_key=None,
        adapter_scale=None,
        bidirectional=None,
        pack=None,
        compile=None,
        linear_closed=None,
        **options,
    ):
        super().__init__(**options)
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = getattr(torch, dtype or ("bfloat16" if self.device == "cuda" else "float32"))
        attn = attn or ("flex" if self.device == "cuda" else "sdpa")
        if attn == "flex":
            register_flex()
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        # A folder or repo with adapter_config.json loads as its base model plus the adapter.
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model,
                revision=revision,
                dtype=self.dtype,
                attn_implementation=FLEX if attn == "flex" else attn,
            )
            .to(self.device)
            .eval()
        )
        self.attn = attn
        # `--option pack=true`: a batch as one sequence, requests end to end (flex block masks).
        self.pack = flag(pack) if pack is not None else False
        if self.pack and attn != "flex":
            raise ValueError("pack=true needs attn=flex")
        # `--option compile=default`: decoder layers compiled for dynamic shapes (below, once
        # the adapter's strength is set). CUDA graphs (reduce-overhead) need one fixed pass
        # shape, which the runner's batches don't have.
        mode = "none" if compile is None else str(compile).strip().lower()
        if mode not in ("default", "none"):
            mode = "default" if flag(mode) else "none"  # true/false; anything else raises
        self.compile = None if mode == "none" else mode
        self._read_config()
        # `--option linear_closed=`: linear-attention layers read a question of at most that many
        # tokens, its options' included, in closed form (`linear_tree`'s closed subtrees).
        if linear_closed is not None:
            self.linear_closed = int(linear_closed)
        limit = self.position_limit
        self.max_tokens = min(filter(None, (limit, max_tokens and int(max_tokens))), default=None)
        self.chat_template = chat_template and getattr(self.tok, "chat_template", None) is not None
        trained = readout_config(model, revision)
        # `--option end_key=`: auto (the default, or the trained readout's), true or false.
        self.end_key = end_key_mode(end_key if end_key is not None else trained.get("end_key"))
        # `--option adapter_scale=`, else the trained readout's (1: the adapter as trained).
        self.adapter_scale = float(
            adapter_scale if adapter_scale is not None else trained.get("adapter_scale", 1.0)
        )
        if self.adapter_scale != 1.0 and not scale_adapter(self.model, self.adapter_scale):
            raise ValueError(f"adapter_scale={self.adapter_scale}, but {model} has no adapter")
        # `--option bidirectional=`, else the trained readout's: prompts read both ways in the
        # full-attention layers (`Readout.bidirectional`), as such a model was trained.
        self.bidirectional = flag(
            bidirectional if bidirectional is not None else trained.get("bidirectional", False)
        )
        if self.compile:
            compile_layers(self.model, True, mode=self.compile)
        end = self.tok.convert_ids_to_tokens(self.reply_end())
        self.temperatures = trained.get("temperatures", {})
        self.model_id = model
        self.provenance = {
            "kind": "readout" if trained else "zeroshot",
            "repo": model,
            "revision": revision or getattr(self.model.config, "_commit_hash", None),
            "base_model": trained.get("base_model"),
            "temperatures": self.temperatures,
            "adapter_scale": self.adapter_scale,
            "bidirectional": self.bidirectional,
            "bidirectional_layers": self.both_ways,
            "dtype": str(self.dtype).removeprefix("torch."),
            "attn_implementation": attn,
            "packed": self.pack,
            "compiled": self.compile,
            "context_limit_tokens": self.max_tokens,
            "chat_template": self.chat_template,
            "chat_template_options": Readout.TEMPLATE_OPTIONS if self.chat_template else None,
            "linear_attention": None
            if self.linear_context is None
            else "the request's tree read branch by branch, each branch's convolution and "
            f"recurrent state forked from its parent's ({linear_tree.kernel(self.device)} scan"
            + (
                f": {linear_tree.fla_source()})"
                if linear_tree.kernel(self.device) == "fla"
                else ")"
            )
            + (
                f"; questions of at most {closed} tokens with their options read in closed form"
                if (
                    closed := linear_tree.CLOSED_MAX
                    if self.linear_closed is None
                    else self.linear_closed
                )
                else ""
            ),
            "reply_end": end,
            "policy": "The kit's transformers-engine prompt; each option scored by the summed "
            "log-probability of its key tokens"
            + {
                "auto": ", then, for a question where one key starts another, of the token that "
                "ends the reply",
                True: ", then of the token that ends the reply",
                False: "",
            }[self.end_key]
            + ", probabilities the softmax over options (divided by the temperature fitted for "
            "the question type, if trained). "
            "Questions of a request share their state prefix in one sequence under a tree mask "
            "(with dense masks, a request over the context limit goes one question at a time)"
            + (
                f"; in the full-attention layers ({self.both_ways}) the prompt is read both "
                "ways: the state sees every question's prompt, each question its own, option "
                "tokens stay causal"
                + (
                    ", and the linear-attention layers read every token causally. "
                    if self.linear_context is not None
                    else ". "
                )
                if self.bidirectional
                else ". "
            )
            + "Prompts that would exceed the context limit are refused as unsupported, never "
            "truncated. No option is filtered and the prompt template is fixed.",
        }

    def _questions(self, state, questions):
        try:
            return super()._questions(state, questions)
        except Refused as e:
            raise Unsupported(str(e)) from None

    def encode(self, state, questions):
        """A request as one packed sequence, or `Unsupported` if a prompt would not fit."""
        parts = self._questions(state, questions)
        packed, meta = self._pack(parts)
        tokens = sum(len(prompt) for *_, prompt, _ in parts)
        return packed, meta, tokens, parts

    def _response(self, meta: list[Question], scores: torch.Tensor, tokens: int) -> dict:
        answers = {}
        for q in meta:
            temperature = self.temperatures.get(q.type, 1.0)
            option_scores = scores[q.first : q.first + len(q.keys)].double() / temperature
            probs = option_scores.softmax(-1).tolist()
            p = dict(zip(q.keys, probs, strict=True))
            if q.type == "choice":
                answers[q.name] = {
                    "type": "choice",
                    "choice": max(q.keys, key=p.__getitem__),
                    "probabilities": p,
                }
            else:
                answers[q.name] = {"type": "noul", "noul": p["true"]}
        return {"model": self.model_id, "answers": answers, "usage": {"input_tokens": tokens}}

    def _one_by_one(self, e) -> bool:
        """Whether a request goes question by question from the start: with dense masks (not
        flex), one longer than the context limit, whose [L, L] masks would take gigabytes and
        fail, slowly, before the fallback. Each question alone is within the limit."""
        packed, meta = e[0], e[1]
        limit = self.max_tokens
        return (
            self.attn != "flex" and len(meta) > 1 and bool(limit) and len(packed.input_ids) > limit
        )

    def _by_question(self, parts) -> torch.Tensor:
        return torch.cat([self._scores([self._pack([part])[0]])[0] for part in parts])

    def decide_batch(self, encoded: list) -> list:
        """Answers for `encode`'s outputs in one forward pass. A single request too large for
        memory is answered one question at a time, and so, from the start, is one over the
        context limit with dense masks (`_one_by_one`)."""
        scores = [self._by_question(e[3]) if self._one_by_one(e) else None for e in encoded]
        rest = [i for i, s in enumerate(scores) if s is None]
        if rest:
            batch = [encoded[i] for i in rest]
            try:
                done = self._scores([e[0] for e in batch])
            except torch.OutOfMemoryError:
                if len(batch) > 1 or len(batch[0][1]) == 1:
                    raise  # the runner splits batches; a single question can't be split further
                done = None
            if done is None:  # out of the except block, so the failed pass's tensors are freed
                torch.cuda.empty_cache()
                done = [self._by_question(batch[0][3])]
            for i, s in zip(rest, done, strict=True):
                scores[i] = s
        return [
            self._response(meta, s, tokens)
            for (_, meta, tokens, _), s in zip(encoded, scores, strict=True)
        ]

    def __call__(self, state, questions):
        """One request through the packed path, as `decide_batch` answers it in a batch."""
        return self.decide_batch([self.encode(state, questions)])[0], None

    @torch.inference_mode()
    def reference(self, state, questions):
        """The unpacked reference: one causal pass per question, each option continued from a copy
        of the prompt's cache. A bidirectional readout has no causal cache to continue: its
        reference is the request alone in one unpacked, unbatched pass with dense masks. Eager
        even with `compile` (the compiled layers are switched back on after)."""
        if not self.compile:
            return self._reference(state, questions)
        compile_layers(self.model, False)
        try:
            return self._reference(state, questions)
        finally:
            compile_layers(self.model, True, mode=self.compile)

    def _reference(self, state, questions):
        parts = self._questions(state, questions)
        if self.bidirectional:
            packed, meta = self._pack(parts)
            pack, attn = self.pack, self.attn
            self.pack, self.attn = False, "sdpa"
            try:
                (scores,) = self._scores([packed])
            finally:
                self.pack, self.attn = pack, attn
            tokens = sum(len(prompt) for *_, prompt, _ in parts)
            return self._response(meta, scores, tokens), None
        scores, meta, counted = [], [], 0
        for name, qtype, keys, prompt, options in parts:
            out = self.model(
                input_ids=torch.tensor([prompt], device=self.device),
                use_cache=True,
                logits_to_keep=1,
            )
            cache, first = out.past_key_values, out.logits[0, -1].float().log_softmax(-1)
            for ids in options:
                total = first[ids[0]]
                if len(ids) > 1:
                    # From a copy: sliding-window caches can't be cropped back past the window.
                    step = self.model(
                        input_ids=torch.tensor([ids[:-1]], device=self.device),
                        past_key_values=copy.deepcopy(cache),
                        use_cache=True,
                    )
                    lp = step.logits[0].float().log_softmax(-1)
                    nxt = torch.tensor(ids[1:], device=self.device)
                    total = total + lp.gather(1, nxt[:, None]).sum()
                scores.append(total.cpu())
            meta.append(Question(name, qtype, keys, counted))
            counted += len(options)
        tokens = sum(len(prompt) for *_, prompt, _ in parts)
        return self._response(meta, torch.stack(scores), tokens), None

    def runtime(self):
        import transformers

        info = {"torch": torch.__version__, "transformers": transformers.__version__}
        if torch.cuda.is_available():
            info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
        return info

    def synchronize(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

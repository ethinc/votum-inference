"""The output-layer readout: the zero-shot engine's scoring, shared with readout training.

Each question is the kit's `transformers`-engine prompt (system line, state, question,
`key: description` options, chat template); each option is scored by the summed log-probability
of its key's tokens under the model's own output layer, probabilities the softmax over options.
Training optimises exactly what the benchmark reads.

- **Where a key starts another, keys end with the end of the reply** (`end_key = "auto"`, the
  default): each key's tokens, then the token that closes the model's turn (`<turn|>` for
  Gemma 4), so the score is that of the whole reply. The kit's readout stops at the key's last
  token, so a key that starts another one always scores at least as high: with digits tokenized
  one by one, `option_1` beats `option_12` whatever the model thinks, and of `option_0` …
  `option_150` only the first ten can win (BANKING77, CLINC150, POP909, API-Bank). Other
  questions are scored the kit's way: there the end token only adds a term no option needs, and
  one a model trained without it never learned (on yes/no questions, a bias to one side).
  `end_key = True` ends every key, `False` none.

- **One sequence per request.** The questions' prompts share the state; the shared prefix is
  encoded once, then each question's own tokens and its options follow, under a tree mask: a
  question sees the prefix and itself, an option sees its question and itself. Positions continue
  from where each prompt would, so every score is the one a plain causal pass would give.
- **An option's last token is never fed in,** only predicted: the reply's end, so a key costs its
  own tokens and no more.
- **Logits only where an option token is read,** not over the whole sequence, a chunk at a time
  (recomputed in the backward pass when training, so a chunk's logits are never kept).
- **Flex attention on GPU** (`attn="flex"`): the tree mask as a block mask, so blocks no query
  may see (other branches, keys past a sliding window) are never computed.
- **Packed passes** (`pack`, flex only): a pass's requests laid end to end in one sequence, not
  padded to the longest; each keeps its own positions and sees none of the others' tokens. Its
  block mask is built from 1-D fields (`packed_mask_mod`), never from a dense one.

Sliding-window layers (Gemma 4, so Nemotron 3.5 Bolt) get their own mask, the window counted in
positions rather than sequence indices, and a final logit softcap is applied as the model's own
head would.

**Linear-attention layers** (Qwen 3.5's Gated DeltaNet: 24 of Qwen3.5-4B's 32 layers) take no
mask: they read the same tree as segments, each branch's convolution and recurrent state forked
from its parent's (`nizpertus.linear_tree`), so their outputs too are a plain causal pass's over
each branch. The attention layers keep the tree mask.

**Thinking is off**: the chat template is rendered with `enable_thinking=False` (Qwen 3.5's
generation prompt then closes an empty think block, and the key is the reply's first token; a
template that doesn't think by default, Nemotron 3.5 Bolt's, renders the same either way).

**Bidirectional prompts** (`bidirectional = True`, a model trained so: `readout.json`'s
`bidirectional`): in the full-attention layers only, a request's prompt tokens also see the prompt
tokens after them that their branch may see. The shared state sees every question's prompt, a
question's prompt sees itself both ways; questions never see each other's tokens, and option
tokens stay causal and unseen by any prompt token, so no score reads an option it is not scoring.
Sliding-window layers keep the causal mask, and so do linear-attention layers, which read the
causal tree whatever the attention layers' mask is (a scan has no "later"): on Qwen3.5-4B the 8
attention layers of 32 read both ways, on Nemotron 3.5 Bolt E4B 7 of 42 (`Readout.both_ways`); a
model without a full-attention layer is refused. One sequence per request still, so a question's
answer can depend on the other questions of its request, through the state (as Perplexity's
v1.3 "isolated" layout); a request split question by question (`_by_question`) reads each one
alone.

The prompt is vendored from the kit (`decision_index.engines.transformers_engine`, suite 0.3) so
training needs no kit install; `tests/test_readout.py` checks it against the kit's.
"""

import bisect
import contextlib
import itertools
import json
import os
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

PREFIX, PAD = -1, -2  # `group` of shared-prefix and padding tokens
READ_ELEMENTS = 1 << 28  # fp32 logits read at once (1 GiB): 1,024 positions at a 262K vocabulary
FLEX = "nizpertus_flex"  # registered attention: flex for a block mask, SDPA for anything else
BLOCK = 128  # flex block size; sequences are padded to a multiple of it
# Tiles for heads over 256 wide (Gemma 4's full layers: 512) on GPUs with too little shared memory
# for the default ones (128 KiB): RTX-class GPUs (~99 KiB), not an H100 (~227 KiB).
# Also on GPUs whose default tiles crash on them (WIDE_TILES_CAPABILITIES).
# NIZPERTUS_FLEX_WIDE_TILES=1 uses them anyway.
WIDE_HEADS = {"BLOCK_M": 32, "BLOCK_N": 32, "num_stages": 1}
DEFAULT_TILES_SHARED_MEMORY = 128 * 1024
# B300 (sm_103), torch 2.14.1 / Triton 3.8: the default tiles of 512-wide heads fail with a
# misaligned address, these run and match SDPA (scripts/flex_check.py, 2026-11-09). 256-wide heads
# run with the default ones.
WIDE_TILES_CAPABILITIES = {(10, 3)}

# The kit's prompt, verbatim.
SYSTEM_PROMPT = (
    "You are a decision engine. Read the state, then answer the question by replying with "
    "exactly one option key from the list. Do not explain."
)


def text(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def render_prompt(state, question):
    lines = [
        "State:",
        text(state) if state not in ("", None, {}, []) else "(empty)",
        "",
        "Question:",
        text(question.get("instructions", "")),
        "",
        "Options:",
    ]
    criteria = (
        question["criteria"] if question["type"] == "choice" else {"false": "False", "true": "True"}
    )
    for key, description in criteria.items():
        lines.append(f"{key}: {key if description is None else text(description)}")
    lines += ["", "Reply with exactly one option key."]
    return "\n".join(lines)


PINNED = os.environ.get("NIZPERTUS_PINNED", "1") != "0"  # 0: plain copies to the GPU


def on_device(values, device, dtype=torch.long) -> torch.Tensor:
    """Host values (a list or array) as a tensor on `device`, without waiting for the GPU: a plain
    copy to CUDA syncs the stream, a pinned one copied asynchronously doesn't
    (`NIZPERTUS_PINNED=0` makes them plain). No `device`: left on the host (a pass prepared
    ahead, `Layout`)."""
    tensor = torch.as_tensor(values, dtype=dtype)
    if device is None:
        return tensor
    if torch.device(device).type != "cuda" or not PINNED:
        return tensor.to(device)
    return tensor.pin_memory().to(device, non_blocking=True)


def _stages():
    """`linear_tree.stages`: a pass's stages timed when on (`scripts/linear_tree_profile.py`),
    nothing otherwise. Imported late: `linear_tree` imports this module."""
    from nizpertus.linear_tree import stages

    return stages


class Refused(ValueError):
    """A request the kit's engine would refuse (the benchmark engine reports it unsupported)."""


def wide_head_tiles() -> dict | None:
    """`WIDE_HEADS` if this GPU's shared memory per block is short of the default tiles' need,
    or its default tiles crash (`WIDE_TILES_CAPABILITIES`), or `NIZPERTUS_FLEX_WIDE_TILES=1`;
    else None: the default tiles."""
    if os.environ.get("NIZPERTUS_FLEX_WIDE_TILES") == "1":
        return WIDE_HEADS
    if not torch.cuda.is_available():
        return None
    if torch.cuda.get_device_capability() in WIDE_TILES_CAPABILITIES:
        return WIDE_HEADS
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    optin = getattr(props, "shared_memory_per_block_optin", 0)
    return WIDE_HEADS if optin < DEFAULT_TILES_SHARED_MEMORY else None


def flex_tiles() -> dict[int, dict]:
    """Flex kernel options by head width from `NIZPERTUS_FLEX_TILES`, a JSON object such as
    `{"512": {"BLOCK_M": 32, "BLOCK_N": 32, "num_stages": 1}}` (`scripts/flex_check.py` finds
    options that run on a GPU where the default tiles crash). Widths it leaves out keep
    `wide_head_tiles`' choice."""
    raw = os.environ.get("NIZPERTUS_FLEX_TILES", "").strip()
    if not raw:
        return {}
    tiles = json.loads(raw)
    if not isinstance(tiles, dict) or not all(isinstance(v, dict) for v in tiles.values()):
        raise ValueError(f"NIZPERTUS_FLEX_TILES: expected {{width: {{option: value}}}}, got {raw}")
    return {int(width): options for width, options in tiles.items()}


def register_flex() -> None:
    """One attention name for both paths: flex attention when given a `BlockMask` (the packed
    path), SDPA with transformers' own masks otherwise (the unpacked reference)."""
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    # Dynamic shapes: batch size and length change with every batch. One compiled flex serves
    # every head width, mask (full, sliding), kernel options and grad mode, each a recompile:
    # past dynamo's default limit of 8 it would fall back, for good, to the unfused flex, which
    # materialises the whole score matrix (slow, and memory a pass can't spare).
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 128)
    flex = torch.compile(flex_attention, dynamic=True)
    wide, tiles = wide_head_tiles(), flex_tiles()

    def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
        if not isinstance(attention_mask, BlockMask):
            return sdpa_attention_forward(
                module, query, key, value, attention_mask, scaling=scaling, **kwargs
            )
        out = flex(
            query,
            key,
            value,
            block_mask=attention_mask,
            scale=scaling,
            enable_gqa=True,
            kernel_options=tiles.get(query.shape[-1], wide if query.shape[-1] > 256 else None),
        )
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register(FLEX, attention)
    AttentionMaskInterface.register(FLEX, sdpa_mask)


def _from_blocks(partial: torch.Tensor, full: torch.Tensor, mask_mod, n: int, block: int = BLOCK):
    """A flex `BlockMask` over [B, query blocks, key blocks] maps of partly and wholly allowed
    blocks: the others are skipped, wholly allowed ones run without evaluating `mask_mod`."""
    from torch.nn.attention.flex_attention import BlockMask

    def kv(x):  # [B, query blocks, key blocks] -> counts, and indices with the set blocks first
        count = x.sum(-1, dtype=torch.int32)[:, None]
        order = x.int().argsort(dim=-1, descending=True, stable=True).int()[:, None]
        return count, order

    return BlockMask.from_kv_blocks(
        *kv(partial), *kv(full), BLOCK_SIZE=block, mask_mod=mask_mod, seq_lengths=(n, n)
    )


def _block_mask(allowed: torch.Tensor):
    """A flex `BlockMask` from a dense [B, L, L] one, L a multiple of BLOCK."""
    b, n, _ = allowed.shape
    blocks = allowed.view(b, n // BLOCK, BLOCK, n // BLOCK, BLOCK)
    full = blocks.all(4).all(2)
    partial = blocks.any(4).any(2) & ~full
    return _from_blocks(partial, full, lambda b_, h, q, k: allowed[b_, q, k], n)


def prompt_both_ways(gq, gk, oq, ok):
    """Where a bidirectional prompt adds keys (`Readout.bidirectional`): both prompt tokens (no
    option token, no padding), and the query the shared prefix (it sees every question's prompt),
    or the key the prefix, or both of one question."""
    prompt = (oq == -1) & (ok == -1) & (gq != PAD) & (gk != PAD)
    return prompt & ((gq == PREFIX) | (gk == PREFIX) | (gq == gk))


def packed_mask_mod(
    row, group, option, position, window: int | None = None, bidirectional: bool = False
):
    """The mask of packs laid end to end (`lay_end_to_end`), as a flex `mask_mod` over the
    sequence's 1-D fields: `Readout._mask` within each row, no key of another row. With `window`,
    also no key `window` or more positions back, counted within the row. `bidirectional`: prompt
    tokens also see the later prompt tokens `prompt_both_ways` allows (full layers only: never
    with `window`)."""
    if bidirectional and window:
        raise ValueError("bidirectional prompts are for full-attention layers, not sliding ones")

    def mask_mod(b, h, q, k):
        gk, gq, ok, oq = group[k], group[q], option[k], option[q]
        branch = (gk == PREFIX) | ((gk == gq) & ((ok == -1) | (ok == oq)))
        seen = (k <= q) & branch
        if bidirectional:
            seen = seen | prompt_both_ways(gq, gk, oq, ok)
        allowed = (row[k] == row[q]) & seen
        return allowed & (position[k] > position[q] - window) if window else allowed

    return mask_mod


def packed_blocks(
    mask_mod,
    starts: list[int],
    n: int,
    device=None,
    block: int = BLOCK,
    chunk: int = 16,
    causal: bool = True,
):
    """[1, n / block, n / block] maps of the blocks `mask_mod` partly and wholly allows over a
    packed sequence of `n` tokens whose rows start at `starts`, without a dense [n, n] mask:
    `chunk` query blocks at a time, against the keys from their first row's start to their end (a
    query sees no other row's key, nor, if `causal`, a later one; else up to its row's end)."""
    nb = n // block
    partial = torch.zeros(1, nb, nb, dtype=torch.bool, device=device)
    full = torch.zeros_like(partial)
    for qb in range(0, nb, chunk):
        qe = min(qb + chunk, nb)
        kb = starts[bisect.bisect_right(starts, qb * block) - 1] // block
        ke = qe
        if not causal:  # to the end of the row of the chunk's last query (padding: the end)
            last = bisect.bisect_right(starts, qe * block - 1)
            ke = -(-starts[last] // block) if last < len(starts) else nb
            ke = max(min(ke, nb), qe)
        q = torch.arange(qb * block, qe * block, device=device)[:, None]
        k = torch.arange(kb * block, ke * block, device=device)[None, :]
        blocks = mask_mod(0, 0, q, k).view(qe - qb, block, ke - kb, block)
        full[0, qb:qe, kb:ke] = blocks.all(3).all(1)
        partial[0, qb:qe, kb:ke] = blocks.any(3).any(1)
    return partial & ~full, full


def lay_end_to_end(packs: list["Packed"], pad: int, block: int = BLOCK, length: int = 0):
    """The packs as one sequence padded to a multiple of `block`, and to at least `length` (a
    fixed shape): its fields as lists (`row` the pack's index; the padding a row of its own,
    group PAD, so it sees itself), and each row's start, the padding's last."""
    starts = list(itertools.accumulate((len(p.input_ids) for p in packs), initial=0))
    fill = -(-max(starts[-1], length) // block) * block - starts[-1]
    fields = {
        field: [x for p in packs for x in getattr(p, field)] + [value] * fill
        for field, value in (
            ("input_ids", pad),
            ("position_ids", 0),
            ("group", PAD),
            ("option", -1),
        )
    }
    fields["row"] = [i for i, p in enumerate(packs) for _ in p.input_ids] + [len(packs)] * fill
    return fields, starts


@dataclass(slots=True)
class Packed:
    """One request as a single sequence; `read_*` say which logits score which option."""

    input_ids: list[int]
    position_ids: list[int]
    group: list[int]  # question index, PREFIX for the shared prefix
    option: list[int]  # option index within its question, -1 for prompt tokens
    read_at: list[int]  # sequence position whose next-token logits are read
    read_token: list[int]  # the option token read there
    read_option: list[int]  # the option (counted over the request) it scores


@dataclass(slots=True)
class Question:
    name: str
    type: str
    keys: list[str]
    first: int  # index of its first option in the request's option scores


@dataclass(slots=True)
class Prepared:
    """A packed pass's host half (`Layout`): the packs laid end to end as host tensors, what the
    output layer reads, and the linear-attention layers' tree, none of it on the device yet."""

    input_ids: torch.Tensor  # [N]
    position: torch.Tensor  # [N] each token's position within its row
    row: torch.Tensor  # [N] the pack's index; the padding a row of its own
    group: torch.Tensor  # [N]
    option: torch.Tensor  # [N]
    starts: list[int]  # each row's first token, the padding's last
    at: torch.Tensor  # [R] the sequence position each read is at
    token: torch.Tensor  # [R] the option token read there
    index: torch.Tensor  # [R] the option (counted over the pass) each read scores
    sizes: list[int]  # each pack's options
    plan: object | None = None  # `linear_tree.TreeScan` on the host, if the model has such layers


@dataclass(frozen=True, slots=True)
class Layout:
    """What a packed pass's host half needs of the readout, and nothing of the model: a process
    that prepares passes ahead holds one (`readout_train._read`), the readout makes the same
    `Prepared` with it in line."""

    pad: int  # the padding's token
    length: int = 0  # the pass padded to at least this many tokens (`Readout.pack_to`)
    context: int | None = None  # `Readout.linear_context`
    closed: int | None = None  # `Readout.linear_closed`
    varlen: bool = False  # the linear layers' scan is fla's varlen kernel (`linear_tree.kernel`)

    def fields(self, packs: list["Packed"]) -> Prepared:
        """The packs laid end to end and their reads, without the tree."""
        fields, starts = lay_end_to_end(packs, self.pad, length=self.length)
        sizes = [p.read_option[-1] + 1 for p in packs]
        firsts = itertools.accumulate(sizes[:-1], initial=0)
        return Prepared(
            input_ids=on_device(fields["input_ids"], None),
            position=on_device(fields["position_ids"], None),
            row=on_device(fields["row"], None),
            group=on_device(fields["group"], None),
            option=on_device(fields["option"], None),
            starts=starts,
            at=on_device(
                [s + i for p, s in zip(packs, starts[:-1], strict=True) for i in p.read_at], None
            ),
            token=on_device([t for p in packs for t in p.read_token], None),
            index=on_device(
                [o + f for p, f in zip(packs, firsts, strict=True) for o in p.read_option], None
            ),
            sizes=sizes,
        )

    def tree(self, laid: Prepared):
        """The pass's tree for linear-attention layers, on the host (None: no such layers)."""
        if self.context is None:
            return None
        from nizpertus.linear_tree import tree_scan

        return tree_scan(
            laid.row.numpy(),
            laid.group.numpy(),
            laid.option.numpy(),
            self.context,
            None,
            varlen=self.varlen,
            closed=self.closed,
        )

    def __call__(self, packs: list["Packed"]) -> Prepared:
        laid = self.fields(packs)
        laid.plan = self.tree(laid)
        return laid


def starts_another(options: list[list[int]]) -> bool:
    """Whether some option's tokens start another's (or equal them): then the kit's readout,
    which stops at the key's last token, can never rank the longer one above the shorter."""
    ordered = sorted(map(tuple, options))
    # Sorted, a sequence that starts another sits right before one that does.
    return any(b[: len(a)] == a for a, b in itertools.pairwise(ordered))


def shared_length(prompts: list[list[int]]) -> int:
    """Tokens all prompts start with, leaving each at least one token of its own to read from."""
    shared = min(map(len, prompts)) - 1
    for prompt in prompts[1:]:
        shared = next((i for i in range(shared) if prompt[i] != prompts[0][i]), shared)
    return shared


def pack_layout(shared: list[int], owns: list[list[int]], options: list[list[list[int]]]):
    """The packed sequence from its parts: the shared prefix, each question's own tokens (its
    prompt after the prefix) and its options' tokens. Returns it and each question's first
    option index."""
    n = len(shared)
    p = Packed(
        input_ids=list(shared),
        position_ids=list(range(n)),
        group=[PREFIX] * n,
        option=[-1] * n,
        read_at=[],
        read_token=[],
        read_option=[],
    )
    firsts, counted = [], 0
    for g, (own, opts) in enumerate(zip(owns, options, strict=True)):
        prompt_len = n + len(own)
        p.input_ids += own
        p.position_ids += range(n, prompt_len)
        p.group += [g] * len(own)
        p.option += [-1] * len(own)
        last = len(p.input_ids) - 1
        firsts.append(counted)
        for o, ids in enumerate(opts):
            start = len(p.input_ids)
            fed = ids[:-1]  # the last token is only predicted
            p.input_ids += fed
            p.position_ids += range(prompt_len, prompt_len + len(fed))
            p.group += [g] * len(fed)
            p.option += [o] * len(fed)
            p.read_at += [last, *range(start, start + len(fed))]
            p.read_token += ids
            p.read_option += [counted] * len(ids)
            counted += 1
    return p, firsts


def packed_length(shared: int, owns: list[int], options: list[list[int]]) -> int:
    """`pack_layout`'s sequence length from the parts' lengths."""
    return shared + sum(owns) + sum(n - 1 for opts in options for n in opts)


def compile_layers(
    model, on: bool = True, backend: str = "inductor", mode: str | None = None
) -> None:
    """Each decoder layer compiled on its own (`on`), or back to eager; each (backend, mode)
    compiled once and kept, so switching per pass costs nothing. Gradient checkpointing stays
    outside the compiled region. One layer class serves several variants (sliding or full,
    KV-shared, with or without gradients, the adapter on or off, SDPA or flex masks): more than
    the default 8 recompiles. `mode="reduce-overhead"` (CUDA graphs) compiles for static shapes,
    otherwise dynamic ones: one compile a shape and variant, and unpacked graphs read passes of
    up to ~28 shapes (`batching.shaped_passes`), so the limits are well past that."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    dynamo = torch._dynamo.config
    dynamo.recompile_limit = max(dynamo.recompile_limit, 512)
    dynamo.accumulated_recompile_limit = max(dynamo.accumulated_recompile_limit, 4096)
    key = (backend, mode if mode != "default" else None)
    for layer in model.modules():
        if not isinstance(layer, GradientCheckpointingLayer):
            continue
        if not on:
            layer._compiled_call_impl = None
            continue
        compiled = layer.__dict__.setdefault("_nizpertus_compiled", {})
        if key not in compiled:
            options = {"mode": key[1]} if key[1] else {}
            compiled[key] = torch.compile(
                layer._call_impl, dynamic=key[1] != "reduce-overhead", backend=backend, **options
            )
        # What `nn.Module.__call__` runs when set (as `nn.Module.compile` does).
        layer._compiled_call_impl = compiled[key]


def scale_adapter(model, scale: float) -> int:
    """Set every LoRA layer's strength to `scale` times its trained one (1: as trained, 0: the
    base model), keeping the trained value aside so scales never compound. The number of LoRA
    layers changed; 0 for a model without an adapter."""
    from peft.tuners.lora import LoraLayer

    changed = 0
    for module in model.modules():
        if isinstance(module, LoraLayer):
            trained = getattr(module, "_trained_scaling", None)
            if trained is None:
                trained = module._trained_scaling = dict(module.scaling)
            for name, value in trained.items():
                module.scaling[name] = value * scale
            changed += 1
    return changed


class Readout:
    """Prompt encoding and option scoring over `self.tok` and `self.model`. A subclass sets
    `tok`, `model`, `device`, `dtype`, `attn`, `chat_template` and `max_tokens`, then calls
    `_read_config`; with flex attention, `pack` lays a pass's requests end to end, padded to at
    least `pack_to` tokens; unpacked, `pad_shape` (batch, length) pads a pass to exactly that
    shape (rows of padding past its own), one shape for CUDA graphs. `end_key` closes keys with
    the end of the reply: `"auto"` a question's keys when one starts another, `True` every key,
    `False` none."""

    pack = False
    pack_to = 0
    pad_shape: tuple[int, int] | None = None
    end_key: bool | str = "auto"
    # Prompts read both ways in the full-attention layers (module doc): `bidirectional`, below.
    _bidirectional = False
    # (full-attention layers, all layers) of the model, None before `_read_config`: the layers a
    # bidirectional prompt opens, and how many there are beside them.
    full_layers: tuple[int, int] | None = None
    # Linear-attention layers' convolution context (kernel - 1), None without such layers: they
    # read each pass's tree as `linear_tree.TreeScan`.
    linear_context: int | None = None
    # The longest question, with its options, those layers read in closed form from the prefix's
    # state, in tokens (`linear_tree`'s closed subtrees); None: `linear_tree.CLOSED_MAX` (0: off).
    linear_closed: int | None = None
    # The chat template's options: no thinking block to open before the key (module doc).
    TEMPLATE_OPTIONS = {"enable_thinking": False}

    @property
    def bidirectional(self) -> bool:
        return self._bidirectional

    @bidirectional.setter
    def bidirectional(self, value) -> None:
        if value and self.full_layers is not None and not self.full_layers[0]:
            raise ValueError(
                f"bidirectional prompts open the full-attention layers, and none of this model's "
                f"{self.full_layers[1]} is one: every answer would be the causal one"
            )
        self._bidirectional = bool(value)

    @property
    def both_ways(self) -> str | None:
        """What a bidirectional prompt opens, for a run's records: "8 of 32 layers (the
        full-attention ones)"; None when prompts are read causally."""
        if not self.bidirectional or self.full_layers is None:
            return None
        full, layers = self.full_layers
        only = " (the full-attention ones)" if full < layers else ""
        return f"{full} of {layers} layers{only}"

    @contextlib.contextmanager
    def causal(self):
        """The causal mask for a while, whatever `bidirectional` says: the base model's answers
        (the KL's targets, the untrained model's scores) are the causal ones it was trained for."""
        bidirectional, self._bidirectional = self._bidirectional, False
        try:
            yield
        finally:
            self._bidirectional = bidirectional

    def _read_config(self) -> None:
        text_config = self.model.config.get_text_config()
        # A custom 4D mask reaches every layer unchanged, so sliding layers need one of their own.
        self.window = (
            getattr(text_config, "sliding_window", None)
            if "sliding_attention" in (getattr(text_config, "layer_types", None) or ())
            else None
        )
        self.softcap = getattr(text_config, "final_logit_softcapping", None)
        self.position_limit = getattr(text_config, "max_position_embeddings", None)
        types = list(getattr(text_config, "layer_types", None) or ())
        layers = len(types) or text_config.num_hidden_layers  # no types: every layer is full
        self.full_layers = (types.count("full_attention") if types else layers, layers)
        self.bidirectional = self._bidirectional  # refused here if set before the model was read
        if "linear_attention" in types:
            from nizpertus import linear_tree

            found, expected = linear_tree.install(self.model), types.count("linear_attention")
            if found != expected:
                raise ValueError(
                    f"{expected} linear-attention layers, {found} Gated DeltaNet modules of the "
                    "layout linear_tree reads: the tree can't be read through the others"
                )
            self.linear_context = text_config.linear_conv_kernel_dim - 1

    # Encoding: the kit's prompt and option tokens, packed per request.

    def _prompt_ids(self, state, question) -> list[int]:
        body = render_prompt(state, question)
        if self.chat_template:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": body},
            ]
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **self.TEMPLATE_OPTIONS
            )
            return self.tok(prompt, add_special_tokens=False)["input_ids"]
        return self.tok(SYSTEM_PROMPT + "\n\n" + body + "\nAnswer:", add_special_tokens=True)[
            "input_ids"
        ]

    def reply_end(self) -> list[int]:
        """The token that ends a reply, after the key: with the chat template, the first one it
        puts after an assistant message (Gemma 4: `<turn|>`); without, a newline. Empty when
        `end_key` is off."""
        if not self.end_key:
            return []
        cached = getattr(self, "_reply_end", None)
        if cached is not None:
            return cached
        text = "\n"
        if self.chat_template:
            mark = "\x00KEY\x00"
            rendered = self.tok.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "?"},
                    {"role": "assistant", "content": mark},
                ],
                tokenize=False,
                **self.TEMPLATE_OPTIONS,
            )
            if mark not in rendered:
                raise ValueError("the chat template drops the assistant's reply")
            text = rendered.split(mark, 1)[1]
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if not self.chat_template:
            ids = ids[-1:]  # a SentencePiece "\n" may come as a space marker, then the newline
        if not ids:
            ids = [self.tok.eos_token_id] if self.tok.eos_token_id is not None else []
        if not ids:
            raise ValueError("no token ends a reply: set end_key = False")
        self._reply_end = ids[:1]
        return self._reply_end

    def _option_ids(self, keys) -> list[list[int]]:
        out = []
        for key in keys:
            ids = self.tok(("" if self.chat_template else " ") + key, add_special_tokens=False)
            if not ids["input_ids"]:
                raise Refused(f"option key {key!r} tokenizes to nothing")
            out.append(ids["input_ids"])
        if self.end_key == "auto" and not starts_another(out):
            return out
        end = self.reply_end()
        return [ids + end for ids in out]

    def _questions(self, state, questions):
        """Each question's prompt and option tokens, or `Refused` as the kit's engine would."""
        out = []
        for name, q in questions.items():
            if q["type"] not in ("choice", "noul"):
                raise Refused("Unsupported question type " + str(q["type"]))
            keys = list(q["criteria"]) if q["type"] == "choice" else ["false", "true"]
            prompt, options = self._prompt_ids(state, q), self._option_ids(keys)
            if self.max_tokens and len(prompt) + max(map(len, options)) > self.max_tokens:
                raise Refused(
                    f"prompt of {len(prompt)} tokens plus option exceeds the "
                    f"{self.max_tokens}-token context limit"
                )
            out.append((name, q["type"], keys, prompt, options))
        return out

    @staticmethod
    def _pack(parts) -> tuple[Packed, list[Question]]:
        prompts = [prompt for *_, prompt, _ in parts]
        shared = shared_length(prompts)
        packed, firsts = pack_layout(
            prompts[0][:shared],
            [prompt[shared:] for prompt in prompts],
            [options for *_, options in parts],
        )
        meta = [
            Question(name, qtype, keys, first)
            for (name, qtype, keys, _, _), first in zip(parts, firsts, strict=True)
        ]
        return packed, meta

    # Scoring.

    def _mask(self, group, option, position) -> torch.Tensor | dict:
        """[B, 1, L, L]: causal, and a key outside the prefix only on the query's own branch.
        Padding has its own group, so a padded query still sees itself (no all-masked row).
        With sliding layers, a mapping by layer type: those also drop keys `window` or more
        positions back (a branch's keys are contiguous in position, as in a plain causal pass).
        `bidirectional`: the full layers' mask also has `prompt_both_ways`' keys. With flex
        attention, block masks."""
        n = group.shape[1]
        idx = torch.arange(n, device=group.device)
        gq, gk = group[:, :, None], group[:, None, :]
        oq, ok = option[:, :, None], option[:, None, :]
        allowed = (gk == PREFIX) | ((gk == gq) & ((ok == -1) | (ok == oq)))
        allowed &= idx[None, None, :] <= idx[None, :, None]
        full = allowed | prompt_both_ways(gq, gk, oq, ok) if self.bidirectional else allowed
        if not self.window:
            return self._mask_values(full)
        # Compared, not subtracted: no [B, L, L] int64 difference.
        near = position[:, None, :] > position[:, :, None] - self.window
        return {
            "full_attention": self._mask_values(full),
            "sliding_attention": self._mask_values(allowed & near),
        }

    def _mask_values(self, allowed: torch.Tensor):
        if self.attn == "flex":
            return _block_mask(allowed)
        allowed = allowed[:, None]
        if self.attn == "eager":
            return torch.zeros(allowed.shape, dtype=self.dtype, device=allowed.device).masked_fill(
                ~allowed, torch.finfo(self.dtype).min
            )
        return allowed

    def _packed_mask(self, row, group, option, position, starts: list[int]):
        """`_mask` for packs laid end to end, as block masks built from 1-D fields."""
        n = len(row)

        def block_mask(window=None, bidirectional=False):
            mask_mod = packed_mask_mod(row, group, option, position, window, bidirectional)
            blocks = packed_blocks(mask_mod, starts, n, row.device, causal=not bidirectional)
            return _from_blocks(*blocks, mask_mod, n)

        full = block_mask(bidirectional=self.bidirectional)
        if not self.window:
            return full
        return {"full_attention": full, "sliding_attention": block_mask(self.window)}

    def _with_tree(self, mask, request, group, option):
        """The attention layers' `mask`, and for linear-attention layers (if the model has any)
        the pass's tree (`linear_tree.TreeScan`) from its tokens' host fields, by layer type."""
        if self.linear_context is None:
            return mask
        from nizpertus.linear_tree import tree_scan

        with _stages()("plan"):
            plan = tree_scan(
                request,
                group,
                option,
                self.linear_context,
                self.device,
                closed=self.linear_closed,
            )
        masks = mask if isinstance(mask, dict) else {"full_attention": mask}
        return {**masks, "linear_attention": plan}

    @property
    def layout(self) -> Layout:
        """A packed pass's host half, as this readout is set now."""
        from nizpertus.linear_tree import kernel

        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        return Layout(
            pad=pad,
            length=self.pack_to,
            context=self.linear_context,
            closed=self.linear_closed,
            varlen=self.linear_context is not None and kernel(self.device) == "fla",
        )

    def _hidden(self, packs: "list[Packed] | Prepared"):
        """The last hidden states of one forward pass over the packs, and the (row, position)
        each read is at: padded to the longest as a [B, L] batch, or (`pack`) laid end to end as
        one [1, N] sequence, each row keeping its own positions. A packed pass may come prepared
        (`Prepared`, of `layout`)."""
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        if self.pack:
            if self.attn != "flex":
                raise ValueError("packed passes need flex attention")
            stages = _stages()
            layout = self.layout
            with stages("layout"):  # on the host: the copies to the GPU aren't waited for
                laid = packs if isinstance(packs, Prepared) else layout.fields(packs)
                row, group, option, position, at = (
                    on_device(x, self.device)
                    for x in (laid.row, laid.group, laid.option, laid.position, laid.at)
                )
                input_ids = on_device(laid.input_ids, self.device)[None]
            with stages("block mask", self.device):
                mask = self._packed_mask(row, group, option, position, laid.starts)
            if layout.context is not None:
                with stages("plan"):
                    plan = laid.plan if laid.plan is not None else layout.tree(laid)
                    masks = mask if isinstance(mask, dict) else {"full_attention": mask}
                    mask = {**masks, "linear_attention": plan.to(self.device)}
            hidden = self.model.base_model(
                input_ids=input_ids,
                position_ids=position[None],
                attention_mask=mask,
                use_cache=False,
            ).last_hidden_state
            return hidden, torch.zeros_like(at), at

        n, batch = max(len(p.input_ids) for p in packs), len(packs)
        if self.attn == "flex":
            n = -(-n // BLOCK) * BLOCK
        if self.pad_shape is not None:
            if self.pad_shape[0] < batch or self.pad_shape[1] < n:
                raise ValueError(f"a pass of {batch} x {n} padded to {self.pad_shape}")
            batch, n = self.pad_shape

        def padded(field, fill):  # rows past the packs' own are all padding
            rows = [getattr(p, field) + [fill] * (n - len(p.input_ids)) for p in packs]
            return rows + [[fill] * n for _ in range(batch - len(packs))]

        host = {"group": padded("group", PAD), "option": padded("option", -1)}
        group, option = (on_device(host[f], self.device) for f in ("group", "option"))
        position = on_device(padded("position_ids", 0), self.device)
        mask = self._mask(group, option, position)
        if self.linear_context is not None:  # each batch row a request of its own
            request = [i for i in range(batch) for _ in range(n)]
            mask = self._with_tree(mask, request, host["group"], host["option"])
        hidden = self.model.base_model(
            input_ids=on_device(padded("input_ids", pad), self.device),
            position_ids=position,
            attention_mask=mask,
            use_cache=False,
        ).last_hidden_state
        rows = on_device([i for i, p in enumerate(packs) for _ in p.read_at], self.device)
        at = on_device([i for p in packs for i in p.read_at], self.device)
        return hidden, rows, at

    def _option_scores(self, packs: "list[Packed] | Prepared") -> list[torch.Tensor]:
        """Each pack's option scores (summed key log-probabilities) on the device, from one
        forward pass; differentiable when gradients are on."""
        hidden, rows, at = self._hidden(packs)
        with _stages()("output layer", self.device):
            if isinstance(packs, Prepared):
                token, index, sizes = packs.token, packs.index, packs.sizes
            else:
                token = [t for p in packs for t in p.read_token]
                sizes = [p.read_option[-1] + 1 for p in packs]
                firsts = itertools.accumulate(sizes[:-1], initial=0)
                index = [
                    o + first for p, first in zip(packs, firsts, strict=True) for o in p.read_option
                ]
            token = on_device(token, self.device)
            hidden = hidden[rows, at]
            head = self.model.get_output_embeddings()
            step = max(1, READ_ELEMENTS // head.out_features)
            chunks = []
            for i in range(0, len(token), step):
                h, t = hidden[i : i + step], token[i : i + step]
                if torch.is_grad_enabled():  # recomputed in backward: no chunk's logits are kept
                    chunks.append(checkpoint(self._log_probs, head, h, t, use_reentrant=False))
                else:
                    chunks.append(self._log_probs(head, h, t))
            read = torch.cat(chunks)
            scores = read.new_zeros(sum(sizes)).index_add(0, on_device(index, self.device), read)
            return list(scores.split(sizes))

    @torch.inference_mode()
    def _scores(self, packs: list[Packed]) -> list[torch.Tensor]:
        """`_option_scores` without gradients, on the CPU (one copy)."""
        scores = self._option_scores(packs)
        return list(torch.cat(scores).cpu().split([len(s) for s in scores]))

    def _log_probs(self, head, hidden, token) -> torch.Tensor:
        """Log-probability of each `token` under `head`, softcapped as the model's own head is."""
        logits = head(hidden).float()
        if self.softcap:
            if torch.is_grad_enabled():
                logits = (logits / self.softcap).tanh() * self.softcap
            else:
                logits.div_(self.softcap).tanh_().mul_(self.softcap)
        return logits.gather(1, token[:, None])[:, 0] - logits.logsumexp(-1)

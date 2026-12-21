"""The shared-prefix tree through Gated DeltaNet layers (Qwen 3.5's linear attention).

A request is one packed sequence (`readout.pack_layout`): the shared prefix, then each question's
own tokens, each followed by its options' tokens. Attention layers read it under a tree mask. A
linear-attention layer has no mask to read: it is a short causal convolution, then a recurrent scan
over the sequence, so a question laid after another would read that other question's tokens, and an
option the options before it. Here such a layer reads the tree branch by branch instead:

- **Segments.** A segment is one branch's run of tokens: the prefix, a question's own tokens, an
  option's. Its parent is the branch it continues: a question's is the prefix, an option's its
  question (the prefix when a question has no tokens of its own).
- **Convolution.** A segment's tokens are convolved after the last `kernel - 1` tokens of the path
  before it (its parent's, reaching into the grandparent's when the parent is shorter), zeros at the
  root, exactly what a plain causal pass over the path would convolve. All segments at once: each
  laid after its own context, so no window crosses into another segment.
- **Scan.** Depth by depth: roots from a zero state, every other segment from its parent's final
  state (the state forked, never re-read). With flash-linear-attention (`fla`: installed, else the
  copy unsloth_zoo vendors, already a dependency) on CUDA, one varlen kernel per depth
  (`cu_seqlens`, an initial state per segment, and its gradient in training);
  elsewhere transformers' torch reference over the depth's segments padded to the longest (padding
  with beta 0 and no decay, so a segment's final state is its last token's).
- **Leaves.** A segment no other continues and of at most `LEAF_MAX` tokens (an option's) is never
  scanned: its outputs are its parent's state read through its few tokens in closed form
  (`_leaves`).
  Each parent's state is multiplied once by all its leaves' queries and keys, and the tokens within
  a leaf are a small triangular solve. A scan would copy the parent's state (32 heads x 128 x 128
  in fp32: 2 MB) for every option, run a 64-token chunk for its one or two tokens and write a final
  state no one reads: per layer, gigabytes for a pass of thousands of options.
- **Closed subtrees** (`CLOSED_MAX` > 0, off by default: `NIZPERTUS_GDN_CLOSED`, the base sweep's
  `:closedN`). A question of a prefix whose own tokens and options' are at most `CLOSED_MAX`
  together is not scanned either: it and its options are one unit, read from the prefix's state
  in the same closed form, the triangular system's "seen" matrix the tree mask within the unit (a
  token sees the question's tokens before it and its own option's). No state is forked for such a
  question (2 MB a question and layer, and the scan's own states); longer questions are scanned
  as before, their options leaves.

So every token's output is the one a plain causal pass over its own path (prefix, question,
option) gives, as in the attention layers; scores are the shared-prefix readout's in every layer.
Padding (group PAD) is left out, its output zero. Packed passes (several requests end to end) are
the same: a request's segments never reach another's.

`install` makes each Gated DeltaNet module take a `TreeScan` where its attention mask goes (the
decoder hands every layer `attention_mask[layer_type]`, so the readout passes
`{"full_attention": mask, "linear_attention": plan}`); any other mask runs the module's own forward
(the engine's cached reference, generation). The tree path is never compiled (`torch.compiler
.disable`): a compiled decoder layer breaks its graph around it.

On CUDA, the convolution and the gated norm are each one compiled kernel (`fused`: the same sums,
the convolution's in fp32), not the module's chains of eager ones, and the scan's queries and keys
are normalised here (`_unit`), not by fla's kernel. Both forward and backward compile for training.

`stages` times a pass's stages when on (`NIZPERTUS_GDN_PROFILE=1`,
`scripts/linear_tree_profile.py`): synchronised around each, so only for measuring. The readout
times its own with it (`readout.Readout`: the packed layout, the block mask, the output layer).
"""

import contextlib
import functools
import importlib.util
import logging
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from nizpertus.readout import PAD, PREFIX, on_device

log = logging.getLogger("nizpertus.linear_tree")

# The modules `install` takes: Qwen 3.5's Gated DeltaNet layout (separate qkv, z, b, a projections).
PARTS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d", "A_log", "dt_bias")
# NIZPERTUS_GDN=torch: the torch reference even where fla runs (a check of the kernel).
KERNEL_ENV = "NIZPERTUS_GDN"
VENDORED_NAME = "unsloth_zoo._vendored.fla"
FLA_CHUNK = 64  # fla's chunk length (its default), which its chunk indices are made for
# Leaves (segments no other continues) of at most this many tokens are read in closed form
# (`_leaves`), padded to the pass's longest: options' tokens (keys, at most a few), not longer ones.
LEAF_MAX = 8
# A question (of a prefix) whose own tokens and options' are at most this many together is read in
# closed form with them, from the prefix's state (module doc). 0: off, every question scanned.
CLOSED_ENV = "NIZPERTUS_GDN_CLOSED"
CLOSED_MAX = int(os.environ.get(CLOSED_ENV, "").strip() or 0)
# Closed-form work at once, so a pass of many or long units stays within memory: tokens whose
# parents' states are read together (padded by parent; x heads x key dim in fp32, 64 MiB a
# tensor on Qwen3.5-4B), and units x tokens squared solved together (x heads: 256 MiB a tensor).
READ_TOKENS = 1 << 14
SOLVE_ELEMENTS = 1 << 21
PROFILE_ENV = "NIZPERTUS_GDN_PROFILE"
# The convolution, gated norm, L2 norm and closed-form solver each as a compiled kernel (`fused`)
# on CUDA (inference and training). NIZPERTUS_GDN_FUSED=0: the module's own eager ones.
FUSED_ENV = "NIZPERTUS_GDN_FUSED"


class Stages:
    """Seconds by stage of a pass, summed over layers and passes, when `on`: the GPU is
    synchronised before and after each stage given its device (so the times are the stages' own
    and the pass is slower than an untimed one); without one, the host's time alone."""

    def __init__(self) -> None:
        self.on = os.environ.get(PROFILE_ENV, "").strip() not in ("", "0")
        self.seconds: dict[str, float] = {}

    def reset(self) -> None:
        self.seconds = {}

    @contextlib.contextmanager
    def __call__(self, name: str, device=None):
        if not self.on:
            yield
            return
        cuda = device is not None and torch.device(device).type == "cuda"
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                torch.cuda.synchronize()
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start


stages = Stages()


def fla_chunk():
    """flash-linear-attention's chunked gated delta rule, or None: `NIZPERTUS_GDN=torch`, or no
    fla to load (`fla_source`)."""
    if os.environ.get(KERNEL_ENV, "").lower() == "torch":
        return None
    return _fla()[0]


def fla_source() -> str | None:
    """Where the kernel comes from: `fla <version>` installed, `fla <version> (unsloth_zoo's
    vendored copy)`, or None."""
    return _fla()[1]


def _vendored_fla() -> str | None:
    """unsloth_zoo's vendored fla (its `_vendored` directory, which holds a top-level `fla`
    package of the gated delta rule's kernels), found without importing unsloth_zoo, whose import
    needs Unsloth's, which patches transformers."""
    spec = importlib.util.find_spec("unsloth_zoo")
    for root in (spec.submodule_search_locations or []) if spec else []:
        vendored = os.path.join(root, "_vendored")
        if os.path.isfile(os.path.join(vendored, "fla", "__init__.py")):
            return vendored
    return None


@functools.cache
def _fla():
    """An installed fla, else unsloth_zoo's vendored one (put on the path as `fla`, as Unsloth
    itself does), else none."""
    vendored = None
    if importlib.util.find_spec("fla") is None:
        vendored = _vendored_fla()
        if vendored is None:
            return None, None
        sys.path.append(vendored)
    try:
        import fla

        if vendored is not None:
            # The copy reads its version as `unsloth_zoo._vendored.fla.__version__`: the same
            # module under that name, so unsloth_zoo's import (which needs Unsloth's) never runs.
            sys.modules.setdefault(VENDORED_NAME, fla)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except Exception as e:  # a kernel package that doesn't import here: the torch scan
        log.warning("flash-linear-attention doesn't load (%r): the torch scan instead", e)
        return None, None
    version = f"fla {getattr(fla, '__version__', '?')}"
    origin = os.path.dirname(os.path.dirname(fla.__file__))
    if vendored is not None or origin.endswith("_vendored"):
        version += " (unsloth_zoo's vendored copy)"
    return chunk_gated_delta_rule, version


@functools.cache
def torch_chunk():
    """transformers' torch reference of the chunked gated delta rule, unwrapped from the kernel
    lookup that would hand a padded batch to a kernel found installed."""
    from transformers.models.qwen3_5 import modeling_qwen3_5

    fn = modeling_qwen3_5.torch_chunk_gated_delta_rule
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def kernel(device) -> str:
    """Which scan a pass on `device` runs: `fla` (varlen, CUDA) or `torch` (padded)."""
    return "fla" if fla_chunk() is not None and torch.device(device).type == "cuda" else "torch"


@dataclass(slots=True)
class Read:
    """Parents whose states are read together by their closed-form tokens (`_leaves`)."""

    parents: torch.Tensor | None  # [P] among the previous depth's scanned; None: all, in order
    by_parent: torch.Tensor  # [P, most] positions in `Leaves.tokens` by parent, T for padding


@dataclass(slots=True)
class Solve:
    """Closed-form units solved together: of similar lengths, padded to the longest."""

    segments: torch.Tensor  # [U, longest] positions in `Leaves.tokens` by unit, T for padding
    # [U, longest] 0 for the unit's first branch (a question's own tokens, a leaf's), then a
    # number per option; None: every unit one branch (leaves only)
    branch: torch.Tensor | None


@dataclass(slots=True)
class Leaves:
    """The closed-form units at one depth (`_leaves`): short leaves, and closed subtrees (a
    question and its options), at their first branch's depth."""

    tokens: torch.Tensor  # [T] flat token indices
    conv: torch.Tensor  # [T] their positions in the convolution's output
    reads: list[Read]
    in_parents: torch.Tensor  # [T] each token's flat position in the reads' rows end to end
    solves: list[Solve]
    in_segments: torch.Tensor  # [T] each token's flat position in the solves' rows end to end


@dataclass(slots=True)
class Depth:
    """The segments at one depth of the tree: those scanned, then `leaves`."""

    tokens: torch.Tensor  # [T] flat token indices, scanned segments end to end
    conv: torch.Tensor  # [T] the same tokens' positions in the convolution's output
    cu_seqlens: torch.Tensor  # [S + 1] segment bounds within `tokens`
    parent: torch.Tensor | None  # [S] each segment's parent among the previous depth's; None at 0
    padded: torch.Tensor | None  # [S, longest] positions in `tokens`, T for padding (torch path)
    bounds: torch.Tensor | None = None  # `cu_seqlens` on the CPU (fla's varlen kernel, no sync)
    chunks: torch.Tensor | None = None  # fla's chunk indices, made once for every layer
    leaves: Leaves | None = None
    # Each segment continues the previous depth's segment of its own index: their final states
    # are its initial ones as they are, not gathered (a copy of every state).
    same: bool = False


@dataclass(slots=True)
class TreeScan:
    """One pass's tree for the linear-attention layers (`tree_scan`): the same for every layer."""

    tokens: int  # flat tokens of the pass (batch x length)
    conv_index: torch.Tensor  # [E] flat token at each position of the convolution's input
    conv_zero: torch.Tensor  # the positions of it that are zeros (before a root), not a token
    depths: list[Depth]
    varlen: bool  # fla's varlen kernel, else the padded torch reference

    def to(self, device) -> "TreeScan":
        """The tree with its tensors on `device` (pinned copies, not waited for): one made on the
        host (`tree_scan` without a device), by a process preparing passes ahead."""
        return _moved(self, device)


def _moved(x, device):
    """`x` with every tensor in it on `device`, but `Depth.bounds`, which fla reads on the host."""
    if isinstance(x, torch.Tensor):
        return on_device(x, device, x.dtype)
    if isinstance(x, list):
        return [_moved(item, device) for item in x]
    if isinstance(x, Read | Solve | Leaves | Depth | TreeScan):
        return type(x)(
            **{
                name: getattr(x, name) if name == "bounds" else _moved(getattr(x, name), device)
                for name in x.__slots__
            }
        )
    return x


def _branches(r, g, o, starts, lengths, context: int, n: int):
    """Each segment's parent (-1: a root), depth and convolution context (the last `context`
    tokens of the path before it, `n` where the path is shorter: zeros), from the segments'
    request, group and option, first token and length, in sequence order."""
    segments = len(r)
    index = np.arange(segments)
    context_of = np.full((segments, context), n, np.int64)
    if not segments:
        return index, index, context_of
    g2, o2 = g + 1, o + 1  # the prefix's group and "no option": 0
    wide_g, wide_o = int(g2.max()) + 1, int(o2.max()) + 1
    code = (r * wide_g + g2) * wide_o + o2
    order = np.argsort(code, kind="stable")
    ordered = code[order]
    if (np.diff(ordered) == 0).any():
        raise ValueError("a branch's tokens are not contiguous: not a pack_layout sequence")

    def find(wanted):  # the segment of each code, -1 if none
        at = np.minimum(np.searchsorted(ordered, wanted), segments - 1)
        return np.where(ordered[at] == wanted, order[at], -1)

    prefix = find(r * wide_g * wide_o)
    question = find((r * wide_g + g2) * wide_o)
    parent = np.where(g == PREFIX, -1, np.where((o == -1) | (question < 0), prefix, question))
    if (parent >= index).any():
        raise ValueError("a branch comes before the one it continues")
    has = parent >= 0
    depth = has.astype(np.int64)
    depth = np.where(has, depth[parent] + 1, 0)  # prefix, question, option: at most 2

    if context:
        col = np.arange(context)
        own = (starts + lengths - context)[:, None] + col  # a segment's last tokens, to the right
        fed = np.minimum(lengths, context)[:, None]  # how many of them are its own
        tails = np.full((segments, context), n, np.int64)  # each path's last `context` tokens
        for d in range(int(depth.max()) + 1):
            at = np.flatnonzero(depth == d)
            before = np.where(has[at, None], tails[parent[at]], n)
            context_of[at] = before
            take = np.where(col + fed[at] < context, col + fed[at], context + col)
            tails[at] = np.take_along_axis(np.concatenate([before, own[at]], 1), take, 1)
    return parent, depth, context_of


def tree_scan(
    request,
    group,
    option,
    context: int,
    device,
    varlen: bool | None = None,
    closed: int | None = None,
) -> TreeScan:
    """The tree of a pass from its tokens' flat fields (batch rows one after the other):
    `request` tells requests apart (a packed pass's `row`, a padded batch's row index), `group`
    and `option` are `readout.Packed`'s. `context`: the convolution's kernel minus one. `device`:
    None leaves the tree on the host (`TreeScan.to` moves it; `varlen` given then). `varlen`:
    fla's kernel (default: where it runs). `closed`: the longest closed subtree, in tokens
    (default: `CLOSED_MAX`; 0: none)."""
    closed_max = CLOSED_MAX if closed is None else closed
    request = np.asarray(request, np.int64).reshape(-1)
    group = np.asarray(group, np.int64).reshape(-1)
    option = np.asarray(option, np.int64).reshape(-1)
    n = len(group)
    if varlen is None:
        varlen = kernel(device) == "fla"
    idx = np.flatnonzero(group != PAD)  # every real token, in order
    r, g, o = request[idx], group[idx], option[idx]
    new = np.ones(len(idx), bool)
    new[1:] = (np.diff(idx) != 1) | (np.diff(r) != 0) | (np.diff(g) != 0) | (np.diff(o) != 0)
    first = np.flatnonzero(new)  # each segment's first token, among idx
    lengths = np.diff(np.append(first, len(idx)))
    segments = len(first)
    parent, depth, context_of = _branches(
        r[first], g[first], o[first], idx[first], lengths, context, n
    )

    # The convolution's input: each segment's context, then its tokens.
    of_token = np.repeat(np.arange(segments), lengths)
    conv_at = np.arange(len(idx)) + (of_token + 1) * context  # tokens' positions in it
    source = np.empty(len(idx) + segments * context, np.int64)
    source[conv_at] = idx
    if context:
        ctx_at = (first + np.arange(segments) * context)[:, None] + np.arange(context)
        source[ctx_at.reshape(-1)] = context_of.reshape(-1)
    zero = np.flatnonzero(source == n)
    source[zero] = 0  # any token: zeroed once gathered (`tree_mix`)

    # Closed-form units, by their first branch (-1: a scanned segment): short leaves, and with
    # `CLOSED_MAX` a prefix's short question with all of its options.
    has = parent >= 0
    children = np.bincount(parent[has], minlength=segments)
    leaf = (children == 0) & (depth > 0) & (lengths <= LEAF_MAX)
    unit = np.where(leaf, np.arange(segments), -1)
    if closed_max > 0 and segments:
        below = np.bincount(parent[has], weights=lengths[has], minlength=segments).astype(np.int64)
        root = (o[first] == -1) & (g[first] != PREFIX) & has & (lengths + below <= closed_max)
        unit = np.where(root, np.arange(segments), unit)
        unit = np.where(has & root[parent], parent, unit)
    closed = unit >= 0
    unit_depth = np.where(closed, depth[unit], -1)  # a unit is read at its first branch's depth
    branch = np.where(closed, np.arange(segments) - unit, 0)  # 0, then a number per option

    depths = []
    rank = np.zeros(segments, np.int64)  # a segment's index among its depth's scanned ones
    scanned = 0  # the previous depth's scanned segments
    for d in range(int(depth.max()) + 1 if segments else 0):
        chosen = np.flatnonzero((depth == d) & ~closed)
        rank[chosen] = np.arange(len(chosen))
        at = (depth[of_token] == d) & ~closed[of_token]
        lens = lengths[chosen]
        bounds = np.concatenate([[0], np.cumsum(lens)])
        padded = None
        if not varlen and len(chosen):
            col = np.arange(int(lens.max()))
            padded = np.where(col < lens[:, None], bounds[:-1, None] + col, int(bounds[-1]))
            padded = on_device(padded, device)
        above = rank[parent[chosen]] if d else None
        units = np.flatnonzero(unit_depth[of_token] == d)  # the units' tokens, among idx
        depths.append(
            Depth(
                tokens=on_device(idx[at], device),
                conv=on_device(conv_at[at], device),
                cu_seqlens=on_device(bounds, device),
                parent=on_device(above, device) if d else None,
                padded=padded,
                bounds=torch.as_tensor(bounds, dtype=torch.long) if varlen else None,
                leaves=_leaf_plan(
                    units,
                    unit[of_token[units]],
                    branch[of_token[units]],
                    parent,
                    rank,
                    scanned,
                    idx,
                    conv_at,
                    device,
                )
                if len(units)
                else None,
                same=bool(d and len(chosen) == scanned and (above == np.arange(len(chosen))).all()),
            )
        )
        scanned = len(chosen) or scanned  # a depth without scanned segments keeps the states
    return TreeScan(
        tokens=n,
        conv_index=on_device(source, device),
        conv_zero=on_device(zero, device),
        depths=depths,
        varlen=varlen,
    )


def _groups(sizes, cost, budget: int) -> list:
    """The items of `sizes` in groups padded to their largest within `budget` (`cost` of a size,
    times the group's items): all of them in order if that fits, else by size (within a factor
    of two), each size's in chunks."""
    if len(sizes) * cost(int(sizes.max())) <= budget:
        return [np.arange(len(sizes))]
    groups = []
    bits = np.floor(np.log2(sizes)).astype(np.int64)
    for b in np.unique(bits):
        chosen = np.flatnonzero(bits == b)
        step = max(1, budget // cost(int(sizes[chosen].max())))
        groups += [chosen[i : i + step] for i in range(0, len(chosen), step)]
    return groups


def _rows(of, at, sizes, cost, budget: int, n: int):
    """Tokens laid in padded rows, group by group (`_groups` of the rows' `sizes`): each token's
    row `of` and place `at` in it. Each group's row ids and [rows, longest] token positions (`n`
    for padding), and each token's flat position in the groups' rows end to end."""
    flat, offset, out = np.empty(n, np.int64), 0, []
    for chosen in _groups(sizes, cost, budget):
        local = np.full(len(sizes), -1, np.int64)
        local[chosen] = np.arange(len(chosen))
        tokens = np.flatnonzero(local[of] >= 0)
        row, longest = local[of[tokens]], int(sizes[chosen].max())
        table = np.full((len(chosen), longest), n, np.int64)
        table[row, at[tokens]] = tokens
        flat[tokens] = offset + row * longest + at[tokens]
        offset += len(chosen) * longest
        out.append((chosen, table, tokens, row))
    return out, flat


def _leaf_plan(at, unit_of, branch_of, parent, rank, scanned: int, idx, conv_at, device) -> Leaves:
    """`Leaves` of one depth: `at` its units' tokens (among idx, in order), `unit_of` and
    `branch_of` each one's unit (its first branch's segment) and branch in it, `scanned` the
    previous depth's scanned segments; the rest `tree_scan`'s arrays."""
    n = len(at)

    def places(of, count):  # each token's index among those of its `of`, in order
        order = np.argsort(of, kind="stable")
        place = np.empty(n, np.int64)
        place[order] = np.arange(n) - np.repeat(np.cumsum(count) - count, count)
        return place

    firsts, unit = np.unique(unit_of, return_inverse=True)
    size = np.bincount(unit, minlength=len(firsts))
    position = places(unit, size)
    solves = []
    groups, in_segments = _rows(unit, position, size, lambda m: m * m, SOLVE_ELEMENTS, n)
    for _, table, tokens, row in groups:
        branches = None
        if branch_of[tokens].any():
            branches = np.zeros(table.shape, np.int64)
            branches[row, position[tokens]] = branch_of[tokens]
            branches = on_device(branches, device)
        solves.append(Solve(segments=on_device(table, device), branch=branches))

    owners, owner = np.unique(parent[firsts], return_inverse=True)
    owner = owner[unit]  # each token's parent, among `owners`
    count = np.bincount(owner, minlength=len(owners))
    reads = []
    groups, in_parents = _rows(owner, places(owner, count), count, lambda m: m, READ_TOKENS, n)
    for chosen, table, _, _ in groups:
        parents = rank[owners[chosen]]
        whole = len(parents) == scanned and (parents == np.arange(scanned)).all()
        reads.append(
            Read(
                parents=None if whole else on_device(parents, device),
                by_parent=on_device(table, device),
            )
        )
    return Leaves(
        tokens=on_device(idx[at], device),
        conv=on_device(conv_at[at], device),
        reads=reads,
        in_parents=on_device(in_parents, device),
        solves=solves,
        in_segments=on_device(in_segments, device),
    )


def _leaves(q, k, v, g, beta, states, plan: Leaves):
    """`_leaves_fp32` with autocast off: under a caller's bf16 autocast its matrix products (and
    a closed subtree's summed log decays, which grow with its length) would be bf16 ones,
    whatever their inputs' dtype."""
    with torch.autocast(q.device.type, enabled=False):
        return _leaves_fp32(q, k, v, g, beta, states, plan)


class _UniqueSelect(torch.autograd.Function):
    """`x.index_select(0, index)` when `index` has no duplicates: backward writes directly with
    `index_copy_` instead of PyTorch's atomic `indexing_backward_kernel`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(index)
        ctx.n = x.shape[0]
        return x.index_select(0, index)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (index,) = ctx.saved_tensors
        grad = grad_out.new_zeros(ctx.n, *grad_out.shape[1:])
        grad.index_copy_(0, index, grad_out)
        return grad, None


class _ToGroups(torch.autograd.Function):
    """Gather `x` (`[T, *tail]`, with a trailing zero row at index `T`) into padded group tables
    `tables` where every real row `0..T-1` appears once at flat position `inv[j]`: backward is a
    non-atomic `index_select` via `inv`, avoiding atomic contention on the padding row `T`."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, inv: torch.Tensor, *tables: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        ctx.save_for_backward(inv)
        ctx.tail = x.shape[1:]
        ctx.shapes = tuple(t.shape for t in tables)
        padded = torch.cat([x, x.new_zeros(1, *x.shape[1:])])
        return tuple(
            padded.index_select(0, t.reshape(-1)).reshape(*t.shape, *x.shape[1:]) for t in tables
        )

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        (inv,) = ctx.saved_tensors
        tail = ctx.tail
        if len(grad_outs) == 1:
            g = grad_outs[0]
            if g is None:
                return (None, None, *(None for _ in ctx.shapes))
            flat = g.reshape(-1, *tail)
        else:
            ref = next((g for g in grad_outs if g is not None), None)
            if ref is None:
                return (None, None, *(None for _ in ctx.shapes))
            parts = [
                ref.new_zeros(int(np.prod(shape)), *tail) if g is None else g.reshape(-1, *tail)
                for g, shape in zip(grad_outs, ctx.shapes, strict=True)
            ]
            flat = torch.cat(parts)
        return (flat.index_select(0, inv), None, *(None for _ in ctx.shapes))


class _FromGroups(torch.autograd.Function):
    """Inverse of `_ToGroups`: gather `[T, *tail]` from group outputs `parts` at unique indices
    `inv`, with a non-atomic `index_copy_` backward."""

    @staticmethod
    def forward(ctx, inv: torch.Tensor, *parts: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inv)
        ctx.sizes = tuple(p.shape[0] for p in parts)
        flat = parts[0] if len(parts) == 1 else torch.cat(parts)
        return flat.index_select(0, inv)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (inv,) = ctx.saved_tensors
        buf = grad_out.new_zeros(sum(ctx.sizes), *grad_out.shape[1:])
        buf.index_copy_(0, inv, grad_out)
        if len(ctx.sizes) == 1:
            return None, buf
        return (None, *buf.split(ctx.sizes))


def _leaves_fp32(q, k, v, g, beta, states, plan: Leaves):
    """Closed-form units' outputs [T, value heads, value dim], each unit from its parent's final
    state (`states`, [segments, heads, key dim, value dim]) through its own tokens, as the scan
    would give them.

    With decay a_t = exp(g_t) and A_t its product over the tokens of t's path within the unit
    (those it sees: its branch's so far, and for an option's the question's), the scan's state
    after token t is A_t S + sum over seen s of (A_t / A_s) k_s u_s^T (S the parent's), where
    u_t = beta_t (v_t - A_t S^T k_t - sum over seen s before t of (A_t / A_s) (k_s . k_t) u_s):
    a unit lower triangular system in the u's (a token's path is before it). The output is that
    state read by q_t: A_t S^T q_t + sum over seen s of (A_t / A_s) (k_s . q_t) u_s. In fp32,
    the queries and keys L2-normalised and the queries scaled as the kernels do."""
    q, k, v = q.float(), k.float(), v.float()
    dk, dv = q.shape[-1], v.shape[-1]
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * dk**-0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)

    # The parents' states read by every token's query and key together (each parent state loaded
    # once for both q and k, and gathered/scattered via bijections with zero atomic backward).
    qk = torch.stack((q, k), dim=1)  # [T, 2, heads, dk]
    qk_groups = _ToGroups.apply(qk, plan.in_parents, *(r.by_parent for r in plan.reads))
    sqk_parts = []
    for read, qkg in zip(plan.reads, qk_groups, strict=True):
        s = states if read.parents is None else _UniqueSelect.apply(states, read.parents)
        s = s.float()  # [P, heads, dk, dv]
        p, most, _, heads, _ = qkg.shape
        prod = (qkg.permute(0, 3, 2, 1, 4).reshape(p, heads, 2 * most, dk) @ s).reshape(
            p, heads, 2, most, dv
        )
        sqk_parts.append(prod.permute(0, 3, 2, 1, 4).reshape(p * most, 2, heads, dv))
    sq, sk = _FromGroups.apply(plan.in_parents, *sqk_parts).unbind(1)
    del qk, qk_groups, sqk_parts

    vec = torch.cat((q, k, v, sq, sk), dim=-1)  # [T, heads, 2*dk + 3*dv]
    gb = torch.stack((g.float(), beta.float()), dim=-1)  # [T, heads, 2]
    seg_tables = tuple(group.segments for group in plan.solves)
    vec_groups = _ToGroups.apply(vec, plan.in_segments, *seg_tables)
    gb_groups = _ToGroups.apply(gb, plan.in_segments, *seg_tables)
    solve = _compiled(_solve) if fused(q.device) else _solve
    outs = []
    for group, vg, gbg in zip(plan.solves, vec_groups, gb_groups, strict=True):
        gq, gk, gv, gsq, gsk = vg.transpose(1, 2).split((dk, dk, dv, dv, dv), dim=-1)
        gg, gbeta = gbg.transpose(1, 2).unbind(-1)
        outs.append(solve(gq, gk, gv, gsq, gsk, gg, gbeta, group.branch))
    return _FromGroups.apply(plan.in_segments, *outs)


def _solve(q, k, v, sq, sk, g, beta, branch: torch.Tensor | None):
    """One group of units ([units, heads, longest, ...], padding zeros): their tokens' outputs,
    [units x longest, heads, value dim] (`_leaves`). `branch`: `Solve.branch`."""
    longest = g.shape[-1]
    seen = torch.ones(longest, longest, dtype=torch.bool, device=q.device).tril()
    if branch is None:
        log_a = g.cumsum(-1)
    else:  # the tree mask within a unit: the first branch, and the token's own
        seen = seen & ((branch[:, None, :] == 0) | (branch[:, None, :] == branch[:, :, None]))
        log_a = torch.einsum("uhs,uts->uht", g, seen.to(g.dtype))
        seen = seen[:, None]
    decay = (log_a[..., :, None] - log_a[..., None, :]).masked_fill(~seen, -torch.inf).exp()
    a = log_a.exp()[..., None]
    eye = torch.eye(longest, device=q.device)
    system = eye + beta[..., None] * decay * (k @ k.transpose(-1, -2)) * (1 - eye)
    u = torch.linalg.solve_triangular(
        system, beta[..., None] * (v - a * sk), upper=False, unitriangular=True
    )
    o = a * sq + (decay * (q @ k.transpose(-1, -2))) @ u  # [units, heads, longest, value]
    return o.transpose(1, 2).flatten(0, 1)


def _scan(q, k, v, g, beta, initial, depth: Depth, varlen: bool, l2norm: bool = True):
    """One depth's segments scanned: outputs [T, value heads, value dim] and final states.
    `l2norm`: the kernel normalises the queries and keys (False: they come normalised, `_unit`)."""
    if varlen:  # slices of one gathered tensor: the kernel reads contiguous ones
        if depth.chunks is None:  # the same for all of the pass's layers: made once, on the host
            from fla.ops.utils.index import prepare_chunk_indices

            depth.chunks = prepare_chunk_indices(
                depth.cu_seqlens, FLA_CHUNK, cu_seqlens_cpu=depth.bounds
            )
        o, final = fla_chunk()(
            q.contiguous()[None],
            k.contiguous()[None],
            v.contiguous()[None],
            g[None],
            beta[None],
            initial_state=initial,
            output_final_state=True,
            use_qk_l2norm_in_kernel=l2norm,
            cu_seqlens=depth.cu_seqlens,
            cu_seqlens_cpu=depth.bounds,
            chunk_indices=depth.chunks,
            chunk_size=FLA_CHUNK,
        )
        return o[0], final
    pad = depth.padded

    def padded(x):  # [S, longest, ...]: padding a zero row (no update, no decay)
        return torch.cat([x, x.new_zeros(1, *x.shape[1:])])[pad]

    o, final = torch_chunk()(
        padded(q),
        padded(k),
        padded(v),
        g=padded(g),
        beta=padded(beta),
        initial_state=initial,
        output_final_state=True,
        use_qk_l2norm_in_kernel=l2norm,
    )
    return o[pad < len(depth.tokens)], final


_FUSED_DISABLED = False


@contextlib.contextmanager
def fused_off():
    """Disable `fused` compiled kernels within a block (used for gradient-checkpointed passes,
    where forward under `no_grad` and backward recompute under `enable_grad` would otherwise run
    different compiled graphs and trigger `CheckpointError`)."""
    global _FUSED_DISABLED
    was, _FUSED_DISABLED = _FUSED_DISABLED, True
    try:
        yield
    finally:
        _FUSED_DISABLED = was


def fused(device) -> bool:
    """Whether a pass on `device` runs the convolution, the gated norm and the scan's L2 norm as
    compiled kernels (`_taps`, `_gated_norm`, `_unit`), and each group of closed-form units as
    one compiled function (`_solve`): on CUDA (with or without gradients), unless `fused_off()`
    or `NIZPERTUS_GDN_FUSED=0`. Eager, each is a chain of elementwise kernels over every token's
    channels (a gigabyte a kernel for a 64K-token pass of Qwen3.5-4B), together more of a pass
    than the prefixes' scan; the closed form's are small, and many: launches, which the host makes
    one by one."""
    if _FUSED_DISABLED or os.environ.get(FUSED_ENV, "").strip() == "0":
        return False
    return torch.device(device).type == "cuda"


def _taps(source: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """The causal depthwise convolution and its SiLU, the taps written out: `source` [E, channels]
    (each segment after its context), `weight` [channels, kernel]. Row t of the result is the
    convolution at `source`'s row t + kernel - 1 (the rows before are never a token's). Summed
    in fp32, rounded once."""
    kernel = weight.shape[1]
    rows = source.shape[0] - kernel + 1
    total = source[:rows].float() * weight[:, 0].float()
    for j in range(1, kernel):
        total = total + source[j : j + rows].float() * weight[:, j].float()
    if bias is not None:
        total = total + bias.float()
    return F.silu(total).to(source.dtype)


def _gated_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float):
    """`Qwen3_5RMSNormGated.forward` (SiLU gate), operation for operation: the RMS norm in fp32,
    rounded to the input's dtype before the weight, the gate in fp32."""
    dtype = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = weight * h.to(dtype)
    h = h * F.silu(gate.float())
    return h.to(dtype)


def _unit(x: torch.Tensor) -> torch.Tensor:
    """Queries or keys L2-normalised over their last dimension as fla's kernel does it (in fp32,
    rounded to the input's dtype). That kernel is tuned again for every 2,048 tokens of a pass's
    size (its autotune key holds the row count in blocks), minutes over a run's first passes of
    each size, which a sweep's first setting pays and its others don't."""
    h = x.float()
    return (h * torch.rsqrt((h * h).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


@functools.cache
def _compiled(fn):
    """`fn` compiled for any number of rows (a pass's tokens change with every pass)."""
    return torch.compile(fn, dynamic=True)


def _norm_is_silu_rms(norm) -> bool:
    """Whether `norm` is the gated RMS norm `_gated_norm` writes out."""
    return (
        type(norm).__name__ == "Qwen3_5RMSNormGated"
        and getattr(norm, "activation", None) == "silu"
        and hasattr(norm, "variance_epsilon")
    )


@torch.compiler.disable
def tree_mix(m, hidden_states: torch.Tensor, plan: TreeScan) -> torch.Tensor:
    """A Gated DeltaNet module's token mixing over `plan`'s tree (`m`: the module, its own
    projections, convolution, gate and norm), as its forward computes it for one causal sequence."""
    from transformers.activations import ACT2FN

    shape = hidden_states.shape
    x = hidden_states.reshape(-1, shape[-1])
    if x.shape[0] != plan.tokens:
        raise ValueError(f"the tree is of {plan.tokens} tokens, the pass of {x.shape[0]}")
    device = x.device
    with stages("project", device):
        qkv = m.in_proj_qkv(x)
        z = m.in_proj_z(x)
        beta_all = m.in_proj_b(x).sigmoid()
        # As the module: in fp32, so A doesn't overflow in fp16.
        g_all = -m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias)

    with stages("convolve", device):
        weight = m.conv1d.weight  # [channels, 1, kernel]
        channels = qkv.shape[-1]
        source = qkv[plan.conv_index]  # [E, channels]
        if len(plan.conv_zero):  # before a root: zeros (the gathered rows, never `qkv`'s)
            source.index_fill_(0, plan.conv_zero, 0)
        fast = fused(device)
        # Rows of `conv` before a token's position in the convolution's input (`_taps` leaves
        # out the first rows, no token's).
        shift = 0
        if fast and m.activation == "silu" and source.shape[0] >= weight.shape[-1]:
            shift = weight.shape[-1] - 1
            conv = _compiled(_taps)(source, weight[:, 0], m.conv1d.bias)  # [E - shift, channels]
        else:
            conv = F.conv1d(
                source.T[None].to(weight.dtype),
                weight,
                m.conv1d.bias,
                padding=weight.shape[-1] - 1,
                groups=channels,
            )[0, :, : source.shape[0]]
            conv = ACT2FN[m.activation](conv).to(qkv.dtype).T  # [E, channels]
        del source

    repeat = m.num_v_heads // m.num_k_heads
    out = qkv.new_zeros(x.shape[0], m.num_v_heads, m.head_v_dim)
    final = None

    def qkv_at(at, unit=False):
        rows = _UniqueSelect.apply(conv, at - shift if shift else at)
        q, k, v = rows.split([m.key_dim, m.key_dim, m.value_dim], dim=-1)
        q = q.reshape(-1, m.num_k_heads, m.head_k_dim)
        k = k.reshape(-1, m.num_k_heads, m.head_k_dim)
        v = v.reshape(-1, m.num_v_heads, m.head_v_dim)
        if unit:  # the scan's, normalised here (`_unit`), before the heads are repeated
            q, k = _compiled(_unit)(q), _compiled(_unit)(k)
        if repeat > 1:  # as the module does, before either kernel
            q, k = q.repeat_interleave(repeat, dim=1), k.repeat_interleave(repeat, dim=1)
        return q, k, v

    for d, depth in enumerate(plan.depths):
        leaves = depth.leaves
        if leaves is not None:  # from the previous depth's states, before they're replaced
            with stages(f"closed form, depth {d}", device):
                q, k, v = qkv_at(leaves.conv)
                o = _leaves(
                    q,
                    k,
                    v,
                    _UniqueSelect.apply(g_all, leaves.tokens),
                    _UniqueSelect.apply(beta_all, leaves.tokens),
                    final,
                    leaves,
                )
                out.index_copy_(0, leaves.tokens, o.to(out.dtype))
        if len(depth.tokens) == 0:
            continue
        with stages(f"fork states, depth {d}", device):
            initial = None
            if depth.parent is not None:
                initial = final if depth.same else final[depth.parent]
        with stages(f"scan, depth {d}", device):
            q, k, v = qkv_at(depth.conv, unit=fast)
            o, final = _scan(
                q,
                k,
                v,
                _UniqueSelect.apply(g_all, depth.tokens),
                _UniqueSelect.apply(beta_all, depth.tokens),
                initial,
                depth,
                plan.varlen,
                l2norm=not fast,
            )
            out.index_copy_(0, depth.tokens, o.to(out.dtype))
    with stages("norm and output", device):
        x, gate = out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)
        if fast and _norm_is_silu_rms(m.norm):
            core = _compiled(_gated_norm)(x, gate, m.norm.weight, m.norm.variance_epsilon)
        else:
            core = m.norm(x, gate)
        return m.out_proj(core.reshape(*shape[:-1], -1))


def install(model) -> int:
    """Each Gated DeltaNet module of `model` reads a `TreeScan` passed as its attention mask (once
    per module). Returns the number of modules that do."""
    count = 0
    for module in model.modules():
        if not all(hasattr(module, part) for part in PARTS):
            continue
        count += 1
        if getattr(module, "_nizpertus_tree", False):
            continue
        original = module.forward

        @torch.compiler.disable
        def forward(hidden_states, *args, _module=module, _original=original, **kwargs):
            plan = kwargs.get("attention_mask")
            if isinstance(plan, TreeScan):
                return tree_mix(_module, hidden_states, plan)
            return _original(hidden_states, *args, **kwargs)

        module.forward = forward
        module._nizpertus_tree = True
    return count

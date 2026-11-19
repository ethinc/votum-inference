"""Build and score the public Decision Index suite with whatever sources this machine can download.

The kit's `suite rebuild` stops at the first source it can't fetch (gated sets such as HLE).
Here each benchmark is fetched and built on its own, and those that fail are skipped and listed
in `<suite>/partial.json`. Rows are selected per benchmark, so every benchmark that is built has
exactly the official rows.

`run` answers the suite with our model in batches: requests of similar length share one forward
pass, up to a token budget. It writes `results.jsonl` in the kit runner's format (same fields,
statuses and validation), so `score` and the kit read it, and a run resumes from either runner.
Each answer is what the one-request engine gives, up to floating-point noise: `--check N` measures
that difference on N requests before anything is run.

`score` scores a run like the kit does, but over the built benchmarks only: area weights are
renormalised over the areas that have any. With every benchmark built that equals the official
public index; with some skipped it is an estimate, not the board's number.

`answers` breaks one benchmark of a run down by gold label: what the model picks, and how much
probability the right answer gets. It reads the suite, so its report stays on this machine.

Runs inside the kit's environment (`make bench-suite`, `make bench`), not as a project script.
"""

import gzip
import json
import logging
import shutil
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import tyro
from decision_index import constants as C
from decision_index import editions
from decision_index.pipeline import score_run
from decision_index.scoring import index02
from decision_index.suite.build import (
    acquire,
    adapters_added,
    freeze,
    gsm8k_v3,
    rebuild,
    release_v2,
)
from decision_index.suite.build.layout import Layout
from decision_index.suite.download import from_local, hub_file
from decision_index.suite.io import Suite, atomic_json, dumps, read_jsonl
from tqdm.auto import tqdm

log = logging.getLogger(__name__)

EDITION = "0.3"
PARTIAL_FILE = "partial.json"


def _kit_log(message) -> None:
    log.info("%s", message)


def _attempt(reasons: dict, numbers, step: str, fn) -> bool:
    """Run `fn`; on failure note why for `numbers` and carry on."""
    try:
        fn()
        return True
    except Exception as e:  # noqa: BLE001 - a failing source costs its benchmarks, nothing else
        reason = f"{step}: {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
        for n in numbers:
            reasons.setdefault(n, reason)
        log.warning("%s failed for %s (%s)", step, list(numbers), reason)
        return False


def _gz(src: Path, dst: Path) -> Path:
    with src.open("rb") as f, gzip.open(dst, "wb", compresslevel=9) as g:
        shutil.copyfileobj(f, g)
    return dst


def build(work: Path, suite_dir: Path, only: tuple[int, ...] = ()) -> dict:
    """Fetch, normalise and freeze every benchmark that downloads, then stage the suite.

    Args:
        work: The kit's work directory (downloads and intermediate files, ~17 GB in full).
        suite_dir: Where the suite is staged, as `suite import` would.
        only: Catalog ids to build (default: all); for trying the pipeline on a few benchmarks.
    """
    layout = Layout(work)
    reasons: dict[int, str] = {}
    groups = defaultdict(list)
    for n in sorted(rebuild.BUILDERS):
        groups[rebuild.BUILDERS[n]].append(n)
    # A builder writes several benchmarks, so --only takes in the ids that share its builder.
    groups = [ns for ns in groups.values() if not only or set(ns) & set(only)]
    added = [n for n in adapters_added.ORDER if not only or n in only]

    # A builder that fails part-way has already written the benchmarks it finished: what counts as
    # built is what reaches the suite, not whether a step raised.
    for numbers in tqdm(groups, desc="build benchmarks", unit="group", dynamic_ncols=True):
        for n in numbers:
            _attempt(
                reasons, [n], "download", lambda n=n: acquire.acquire(layout, [n], log=_kit_log)
            )
        _attempt(
            reasons,
            numbers,
            "normalize",
            lambda ns=numbers: rebuild.normalize(layout, ns, log=_kit_log),
        )

    v1 = layout.suite / "release-v1-rebuilt"
    freeze.freeze(layout, v1, log=_kit_log)
    exclusions = hub_file("0.2", C.SUITE_EXCLUSIONS_FILE)
    v2 = release_v2.main(layout, v1 / "selected-rows.jsonl", exclusions, added=[], log=_kit_log)
    v2_dir = Path(v2["out"])
    rows = v2_dir / C.SUITE_ROWS_FILE

    # The added benchmarks are built one by one, then joined in the kit's order.
    added_rows = v2_dir / "added-rows.jsonl"
    with added_rows.open("w", encoding="utf-8", newline="\n") as out:
        for n in tqdm(added, desc="added benchmarks", unit="benchmark", dynamic_ncols=True):
            part = v2_dir / f"added-{n}.jsonl"
            fetched = _attempt(
                reasons,
                [n],
                "download",
                lambda n=n: adapters_added.acquire(layout, [n], log=_kit_log),
            )
            if fetched and _attempt(
                reasons,
                [n],
                "build",
                lambda n=n, p=part: adapters_added.build(layout, p, [n], log=_kit_log),
            ):
                out.write(part.read_text(encoding="utf-8"))
    added_gz = _gz(added_rows, v2_dir / "added-rows.jsonl.gz")

    # 0.3 replaces GSM8K's rows with ones rebuilt from the v2 cut; without them it has none.
    gsm8k = layout.suite / "release-v3-rebuilt" / editions.GSM8K_FILE
    gsm8k.parent.mkdir(parents=True, exist_ok=True)
    if not _attempt(reasons, [30], "build", lambda: gsm8k_v3.main(layout, rows, log=_kit_log)):
        with gzip.open(gsm8k, "wt", encoding="utf-8"):
            pass

    verify = from_local(suite_dir, rows, verify=False, edition=EDITION, added=added_gz, gsm8k=gsm8k)
    suite = Suite(suite_dir, EDITION)
    built = sorted({r["_evaluation"]["catalog_id"] for r in suite.rows(apply_exclusions=True)})
    spec = index02.spec(EDITION)
    wanted = {n for a in spec["areas"] for n in a["benchmarks"]}
    wanted |= {item["id"] for item in spec["not_in_index"]}
    if only:
        wanted = {n for n in wanted if any(n in ns for ns in groups) or n in added}
    report = {
        "complete": bool(verify["match"]),
        "built": built,
        "skipped": {str(n): reasons.get(n, "not built") for n in sorted(wanted - set(built))},
        "requests": sum(1 for _ in suite.rows(apply_exclusions=True)),
        # The kit's hashes against the official edition: which file differs when not complete.
        "verify": verify,
    }
    (Path(suite_dir) / PARTIAL_FILE).write_text(json.dumps(report, indent=2) + "\n")
    return report


def _built_spec(spec: dict, built: set[int]) -> dict:
    """The index spec restricted to the built benchmarks; areas left empty are dropped."""
    spec = json.loads(json.dumps(spec))
    areas = []
    for area in spec["areas"]:
        area["benchmarks"] = [n for n in area["benchmarks"] if n in built]
        if area["benchmarks"]:
            areas.append(area)
    spec["areas"] = areas
    ids = {a["id"] for a in areas}
    if spec.get("area_sizing"):
        fixed = spec["area_sizing"]["fixed"]
        spec["area_sizing"]["fixed"] = {k: v for k, v in fixed.items() if k in ids}
    return spec


def score(
    results: Path, suite_dir: Path, out: Path | None = None, engine: str = "nizpertus"
) -> dict:
    """Score a run over the benchmarks the suite holds.

    Args:
        results: The run's results.jsonl.
        suite_dir: The suite staged by `build`.
        out: Where the score files go (default: next to the results).
        engine: Engine name recorded in scores.json.
    """
    suite = Suite(suite_dir, EDITION)
    built = {r["_evaluation"]["catalog_id"] for r in suite.rows(apply_exclusions=True)}
    full = index02.spec(EDITION)
    official = {n for a in full["areas"] for n in a["benchmarks"]}
    spec = _built_spec(full, built)
    original = index02.spec
    index02.spec = lambda edition="0.2": spec if edition == EDITION else original(edition)
    try:
        scores = score_run(suite, results, engine, out or results.parent)
    finally:
        index02.spec = original
    missing = sorted(official - built)
    scores["partial"] = {
        "index_benchmarks": len(official) - len(missing),
        "of": len(official),
        "missing": missing,
        "note": "Index over the built benchmarks only, area weights renormalised: an estimate, "
        "not the board's number."
        if missing
        else "Every public benchmark built: this is the public index.",
    }
    (Path(out or results.parent) / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    return {
        "decision_index": scores["decision_index"],
        "partial": scores["partial"],
        "latency_ms": scores["latency_ms"],
        "counts": scores["counts"],
    }


def _label(option) -> str:
    """An option's text, as a key (some options are JSON objects)."""
    return option if isinstance(option, str) else json.dumps(option, sort_keys=True)


def answers(results: Path, suite_dir: Path, benchmark: int, top: int = 10, misses: int = 0) -> dict:
    """What a run answered on one benchmark, by gold label: why a score is what it is.

    Per question: accuracy, the probability given to the gold answer and its rank among the
    options, the labels the model picks most, and per gold label how often it is right and what
    it picks instead. Labels are the options' text (an API-Bank tool name, a HoVer verdict), so
    the report is derived from the suite: read it on this machine, don't upload it.

    Args:
        results: The run's results.jsonl.
        suite_dir: The suite staged by `build`.
        benchmark: Catalog id, as in scores.json (3 is API-Bank, 61 HoVer).
        top: How many labels to list in each ranking.
        misses: Also list this many wrong answers (run id, gold, pick and their probabilities).
    """
    from decision_index.scoring.metrics import prediction

    suite = Suite(suite_dir, EDITION)
    rows = [
        r for r in suite.rows(apply_exclusions=True) if r["_evaluation"]["catalog_id"] == benchmark
    ]
    if not rows:
        raise SystemExit(f"benchmark {benchmark} is not in {suite_dir}")
    wanted = {r["_evaluation"]["run_id"] for r in rows}
    found = {
        r["run_id"]: r
        for r in read_jsonl(results, complete_lines_only=True)
        if r.get("run_id") in wanted
    }
    statuses = Counter(found.get(run_id, {}).get("status", "missing") for run_id in wanted)

    per_question = defaultdict(
        lambda: {"n": 0, "right": 0, "p_gold": [], "gold_rank": [], "picked": Counter()}
    )
    per_gold = defaultdict(lambda: {"n": 0, "right": 0, "p_gold": [], "picked": Counter()})
    wrong = []
    for row in rows:
        result = found.get(row["_evaluation"]["run_id"])
        if not result or result["status"] != "ok":
            continue
        for key, question in row["questions"].items():
            answer = result["response"]["answers"][key]
            gold, pick = row["expected"][key], prediction(question, answer)
            if question["type"] == "choice":
                gold_label = _label(question["criteria"].get(gold, gold))
                pick_label = _label(question["criteria"].get(pick, pick))
                probs = answer.get("probabilities", {})
                p_gold, p_pick = probs.get(gold, 0.0), probs.get(pick, 0.0)
                rank = 1 + sum(p > p_gold for p in probs.values()) if probs else None
            else:
                gold_label, pick_label = ("yes" if gold else "no"), ("yes" if pick else "no")
                p_gold = answer["noul"] if gold else 1 - answer["noul"]
                p_pick, rank = max(answer["noul"], 1 - answer["noul"]), None
            right = pick == gold
            q, g = per_question[key], per_gold[(key, gold_label)]
            q["n"] += 1
            q["right"] += right
            q["p_gold"].append(p_gold)
            q["picked"][pick_label] += 1
            if rank is not None:
                q["gold_rank"].append(rank)
            g["n"] += 1
            g["right"] += right
            g["p_gold"].append(p_gold)
            if not right:
                g["picked"][pick_label] += 1
            if not right and len(wrong) < misses:
                wrong.append(
                    {
                        "run_id": row["_evaluation"]["run_id"],
                        "question": key,
                        "gold": gold_label,
                        "p_gold": round(p_gold, 4),
                        "picked": pick_label,
                        "p_picked": round(p_pick, 4),
                    }
                )

    def mean(xs: list) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    report = {"benchmark": benchmark, "rows": len(rows), "statuses": dict(statuses)}
    for key, q in per_question.items():
        ranks = sorted(q["gold_rank"])
        golds = sorted(
            ((label, g) for (k, label), g in per_gold.items() if k == key),
            key=lambda item: -item[1]["n"],
        )
        report[key] = {
            "n": q["n"],
            "accuracy": round(q["right"] / q["n"], 4),
            "mean_p_gold": mean(q["p_gold"]),
            "median_gold_rank": ranks[len(ranks) // 2] if ranks else None,
            "gold_in_top5": round(sum(r <= 5 for r in ranks) / len(ranks), 4) if ranks else None,
            "most_picked": dict(q["picked"].most_common(top)),
            "by_gold": {
                label: {
                    "n": g["n"],
                    "accuracy": round(g["right"] / g["n"], 4),
                    "mean_p_gold": mean(g["p_gold"]),
                    "picked_instead": dict(g["picked"].most_common(3)),
                }
                for label, g in golds[:top]
            },
        }
    if misses:
        report["misses"] = wrong
    return report


ENGINE = "nizpertus.bench:Engine"


@dataclass(slots=True)
class _Pending:
    row: dict
    started: str
    encode_ms: float
    encoded: tuple


def _batches(items: list[_Pending], batch_tokens: int, max_batch: int) -> list[list[_Pending]]:
    """Similar lengths together (little padding); a batch's padded size stays within budget."""
    items = sorted(items, key=lambda x: len(x.encoded[0].input_ids))
    out: list[list[_Pending]] = []
    for item in items:
        length = len(item.encoded[0].input_ids)  # the longest so far: items are sorted
        if out and len(out[-1]) < max_batch and (len(out[-1]) + 1) * length <= batch_tokens:
            out[-1].append(item)
        else:
            out.append([item])
    return out


def _check(engine, rows: list[dict], batch_tokens: int, max_batch: int) -> dict:
    """Largest probability difference between the one-request path and the batched one."""
    from decision_index.engines import Unsupported
    from decision_index.runner import stamp

    pending = []
    for row in rows:
        try:
            pending.append(
                _Pending(row, stamp(), 0.0, engine.encode(row["state"], row["questions"]))
            )
        except Unsupported:
            continue
    worst, compared = 0.0, 0
    batches = _batches(pending, batch_tokens, max_batch)
    for batch in tqdm(batches, desc="batch check", unit="batch", dynamic_ncols=True):
        for item, batched in zip(
            batch, engine.decide_batch([x.encoded for x in batch]), strict=True
        ):
            # The engine's unpacked reference where it has one, else its one-request path.
            single, _ = getattr(engine, "reference", engine)(
                item.row["state"], item.row["questions"]
            )
            for name, answer in single["answers"].items():
                if "probabilities" in answer:
                    a, b = answer["probabilities"], batched["answers"][name]["probabilities"]
                    worst = max(worst, max(abs(a[k] - b[k]) for k in a))
                else:
                    worst = max(worst, abs(answer["noul"] - batched["answers"][name]["noul"]))
            compared += 1
    return {"requests": compared, "max_abs_probability_difference": round(worst, 6)}


def run(
    out: Path,
    suite_dir: Path | None = None,
    rows: Path | None = None,
    model: str = "Nizzouuu/nizpertus-apertus-1.5b-420k",
    revision: str | None = None,
    max_tokens: int | None = None,
    batch_tokens: int = 65_536,
    max_batch: int = 64,
    window: int = 4096,
    compact: bool = False,
    fresh: bool = False,
    limit: int | None = None,
    check: int = 0,
    engine: str = ENGINE,
    option: tuple[str, ...] = (),
    benchmarks: tuple[int, ...] = (),
) -> dict:
    """Answer the suite (or `rows`) with our model, many requests per forward pass.

    Args:
        out: Run directory: results.jsonl, environment.json, status.json.
        suite_dir: The staged suite (`make bench-suite`).
        rows: A rows file instead of the suite, e.g. a `suite sample`.
        model: Hub repo or local folder of a calibrated decision model.
        revision: Hub revision of `model`.
        max_tokens: Longest request answered (default: Unsloth's served 16,384 tokens); longer
            ones are refused as unsupported, never cut.
        batch_tokens: Padded tokens per forward pass (batch size x longest request).
        max_batch: Requests per forward pass at most.
        window: Requests read, encoded and sorted by length at a time.
        compact: Leave the request payload out of results.jsonl.
        fresh: Start over instead of resuming results.jsonl.
        limit: Stop after this many requests.
        check: Compare batched and one-request answers on this many requests, then stop.
        engine: `module:Class` of an engine with `encode` and `decide_batch`, such as
            `nizpertus.zeroshot:Engine` for an untrained base model.
        option: Engine options as `key=value`, e.g. `attn=sdpa` for the zero-shot engine.
        benchmarks: Catalog ids to answer (default: all), e.g. `3 4 5 22`. `score` then counts
            the others as unanswered: read the benchmarks' own scores, not the index.
    """
    import importlib

    import torch
    from decision_index.engines import Unsupported, validate
    from decision_index.runner import iter_rows, stamp

    module, cls = engine.split(":")
    Engine = getattr(importlib.import_module(module), cls)
    engine_path = engine

    out.mkdir(parents=True, exist_ok=True)

    def event(**kw) -> None:
        record = {"time": stamp(), **kw}
        log.info("%s", dumps(record))
        atomic_json(out / "status.json", record, indent=None)

    torch.manual_seed(C.RUN_SEED)
    if rows is not None:
        paths, keep, corpus = rows, None, None
    elif suite_dir is not None:
        suite = Suite(suite_dir, EDITION)
        paths, keep = suite.row_paths, suite.in_edition
        corpus = suite.verify(strict=False)["sha256"]
    else:
        raise SystemExit("give --suite-dir or --rows")
    if benchmarks:
        wanted, edition = frozenset(benchmarks), keep

        def keep(e):
            return e["catalog_id"] in wanted and (edition is None or edition(e))

    loaded = time.perf_counter()
    event(event="loading", engine=engine_path)
    engine = Engine(
        model=model,
        revision=revision,
        **({"max_tokens": max_tokens} if max_tokens else {}),
        **dict(o.split("=", 1) for o in option),
    )
    engine.synchronize()
    if check:
        sample = [r for _, r in zip(range(check), iter_rows(paths, keep), strict=False)]
        report = _check(engine, sample, batch_tokens, max_batch)
        atomic_json(out / "batch-check.json", report)
        return report
    options = {"model": model, "revision": revision, "batch_tokens": batch_tokens}
    options["max_tokens"] = getattr(engine, "max_tokens", None)
    options["max_batch"] = max_batch
    options.update(dict(o.split("=", 1) for o in option))
    atomic_json(
        out / "environment.json",
        {
            "engine": engine_path,
            "engine_options": options,
            "model_source": engine.provenance,
            **engine.runtime(),
            "loaded_seconds": time.perf_counter() - loaded,
            "frozen_corpus_sha256": corpus,
            "rows_path": [str(p) for p in paths] if isinstance(paths, list) else str(paths),
            "runner": "nizpertus.bench_suite run (batched)",
            "latency": "Batched: a request's encoding time plus its batch's device-synchronized "
            "forward time divided by the batch size; a throughput figure, not single-request "
            "latency (use `make bench-sample` for that).",
        },
    )
    engine.warmup()
    event(event="ready", engine=engine_path)

    results_path = out / "results.jsonl"
    previous = {}
    if fresh:
        results_path.unlink(missing_ok=True)
    elif results_path.exists():
        for r in read_jsonl(results_path, complete_lines_only=True):
            previous[r["run_id"]] = r["status"]
        text = results_path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            results_path.write_text(text[: text.rfind("\n") + 1], encoding="utf-8")

    counts, started = Counter(), time.perf_counter()
    done = len([s for s in previous.values() if s != "error"])
    partial = Path(suite_dir or "") / PARTIAL_FILE
    total = (
        json.loads(partial.read_text())["requests"]
        if rows is None and not benchmarks and partial.exists()
        else None
    )
    if limit:
        total = done + limit
    bar = tqdm(total=total, initial=done, desc="decision index", unit="req", dynamic_ncols=True)

    with results_path.open("a", encoding="utf-8") as log_file:

        def write(row: dict, start: str, **fields) -> None:
            result = {**row["_evaluation"], "started_utc": start, "engine": engine_path}
            if not compact:
                result["payload"] = {"state": row["state"], "questions": row["questions"]}
            ms = fields.pop("wall_ms")
            result.update(fields)
            if not compact and fields.get("status") == "ok":
                result["raw_output"] = None
            result.update(completed_utc=stamp(), total_wall_ms=ms, model_request_wall_ms=ms)
            log_file.write(dumps(result) + "\n")
            counts[result["status"]] += 1
            bar.update(1)
            bar.set_postfix(counts, refresh=False)

        def answer(batch: list[_Pending]) -> None:
            try:
                engine.synchronize()
                t = time.perf_counter()
                responses = engine.decide_batch([x.encoded for x in batch])
                engine.synchronize()
                per_request = (time.perf_counter() - t) * 1000 / len(batch)
            except torch.OutOfMemoryError:
                if len(batch) == 1:
                    event(
                        event="failed",
                        engine=engine_path,
                        counts=dict(counts),
                        error="out of memory",
                    )
                    raise
                responses = None
            if responses is None:
                # Split out here: inside the except block its traceback would keep the failed
                # pass's tensors alive through every retry.
                torch.cuda.empty_cache()
                log.warning("out of memory on %d requests; splitting the batch", len(batch))
                answer(batch[: len(batch) // 2])
                answer(batch[len(batch) // 2 :])
                return
            for item, response in zip(batch, responses, strict=True):
                ms = item.encode_ms + per_request
                try:
                    validate(item.row["questions"], response)
                    write(item.row, item.started, status="ok", response=response, wall_ms=ms)
                except Exception as e:  # noqa: BLE001 - recorded as the kit runner does
                    write(
                        item.row,
                        item.started,
                        status="error",
                        error=str(e),
                        exception=type(e).__name__,
                        traceback=traceback.format_exc(),
                        wall_ms=ms,
                    )

        def process(rows_: list[dict]) -> None:
            pending = []
            for row in rows_:
                start, t = stamp(), time.perf_counter()
                try:
                    encoded = engine.encode(row["state"], row["questions"])
                except Unsupported as e:
                    write(
                        row,
                        start,
                        status="unsupported",
                        error=str(e),
                        wall_ms=(time.perf_counter() - t) * 1000,
                    )
                    continue
                pending.append(_Pending(row, start, (time.perf_counter() - t) * 1000, encoded))
            for batch in _batches(pending, batch_tokens, max_batch):
                answer(batch)
            log_file.flush()
            event(
                event="progress",
                engine=engine_path,
                completed=done + sum(counts.values()),
                counts=dict(counts),
                elapsed_seconds=round(time.perf_counter() - started, 1),
            )
            if counts["error"] >= 5 and counts["ok"] == 0:
                raise RuntimeError("five failed requests without a success")

        window_rows: list[dict] = []
        taken = 0
        for row in iter_rows(paths, keep):
            rid = row["_evaluation"]["run_id"]
            if rid in previous and previous[rid] != "error":
                continue
            window_rows.append(row)
            taken += 1
            if len(window_rows) >= window:
                process(window_rows)
                window_rows = []
            if limit and taken >= limit:
                break
        process(window_rows)

    bar.close()
    engine.close()
    final = dict(
        event="complete",
        engine=engine_path,
        completed=done + sum(counts.values()),
        counts=dict(counts),
        elapsed_seconds=round(time.perf_counter() - started, 1),
    )
    event(**final)
    return final


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", force=True)
    report = tyro.extras.subcommand_cli_from_dict(
        {"build": build, "run": run, "score": score, "answers": answers}, description=__doc__
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

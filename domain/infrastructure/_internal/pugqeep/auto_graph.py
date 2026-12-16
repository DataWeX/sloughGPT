"""auto_calculate ported onto the PGQ compute graph.

Each graph node is one chunk of autoregressive calculation: it receives
the previous chunk's id bitstream through its dependency edge
(``pass_dep_results``), runs ``model.auto_calculate`` for its chunk, and
emits the extended bitstream to the next node. State carries from turn
to turn in the loop — here, from node to node along the chain.

Execution is in-process/threaded (the dep-results wrapper closes over
the engine, mirroring ``Engine.spawn_chain``). ``model`` is duck-typed:
anything with ``auto_calculate(ids, max_new_tokens=…, **sampling) ->
list[int]``. A later logic layer (auto_compute: tool calling, logical
reasoning) composes these calculation graphs as subgraphs — nodes that
need tool results declare them as ordinary dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .engine import Process


def _normalize_ids(ids: Any) -> list[int]:
    reshape = getattr(ids, "reshape", None)
    if callable(reshape):
        return [int(t) for t in reshape(-1)]
    return [int(t) for t in ids]


def build_auto_calculate_graph(
    engine: Any,
    model: Any,
    prompt_ids: Sequence[int] | Any,
    chunks: Sequence[int],
    *,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    eos_token: int | None = None,
    extra_stop_ids: Sequence[int] | None = None,
) -> list[Process]:
    """Chain ``auto_calculate`` chunks as PGQ processes on ``engine``.

    Chunk i depends on chunk i-1 and receives its bitstream via the
    edge; the last process's ``result`` is the full bitstream, identical
    (greedy) to one ``model.auto_calculate(prompt, sum(chunks))`` call.
    A stop token produced by an earlier chunk short-circuits later
    chunks (they return the bitstream unchanged), matching the
    single-call loop's stop semantics.
    """
    prompt = _normalize_ids(prompt_ids)
    stop_ids: set[int] = set()
    if eos_token is not None:
        stop_ids.add(int(eos_token))
    if extra_stop_ids:
        stop_ids.update(int(t) for t in extra_stop_ids)
    sampling: dict[str, Any] = {
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "eos_token": eos_token,
        "extra_stop_ids": extra_stop_ids,
    }

    procs: list[Process] = []
    prev_id: str | None = None
    for i, n in enumerate(chunks):
        n_tokens = int(n)

        def _make_chunk(_prev_id: str | None, _prompt: list[int], _n: int):
            def _chunk(dep_results: dict[str, Any] | None = None) -> list[int]:
                ids = _prompt if dep_results is None else list(dep_results[_prev_id])
                if stop_ids and ids and ids[-1] in stop_ids:
                    return ids
                return model.auto_calculate(ids, max_new_tokens=_n, **sampling)

            _chunk.__name__ = "auto_calculate_chunk"
            return _chunk

        chunk = _make_chunk(prev_id, prompt, n_tokens)
        name = f"auto_calculate-{i}"
        if prev_id is None:
            proc = engine.spawn(chunk, name=name)
        else:
            proc = engine.spawn(
                chunk,
                name=name,
                depends_on=[prev_id],
                pass_dep_results=True,
            )
        procs.append(proc)
        prev_id = proc.id
    return procs

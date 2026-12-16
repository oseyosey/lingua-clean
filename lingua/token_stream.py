"""Deterministic packed-token loader over a pre-tokenized stream (setup/pretokenize_dclm_qwen3.py).

The batch at optimizer step s is a pure function of s, so a run resumed from any checkpoint, or a decay branch started
from another run's checkpoint, reads exactly the sequences the original run would have read, independent of the
number of GPUs. The loader state saved in checkpoints is just the next global sequence index.

Two modes over a prefix of the global document order:
  unique  Documents 0, 1, ... back to back, read once. Asking for a sequence past `n_tokens` is an error.
  repeat  A pool made of exactly `n_tokens` tokens: the first documents in order, the last one cut short so the pool
          is a whole number of sequences. Pass p (0-based) lays the pool's documents out in the order
          permutation(seed, p), so every pass gets new document neighbours and sequence boundaries. Passes are back
          to back, so pass p ends exactly at global sequence (p + 1) * n_tokens / seq_len.

Sequence i is stream[i * L : i * L + L + 1] (inputs = first L tokens, labels = last L), the same one-token overlap as
lingua's pack_tokens, with cu_seqlens = [0, <document starts inside the input window>, L].

MixedTokenStream interleaves two streams at a fixed fraction r = a / b of sequences (= of tokens): global sequence i
comes from the second stream iff floor((i + 1) a / b) > floor(i a / b), as its sequence floor(i a / b); otherwise it
is the first stream's sequence i - floor(i a / b). Still a pure function of i, and every b consecutive sequences hold
exactly a from the second stream.
"""

import json
import logging
import os
from fractions import Fraction
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

logger = logging.getLogger()


class TokenStream:
    def __init__(self, path: str, mode: str, n_tokens: int, seq_len: int, seed: int = 0):
        assert mode in ("unique", "repeat"), mode
        self.path, self.mode, self.L, self.seed = path, mode, seq_len, seed
        self.tokens = np.memmap(os.path.join(path, "tokens.bin"), dtype=np.uint32, mode="r")
        offsets = np.load(os.path.join(path, "doc_offsets.npy"), mmap_mode="r")
        if n_tokens + 1 > len(self.tokens):
            raise ValueError(f"{path} has {len(self.tokens):,} tokens; {n_tokens + 1:,} requested")
        self.n_tokens = n_tokens
        # Documents needed to cover n_tokens; the last one is cut at n_tokens in repeat mode.
        n_docs = int(np.searchsorted(offsets, n_tokens, side="left"))
        self.starts = np.asarray(offsets[:n_docs], dtype=np.int64)
        self.lengths = np.diff(np.append(self.starts, n_tokens))
        if mode == "repeat":
            if n_tokens % seq_len:
                raise ValueError(f"repeat pool of {n_tokens:,} tokens is not a whole number of {seq_len}-token sequences")
            self.seqs_per_pass = n_tokens // seq_len
        else:
            self.seqs_per_pass = None
        logger.info(f"TokenStream {mode}: {path}, {n_tokens:,} tokens, {len(self.starts):,} documents"
                    + (f", {self.seqs_per_pass:,} sequences per pass, seed {seed}" if mode == "repeat" else ""))

    @lru_cache(maxsize=4)
    def _pass_layout(self, p: int) -> Tuple[np.ndarray, np.ndarray]:
        """(document order, start of each document within the pass) for pass p."""
        order = np.random.default_rng([self.seed, p]).permutation(len(self.starts))
        pos = np.concatenate([[0], np.cumsum(self.lengths[order])[:-1]])
        if p < 3 or p in (7, 15):
            logger.info(f"TokenStream pass {p + 1}: first documents {order[:5].tolist()}")
        return order, pos

    def _read(self, a: int, b: int) -> Tuple[np.ndarray, List[int]]:
        """Tokens [a, b) of the stream and the document starts in [a, b) (relative to a)."""
        if self.mode == "unique":
            if b > self.n_tokens + 1:
                raise IndexError(f"unique stream exhausted: tokens up to {b:,} requested, {self.n_tokens:,} allowed")
            i = int(np.searchsorted(self.starts, a, side="right"))
            j = int(np.searchsorted(self.starts, b, side="left"))
            return np.asarray(self.tokens[a:b]), (self.starts[i:j] - a).tolist()
        out, doc_starts, pos = [], [], a
        while pos < b:
            p, off = divmod(pos, self.n_tokens)
            order, pstart = self._pass_layout(p)
            k = int(np.searchsorted(pstart, off, side="right")) - 1
            while pos < b and k < len(order):
                d = order[k]
                in_doc = off - pstart[k]
                if in_doc == 0:
                    doc_starts.append(pos - a)
                take = min(self.lengths[d] - in_doc, b - pos)
                s = self.starts[d] + in_doc
                out.append(np.asarray(self.tokens[s:s + take]))
                pos += take
                off += take
                k += 1
        return np.concatenate(out), doc_starts

    def sequence(self, i: int) -> Tuple[np.ndarray, List[int]]:
        """(tokens [L, 2] = inputs/labels, cu_seqlens) for global sequence i."""
        toks, doc_starts = self._read(i * self.L, i * self.L + self.L + 1)
        views = np.stack([toks[:-1], toks[1:]], axis=1).astype(np.int64)
        # Python ints: numpy scalars here would reach flash-attn's max_seqlen as traced tensors under torch.compile.
        cu = [0] + [int(s) for s in doc_starts if 0 < s < self.L] + [self.L]
        return views, cu


class MixedTokenStream:
    def __init__(self, first: TokenStream, second: TokenStream, ratio: float):
        assert first.L == second.L, (first.L, second.L)
        r = Fraction(ratio).limit_denominator(1000)
        assert 0 < r < 1, ratio
        self.first, self.second, self.L = first, second, first.L
        self.a, self.b = r.numerator, r.denominator
        self.path = f"mix[{first.path} | {r} {second.path}]"  # lets a MixedTokenStream be nested as a stream
        logger.info(f"MixedTokenStream: {r} of sequences from {second.path}, the rest from {first.path}")

    def locate(self, i: int) -> Tuple[bool, int]:
        """(from the second stream?, that stream's own sequence index) of global sequence i."""
        k = i * self.a // self.b
        if (i + 1) * self.a // self.b > k:
            return True, k
        return False, i - k

    def sequence(self, i: int) -> Tuple[np.ndarray, List[int]]:
        second, j = self.locate(i)
        return (self.second if second else self.first).sequence(j)


class TokenTagger:
    """Tag classes for the label tokens of a unique-mode TokenStream, by global stream position (specs/unlearn).

    Class k (1, 2, ... in the order of `paths`) is an .npz holding sorted, non-overlapping int64 arrays `lo`, `hi`:
    the token at global stream position g gets tag k if lo[i] <= g < hi[i] for some i. Where classes overlap the
    earlier one wins; 0 = untagged. A label token at position g is the target predicted from position g - 1, so tagging
    a whole document [doc_offsets[d], doc_offsets[d + 1]) covers all of its targets, its own end-of-document token
    included."""

    def __init__(self, paths: List[str]):
        assert 0 < len(paths) < 256, len(paths)
        self.classes = []
        for k, path in enumerate(paths, 1):
            z = np.load(path)
            lo, hi = np.asarray(z["lo"], dtype=np.int64), np.asarray(z["hi"], dtype=np.int64)
            if not (len(lo) == len(hi) and np.all(hi > lo) and np.all(lo[1:] >= hi[:-1])):
                raise ValueError(f"{path}: lo / hi must be sorted, non-empty and non-overlapping intervals")
            self.classes.append((k, lo, hi))
            logger.info(f"TokenTagger class {k}: {path}, {len(lo):,} spans, {int((hi - lo).sum()):,} tokens")

    def tags(self, a: int, b: int) -> np.ndarray:
        """uint8 tag of every global stream position in [a, b)."""
        out = np.zeros(b - a, dtype=np.uint8)
        for k, lo, hi in reversed(self.classes):  # earlier classes are written last, so they win overlaps
            i = int(np.searchsorted(hi, a, side="right"))
            j = int(np.searchsorted(lo, b, side="left"))
            for s, e in zip(lo[i:j].tolist(), hi[i:j].tolist()):
                out[max(s, a) - a:min(e, b) - a] = k
        return out


def token_stream_batches(stream: TokenStream, batch_size: int, rank: int, world_size: int,
                         state: Dict[str, Any], tagger: Optional[TokenTagger] = None,
                         relabel: Optional[Dict[int, np.ndarray]] = None, tag_mix: bool = False
                         ) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Yields ({'tokens': [b, L, 2], 'cu_seqlens': [...]}, state) for this rank; global batch = batch_size * world_size.
    With a tagger (unique-mode TokenStream only) the batch also holds 'tags' [b, L] uint8, the tag of every label.
    tag_mix: the stream is a MixedTokenStream whose second stream is a unique-mode TokenStream, and the tagger's
    positions are positions of that second stream (e.g. the unsafe docs mixed in at load time); sequences from the
    first stream are untagged.
    relabel {tag: token ids}: labels with that tag are replaced by ids[hash(global position) % len(ids)] (a fixed
    pseudo-random choice per position; inputs unchanged), e.g. a random city in place of a fact's answer.

    state["next_seq"] is the first global sequence of the next global batch; it advances by the global batch."""
    if tagger is not None and tag_mix:
        if not (isinstance(stream, MixedTokenStream) and isinstance(stream.second, TokenStream)
                and stream.second.mode == "unique"):
            raise ValueError("tag_mix needs a MixedTokenStream whose second stream is a unique-mode TokenStream")
    elif tagger is not None and not (isinstance(stream, TokenStream) and stream.mode == "unique"):
        raise ValueError("token tags need a single unique-mode TokenStream (global positions = stream positions)")
    global_bs = batch_size * world_size
    nxt = int(state["next_seq"])
    while True:
        first = nxt + rank * batch_size
        seqs = [stream.sequence(first + k) for k in range(batch_size)]
        batch = {"tokens": np.stack([s[0] for s in seqs]), "cu_seqlens": [s[1] for s in seqs]}
        if tagger is not None:
            L = stream.L  # labels of sequence i are stream positions i * L + 1 .. i * L + L
            if tag_mix:
                tags = []
                for k in range(batch_size):
                    second, j = stream.locate(first + k)
                    tags.append(tagger.tags(j * L + 1, j * L + L + 1) if second else np.zeros(L, np.uint8))
                batch["tags"] = np.stack(tags)
            else:
                batch["tags"] = np.stack([tagger.tags((first + k) * L + 1, (first + k) * L + L + 1)
                                          for k in range(batch_size)])
            for t, ids in (relabel or {}).items():
                b_idx, pos = np.nonzero(batch["tags"] == t)
                if len(pos):
                    g = (first + b_idx).astype(np.uint64) * np.uint64(L) + pos.astype(np.uint64) + np.uint64(1)
                    h = (g * np.uint64(2654435761)) % np.uint64(4294967296)
                    batch["tokens"][b_idx, pos, 1] = ids[(h % np.uint64(len(ids))).astype(np.int64)]
        nxt += global_bs
        yield batch, {"token_stream": True, "next_seq": nxt}


def init_token_stream_state() -> Dict[str, Any]:
    return {"token_stream": True, "next_seq": 0}


class PinnedPrefetcher:
    """Runs a token_stream_batches iterator `depth` batches ahead in a background thread.

    Each batch dict gains pinned CPU tensors 'inputs_pinned' / 'labels_pinned' [b, L] (int64), 'cu_seqlens_flat'
    (int32 document boundaries over the flattened b * L tokens, as flash-attn varlen expects) and 'max_seqlen' (and
    'tags_pinned' [b, L] uint8 if the batch has 'tags'), so the training loop can copy them to the GPU with
    non_blocking=True instead of synchronizing with it every step.
    Batches and states come out in exactly the order of the wrapped iterator."""

    def __init__(self, it: Iterator[Tuple[Dict[str, Any], Dict[str, Any]]], depth: int = 2):
        import queue
        import threading
        import torch

        self._torch = torch
        self._it = it
        self._q = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self._thread = threading.Thread(target=self._run, name="token-stream-prefetch", daemon=True)
        self._thread.start()

    def _prepare(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        torch = self._torch
        toks = batch["tokens"]
        L = toks.shape[1]
        flat, max_len = [0], 0
        for b, cu in enumerate(batch["cu_seqlens"]):
            for i in range(1, len(cu)):
                flat.append(b * L + cu[i])
                max_len = max(max_len, cu[i] - cu[i - 1])
        batch["inputs_pinned"] = torch.from_numpy(np.ascontiguousarray(toks[:, :, 0], dtype=np.int64)).pin_memory()
        batch["labels_pinned"] = torch.from_numpy(np.ascontiguousarray(toks[:, :, 1], dtype=np.int64)).pin_memory()
        batch["cu_seqlens_flat"] = torch.tensor(flat, dtype=torch.int32).pin_memory()
        batch["max_seqlen"] = int(max_len)
        if "tags" in batch:
            batch["tags_pinned"] = torch.from_numpy(np.ascontiguousarray(batch["tags"])).pin_memory()
        return batch

    def _put(self, item) -> bool:
        import queue
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        if self._device is not None:
            self._torch.cuda.set_device(self._device)
        try:
            for batch, state in self._it:
                if not self._put((self._prepare(batch), state)):
                    return
        except BaseException as e:  # surfaced to the training loop when it asks for this batch
            self._put(e)

    def __iter__(self):
        return self

    def __next__(self):
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self._stop.set()

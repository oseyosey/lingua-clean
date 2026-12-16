"""Tags on the mixed-in stream of a MixedTokenStream (unlearn.tag_stream=mix): run with python -m pytest tests/ or
python tests/test_token_stream_tag_mix.py."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lingua.token_stream import MixedTokenStream, TokenStream, TokenTagger, token_stream_batches  # noqa: E402

L = 16


def write_stream(d, doc_lens, base):
    """Token value = base + stream position, so every label identifies its stream and position."""
    os.makedirs(d)
    n = int(sum(doc_lens))
    (base + np.arange(n + L, dtype=np.uint32)).tofile(os.path.join(d, "tokens.bin"))
    np.save(os.path.join(d, "doc_offsets.npy"), np.concatenate([[0], np.cumsum(doc_lens)]).astype(np.int64))
    return n


def build(tmp, ratio):
    rng = np.random.default_rng(0)
    n1 = write_stream(f"{tmp}/main", rng.integers(5, 60, 400), 0)
    lens2 = rng.integers(5, 60, 300)
    n2 = write_stream(f"{tmp}/mix", lens2, 10_000_000)
    offs2 = np.concatenate([[0], np.cumsum(lens2)])
    # tag every 3rd doc of the mix stream as class 1, every 7th as class 2 (class 1 wins overlaps)
    for k, step in ((1, 3), (2, 7)):
        pos = np.arange(0, len(lens2), step)
        np.savez(f"{tmp}/c{k}.npz", lo=offs2[pos], hi=offs2[pos + 1])
    main = TokenStream(f"{tmp}/main", "unique", n1 - L, L)
    mix = TokenStream(f"{tmp}/mix", "unique", n2 - L, L)
    return MixedTokenStream(main, mix, ratio), TokenTagger([f"{tmp}/c1.npz", f"{tmp}/c2.npz"]), offs2


def expected_tag(mix_pos, offs2):
    d = np.searchsorted(offs2, mix_pos, side="right") - 1
    return np.where(d % 3 == 0, 1, np.where(d % 7 == 0, 2, 0))


def test_tags_follow_mixed_in_positions():
    with tempfile.TemporaryDirectory() as tmp:
        stream, tagger, offs2 = build(tmp, 0.25)
        batches = token_stream_batches(stream, 4, 0, 2, {"next_seq": 0}, tagger=tagger, tag_mix=True)
        n_mix = n_tagged = 0
        for _ in range(20):
            batch, _ = next(batches)
            labels, tags = batch["tokens"][:, :, 1], batch["tags"]
            from_mix = labels >= 10_000_000
            assert (from_mix.all(1) | (~from_mix).all(1)).all()  # whole sequences come from one stream
            assert (tags[~from_mix] == 0).all()  # main-stream sequences untagged
            pos = labels[from_mix] - 10_000_000  # each label's position in the mix stream
            assert np.array_equal(tags[from_mix], expected_tag(pos, offs2))
            n_mix += from_mix.any(1).sum()
            n_tagged += (tags > 0).sum()
        assert n_mix > 0 and n_tagged > 0


def test_tag_mix_rejects_plain_stream():
    with tempfile.TemporaryDirectory() as tmp:
        stream, tagger, _ = build(tmp, 0.25)
        try:
            next(token_stream_batches(stream.first, 4, 0, 1, {"next_seq": 0}, tagger=tagger, tag_mix=True))
        except ValueError:
            pass
        else:
            raise AssertionError("tag_mix on an unmixed stream should fail")
        try:  # without tag_mix a mixed stream still can't be tagged
            next(token_stream_batches(stream, 4, 0, 1, {"next_seq": 0}, tagger=tagger))
        except ValueError:
            pass
        else:
            raise AssertionError("tags on a mixed stream without tag_mix should fail")


if __name__ == "__main__":
    test_tags_follow_mixed_in_positions()
    test_tag_mix_rejects_plain_stream()
    print("ok")

"""One part out of a song: the pieces, how the cards share them, and what a caller may ask for."""

import threading
import time

import numpy as np
import pytest

import music_parts


@pytest.mark.parametrize("seconds", [3, 24, 26, 27, 100.5, 224])
def test_the_pieces_cover_the_song_and_come_back_as_it_was(seconds):
    rate = 1000
    song = np.random.default_rng(1).normal(size=(2, int(seconds * rate))).astype(np.float32)
    spans = music_parts.pieces(song.shape[1], rate)
    assert spans[0][0] == 0 and spans[-1][1] == song.shape[1]
    back = music_parts.joined([(start, song[:, start:end]) for start, end in reversed(spans)], song.shape[1], rate)
    np.testing.assert_allclose(back, song, atol=1e-5)


def test_every_card_takes_part_and_the_order_stays():
    both = threading.Barrier(2, timeout=5)
    met = threading.local()

    def run(device, item):
        if not getattr(met, "yes", False):
            both.wait()
            met.yes = True
        time.sleep(0.01)
        return item * 10

    results, used = music_parts.on_every_card([1, 2, 3, 4, 5, 6], ["cuda:0", "cuda:1"], run)
    assert results == [10, 20, 30, 40, 50, 60]
    assert sorted(used) == ["cuda:0", "cuda:1"]


def test_a_full_card_leaves_its_piece_to_the_other():
    def run(device, item):
        if device == "cuda:1":
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        return item

    results, used = music_parts.on_every_card([1, 2, 3], ["cuda:0", "cuda:1"], run)
    assert results == [1, 2, 3] and used == ["cuda:0"]
    results, used = music_parts.on_every_card([1, 2, 3], ["cuda:1"], run)
    assert results == [1, 2, 3] and used == ["cpu"]


def test_a_real_fault_is_not_hidden():
    def run(device, item):
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        music_parts.on_every_card([1, 2], ["cuda:0"], run)

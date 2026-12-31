"""Which words are the hook, from made-up lyrics (nothing is transcribed or downloaded here)."""

import numpy as np

from djai import words

BAR = 2.0
BARS = [np.arange(5) * BAR / 4 + i * BAR for i in range(40)]


def sing(*lines):
    """(bar, text) lines, one word every quarter second."""
    return [(bar * BAR + 0.25 * i, bar * BAR + 0.25 * i + 0.2, w) for bar, text in lines for i, w in enumerate(text.split())]


SONG = sing((4, "I walked along the river bank alone"), (6, "nobody ever knew my hidden name"), (8, "carry me over the water tonight"),
            (14, "seven winters came and went away"), (16, "nothing in the garden seemed to grow"),
            (18, "Carry me, over the water tonight!"), (28, "carry me over the water tonight"))


def test_the_line_that_returns_is_the_hook():
    h = words.hook(SONG, BARS)
    assert all(h[b] == 1 for b in (8, 18, 28))
    assert all(h[b] == 0 for b in (4, 6, 14, 16, 0, 35))


def test_a_line_sung_twice_in_a_row_is_not_a_return():
    once = sing((4, "round and round we go again"), (6, "round and round we go again"), (12, "a b c d e f g h"), (14, "k l m n o p q r"))
    assert words.hook(once, BARS) is None


def test_the_title_marks_the_chorus_even_when_nothing_repeats_word_for_word():
    song = sing((4, "I walked along the river bank alone"), (10, "somewhere on a silver highway darling"),
                (16, "nothing in the garden seemed to grow"), (22, "down that old silver highway home"))
    h = words.hook(song, BARS, "Some Band - Silver Highway (Official Video).mp3")
    assert h[10] == 1 and h[22] == 1 and h[4] == 0 and h[16] == 0


def test_file_names_give_up_their_title():
    assert words.title_words("the_great_gatsby_03_Young_and_Beautiful.mp3") >= {"young", "beautiful"}
    assert words.title_words("Someone - Fly (Radio Edit).mp3") == {"fly"}
    assert words.title_words("") == set()


def test_no_words_is_no_opinion():
    assert words.hook([], BARS, "Fly") is None
    assert words.listen(np.zeros((2, 44100), np.float32), 44100) == []  # tests run without models


def test_other_alphabets_count_as_words():
    song = sing((4, "мы шли по берегу реки одни"), (8, "унеси меня за синее море"), (20, "унеси меня за синее море"), (24, "и ничего не росло в саду"))
    h = words.hook(song, BARS)
    assert h[8] == 1 and h[20] == 1 and h[4] == 0


def test_words_where_nobody_sings_are_dropped():
    rate = 16000
    y = np.zeros(10 * rate, np.float32)
    y[2 * rate : 6 * rate] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(4 * rate) / rate)
    said = [(0.5, 0.9, "thanks"), (2.0, 2.4, "hold"), (5.8, 6.3, "on"), (8.0, 8.5, "you")]
    assert [w for _, _, w in words.really_sung(said, y, rate)] == ["hold", "on"]
    assert words.really_sung(said, y[:0], rate) == []

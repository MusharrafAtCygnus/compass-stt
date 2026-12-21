from compass_stt.data.text import sentences_from_text
from compass_stt.metrics import wer
from compass_stt.normalizers import EnglishTextNormalizer


def test_normalizer():
    n = EnglishTextNormalizer()
    assert n("Hello, Mr. Smith!") == "hello mister smith"
    assert n("twenty-five") == n("25")
    assert n("one two three") == n("123")
    assert n("It was nineteen ninety.") == "it was 1990"
    assert n("I can't") == "i can not"
    assert n("The colour GREY") == "the color gray"


def test_wer():
    m = wer(["the cat sat on the mat"], ["the cat sit on mat"])
    assert m["substitutions"] == 1 and m["deletions"] == 1 and m["insertions"] == 0
    assert abs(m["wer"] - 2 / 6) < 1e-9
    assert wer(["a b"], ["a b"])["wer"] == 0


def test_sentence_extraction():
    text = "*** START OF THIS EBOOK ***\n\nIt was a dark night. The rain fell hard on the old roof!\n\nCHAPTER I\n"
    s = sentences_from_text(text)
    assert "It was a dark night." in s
    assert "The rain fell hard on the old roof!" in s

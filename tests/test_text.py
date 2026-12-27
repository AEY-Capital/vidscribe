from vidscribe.cli import group_paragraphs, parse_time, srt_time, to_srt, ts, vtt_to_lines


def test_ts():
    assert ts(5) == "0:05"
    assert ts(125) == "2:05"
    assert ts(3725) == "1:02:05"


def test_parse_time():
    assert parse_time("8:33") == 513
    assert parse_time("1:00:00") == 3600
    assert parse_time("42") == 42


def test_vtt_rolling_window_is_deduplicated(tmp_path):
    vtt = tmp_path / "x.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\nhello world\n\n"
        "00:00:03.000 --> 00:00:05.000\nhello world\nthis is a test\n\n"
        "00:00:05.000 --> 00:00:07.000\nthis is a test\n<c>final</c> line\n",
        encoding="utf8",
    )
    assert vtt_to_lines(vtt) == [(1, "hello world"), (3, "this is a test"), (5, "final line")]


def test_group_paragraphs_breaks_on_sentence_end():
    lines = [(0, "First."), (31, "Second sentence."), (40, "Third")]
    assert group_paragraphs(lines, every=30) == [(0, "First. Second sentence."), (40, "Third")]


def test_srt():
    assert srt_time(3661.0425) == "01:01:01,042"
    assert to_srt([{"start": 0, "end": 1.5, "text": "Hi"}, {"start": 2, "end": 3, "text": "there"}]) == (
        "1\n00:00:00,000 --> 00:00:01,500\nHi\n\n2\n00:00:02,000 --> 00:00:03,000\nthere\n")

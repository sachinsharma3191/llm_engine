"""History files: append, read back, rotate by size, and survive a torn last line."""

import pytest

from custom_lllm_infereence_engine.observability.recorder import HistoryRecorder


def test_samples_read_back_oldest_first_with_the_limit_applied(tmp_path):
    recorder = HistoryRecorder(tmp_path, "backend")
    for index in range(5):
        recorder.append({"t": float(index), "layer": "backend"})
    assert [row["t"] for row in recorder.read_last(3)] == [2.0, 3.0, 4.0]
    assert len(recorder.read_last(100)) == 5


def test_a_missing_file_reads_as_no_samples(tmp_path):
    assert HistoryRecorder(tmp_path, "gateway").read_last(10) == []


def test_rotation_keeps_one_older_file_and_reads_across_both(tmp_path):
    recorder = HistoryRecorder(tmp_path, "backend", max_bytes=1024)
    filler = "x" * 200
    for index in range(20):
        recorder.append({"t": float(index), "pad": filler})
    assert (tmp_path / "backend.jsonl.1").exists()
    rows = recorder.read_last(100)
    # Older samples may be gone, but what remains is contiguous and ends at the newest.
    times = [row["t"] for row in rows]
    assert times[-1] == 19.0
    assert times == sorted(times)
    assert times == [times[0] + i for i in range(len(times))]


def test_a_torn_last_line_is_skipped_not_fatal(tmp_path):
    recorder = HistoryRecorder(tmp_path, "backend")
    recorder.append({"t": 1.0})
    with recorder.path.open("a", encoding="utf-8") as handle:
        handle.write('{"t": 2.0, "partial')
    recorder.append({"t": 3.0})
    assert [row["t"] for row in recorder.read_last(10)] == [1.0, 3.0]


def test_non_object_lines_are_ignored(tmp_path):
    recorder = HistoryRecorder(tmp_path, "backend")
    recorder.path.write_text('[1, 2]\n"text"\n{"t": 5.0}\n', encoding="utf-8")
    assert recorder.read_last(10) == [{"t": 5.0}]


def test_unknown_layers_and_bad_limits_are_refused(tmp_path):
    with pytest.raises(ValueError):
        HistoryRecorder(tmp_path, "database")
    with pytest.raises(ValueError):
        HistoryRecorder(tmp_path, "backend", max_bytes=10)
    recorder = HistoryRecorder(tmp_path, "backend")
    with pytest.raises(ValueError):
        recorder.read_last(0)
    with pytest.raises(ValueError):
        recorder.read_last(10_000)

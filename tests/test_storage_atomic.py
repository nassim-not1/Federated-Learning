from d4.storage.atomic import atomic_write
from d4.storage.paths import resolve_user_path


def test_atomic_write_replaces_destination_only_after_complete_write(tmp_path):
    destination = tmp_path / "result.bin"
    destination.write_bytes(b"old")

    def failing_writer(stream):
        stream.write(b"partial")
        raise RuntimeError("disk write interrupted")

    try:
        atomic_write(destination, failing_writer)
    except RuntimeError:
        pass
    else:
        raise AssertionError("The failing writer should propagate its exception.")

    assert destination.read_bytes() == b"old"
    assert list(tmp_path.glob(".result.bin.*.tmp")) == []


def test_relative_storage_paths_resolve_from_user_home(monkeypatch, tmp_path):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    assert resolve_user_path("d4-results") == tmp_path / "d4-results"
    assert resolve_user_path(tmp_path / "absolute") == tmp_path / "absolute"

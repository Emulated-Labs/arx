"""arx pull --snapshots: every submission as it was sent, from a box judge's pulled state or a Modal
judge's volume, unpacked so it can be graded again."""

from __future__ import annotations

import asyncio
import hashlib
import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from modal.volume import FileEntry, FileEntryType

from arx import judges, runs, volume_fetch
from arx.judges import VolumeFile
from arx.settings import Settings

MODAL_JUDGE = {"judge": {"location": "modal", "app": "arx-judge-x"}}


class FakeVolume:
    """A Modal judge's state volume as `arx pull` reads it (judges.fetch_volume_pass): each path's
    copies in the order they are read (a folder's are {name: bytes}), the last one read again
    once the others are used up, and errors to give for a path before any copy. A path with
    neither is not on the volume. Every path asked for is kept in `asked`, in order."""

    def __init__(
        self,
        copies: dict[str, list[bytes | dict[str, bytes]]],
        errors: dict[str, list[str]] | None = None,
    ) -> None:
        self.copies = copies
        self.errors = errors or {}
        self.asked: list[str] = []
        self.passes = 0

    def fetch(
        self,
        volume: str,
        wanted: list[VolumeFile],
        settings: Settings | None,
    ) -> dict[str, str]:
        assert volume == "arx-judge-x-state"
        self.passes += 1
        results = {}
        for item in wanted:
            self.asked.append(item.remote)
            results[item.remote] = self.read(item)
        return results

    def read(self, item: VolumeFile) -> str:
        if self.errors.get(item.remote):
            return self.errors[item.remote].pop(0)
        if item.remote not in self.copies:
            return f"FileNotFoundError: {item.remote}"

        copies = self.copies[item.remote]
        copy = copies.pop(0) if len(copies) > 1 else copies[0]
        if isinstance(copy, dict):
            item.local.mkdir(parents=True, exist_ok=True)
            for name, data in copy.items():
                (item.local / name).write_bytes(data)
        else:
            item.local.parent.mkdir(parents=True, exist_ok=True)
            item.local.write_bytes(copy)
        return ""

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeVolume:
        monkeypatch.setattr(judges, "fetch_volume_pass", self.fetch)
        return self


def parts_of(data: bytes, size: int = 2048) -> dict[str, bytes]:
    """An upload's parts as the judge keeps them: part-00000, part-00001, ..."""
    return {
        f"part-{index // size:05d}": data[index : index + size]
        for index in range(0, len(data), size)
    }


def snapshot_bytes(files: dict[str, bytes], compress: bool = True) -> bytes:
    """A snapshot as submit makes it: paths relative to /, gzipped unless told otherwise."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz" if compress else "w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_a_snapshot_unpacks_from_one_file_or_from_its_parts(tmp_path: Path) -> None:
    whole = tmp_path / "snapshot.tar.gz"
    whole.write_bytes(snapshot_bytes({"app/lat/README.md": b"one"}))
    runs.unpack_snapshot(whole, tmp_path / "from-file")

    data = snapshot_bytes({"app/lat/model.bin": b"x" * 5000}, compress=False)
    parts = tmp_path / "snapshot.parts"
    parts.mkdir()
    for index in range(0, len(data), 2048):
        (parts / f"part-{index // 2048:05d}").write_bytes(data[index : index + 2048])
    runs.unpack_snapshot(parts, tmp_path / "from-parts")

    assert (tmp_path / "from-file" / "app/lat/README.md").read_bytes() == b"one"
    assert (tmp_path / "from-parts" / "app/lat/model.bin").read_bytes() == b"x" * 5000


def test_a_box_judges_snapshots_come_from_its_pulled_state(tmp_path: Path) -> None:
    stored = tmp_path / "judge/state/r1/a1/s0001"
    stored.mkdir(parents=True)
    (stored / "snapshot.tar.gz").write_bytes(snapshot_bytes({"app/lat/core.py": b"print()"}))
    record = {"judge": {"location": "box"}}
    submissions = [{"run": "r1", "agent": "a1", "id": "s0001"}]

    runs.pull_snapshots(record, submissions, tmp_path, settings=None)

    target = tmp_path / "submissions/a1/s0001"
    assert (target / "snapshot.tar.gz").is_file()
    assert (target / "files/app/lat/core.py").read_bytes() == b"print()"


def test_a_modal_judges_snapshot_falls_back_to_its_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = snapshot_bytes({"app/lat/a.py": b"a"})
    folder = "/r1/a1/s0002/snapshot.parts"
    volume = FakeVolume({folder: [{"part-00000": data}]}).install(monkeypatch)
    submission = {"run": "r1", "agent": "a1", "id": "s0002"}

    pulled = runs.pull_snapshots(MODAL_JUDGE, [submission], tmp_path, settings=None)

    target = tmp_path / "submissions/a1/s0002"
    assert volume.asked == ["/r1/a1/s0002/snapshot.tar.gz", folder]
    assert pulled.missing == {}
    assert (target / "snapshot.parts/part-00000").read_bytes() == data
    assert (target / "files/app/lat/a.py").read_bytes() == b"a"


def test_a_modal_snapshot_is_fetched_again_until_its_sha256_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = snapshot_bytes({"app/lat/a.py": b"a" * 4000})

    # The first copy has the right size but a block cut short and left zeros, as
    # `modal volume get` was seen to leave one.
    corrupt = data[:100] + bytes(len(data) - 100)
    path = "/r1/a1/s0001/snapshot.tar.gz"
    volume = FakeVolume({path: [corrupt, data]}).install(monkeypatch)
    digest = hashlib.sha256(data).hexdigest()
    submission = {"run": "r1", "agent": "a1", "id": "s0001", "sha256": digest}

    pulled = runs.pull_snapshots(MODAL_JUDGE, [submission], tmp_path, settings=None)

    target = tmp_path / "submissions/a1/s0001"
    assert volume.asked == [path, path]
    assert pulled.missing == {}
    assert (target / "snapshot.tar.gz").read_bytes() == data
    assert (target / "files/app/lat/a.py").read_bytes() == b"a" * 4000


def test_a_snapshot_that_never_matches_is_missing_and_not_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = snapshot_bytes({"app/lat/a.py": b"a"})
    volume = FakeVolume({"/r1/a1/s0001/snapshot.tar.gz": [bytes(len(data))]})
    volume.install(monkeypatch)
    digest = hashlib.sha256(data).hexdigest()
    submission = {"run": "r1", "agent": "a1", "id": "s0001", "sha256": digest}

    pulled = runs.pull_snapshots(MODAL_JUDGE, [submission], tmp_path, settings=None)

    target = tmp_path / "submissions/a1/s0001"
    assert list(pulled.missing) == ["s0001"]
    assert "no intact copy" in pulled.missing["s0001"]
    assert len(volume.asked) == runs.SNAPSHOT_TRIES
    assert not (target / "snapshot.tar.gz").exists()
    assert not (target / "files/app").exists()
    with pytest.raises(RuntimeError, match="1 of the files"):
        runs.report_pulls([pulled], tmp_path)


def test_a_snapshot_in_parts_is_checked_as_one_upload(tmp_path: Path) -> None:
    data = snapshot_bytes({"app/lat/model.bin": b"x" * 5000}, compress=False)
    parts = tmp_path / "snapshot.parts"
    parts.mkdir()
    for index in range(0, len(data), 2048):
        (parts / f"part-{index // 2048:05d}").write_bytes(data[index : index + 2048])

    assert runs.snapshot_sha256(parts) == hashlib.sha256(data).hexdigest()


def write_parts(folder: Path, data: bytes, size: int = 2048) -> None:
    """An upload's parts written into `folder`, as the judge keeps them."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, part in parts_of(data, size).items():
        (folder / name).write_bytes(part)


def test_a_snapshot_in_parts_with_one_bad_part_is_fetched_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = snapshot_bytes({"app/lat/model.bin": b"x" * 5000}, compress=False)

    # The first copy's middle part has the right size and the wrong bytes.
    bad = {**parts_of(data), "part-00001": bytes(2048)}
    folder = "/r1/a1/s0001/snapshot.parts"
    volume = FakeVolume({folder: [bad, parts_of(data)]}).install(monkeypatch)
    digest = hashlib.sha256(data).hexdigest()
    submission = {
        "run": "r1",
        "agent": "a1",
        "id": "s0001",
        "sha256": digest,
        "size_bytes": len(data),
    }

    pulled = runs.pull_snapshots(MODAL_JUDGE, [submission], tmp_path, settings=None)

    target = tmp_path / "submissions/a1/s0001"
    assert volume.asked.count(folder) == 2
    assert pulled.missing == {}
    assert runs.snapshot_sha256(target / "snapshot.parts") == digest
    assert (target / "files/app/lat/model.bin").read_bytes() == b"x" * 5000


def test_a_snapshot_already_pulled_intact_is_not_fetched_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = snapshot_bytes({"app/lat/a.py": b"a"})
    target = tmp_path / "submissions/a1/s0001"
    target.mkdir(parents=True)
    (target / "snapshot.tar.gz").write_bytes(data)
    volume = FakeVolume({}).install(monkeypatch)
    digest = hashlib.sha256(data).hexdigest()
    submission = {"run": "r1", "agent": "a1", "id": "s0001", "sha256": digest}

    pulled = runs.pull_snapshots(MODAL_JUDGE, [submission], tmp_path, settings=None)

    assert volume.asked == []
    assert (pulled.expected, pulled.already_here, pulled.missing) == (1, 1, {})
    assert (target / "files/app/lat/a.py").read_bytes() == b"a"


def test_a_snapshot_that_changes_after_its_check_is_not_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = snapshot_bytes({"app/lat/model.bin": b"x" * 5000}, compress=False)
    stored = tmp_path / "judge/state/r1/a1/s0001/snapshot.parts"
    write_parts(stored, data)
    unpack = runs.unpack_snapshot

    def unpack_then_spoil(snapshot: Path, files: Path) -> None:
        unpack(snapshot, files)
        (snapshot / "part-00002").write_bytes(b"\0" * len((snapshot / "part-00002").read_bytes()))

    monkeypatch.setattr(runs, "unpack_snapshot", unpack_then_spoil)
    record = {"judge": {"location": "box"}}
    digest = hashlib.sha256(data).hexdigest()
    submission = {"run": "r1", "agent": "a1", "id": "s0001", "sha256": digest}

    pulled = runs.pull_snapshots(record, [submission], tmp_path, settings=None)

    target = tmp_path / "submissions/a1/s0001"
    assert list(pulled.missing) == ["s0001"]
    assert not (target / "snapshot.parts").exists()
    assert not (target / "files").exists()


class FakeModalVolume:
    """What arx.volume_fetch reads of a modal.Volume: a file by its path, and a folder's listing."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.listed: list[str] = []
        self.read_file_into_fileobj = SimpleNamespace(aio=self.read)
        self.listdir = SimpleNamespace(aio=self.list)

    async def read(self, path: str, handle: io.BufferedWriter) -> int:
        if path not in self.files:
            raise FileNotFoundError(path)
        return handle.write(self.files[path])

    async def list(self, path: str, recursive: bool = False) -> list[FileEntry]:
        self.listed.append(path)
        prefix = path.strip("/") + "/"
        return [
            FileEntry(path=name.lstrip("/"), type=FileEntryType.FILE, mtime=0, size=len(data))
            for name, data in self.files.items()
            if name.lstrip("/").startswith(prefix)
        ]


def test_the_volume_fetch_reads_files_by_path_and_lists_only_folders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file is read with no listing (the call Modal rate-limits), a folder from one listing,
    and each item's error comes back by its path while the others still arrive."""
    volume = FakeModalVolume(
        {
            "/r1/a1/s0001/report.json": b"{}",
            "/r1/a1/s0002/snapshot.parts/part-00000": b"one",
            "/r1/a1/s0002/snapshot.parts/part-00001": b"two",
        }
    )
    monkeypatch.setattr(volume_fetch.modal.Volume, "from_name", lambda name: volume)
    request = {
        "volume": "arx-judge-x-state",
        "items": [
            {"remote": "/r1/a1/s0001/report.json", "local": str(tmp_path / "s0001/report.json")},
            {"remote": "/r1/a1/s0003/report.json", "local": str(tmp_path / "s0003/report.json")},
            {
                "remote": "/r1/a1/s0002/snapshot.parts",
                "local": str(tmp_path / "s0002/snapshot.parts"),
                "folder": True,
            },
        ],
    }

    errors = asyncio.run(volume_fetch.fetch_all(request))

    assert errors["/r1/a1/s0001/report.json"] == ""
    assert errors["/r1/a1/s0002/snapshot.parts"] == ""
    assert judges.missing_on_volume(errors["/r1/a1/s0003/report.json"])
    assert volume.listed == ["/r1/a1/s0002/snapshot.parts"]
    assert (tmp_path / "s0001/report.json").read_bytes() == b"{}"
    assert (tmp_path / "s0002/snapshot.parts/part-00001").read_bytes() == b"two"
    assert not (tmp_path / "s0003/report.json").exists()
    assert not [path for path in tmp_path.rglob("*") if "partial" in path.name]

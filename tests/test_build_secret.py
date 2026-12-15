import json
import shutil
import stat
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from arx import images, judges
from arx.box import LocalBox
from arx.models import build_token, hf_token
from arx.settings import Settings
from arx.task import load_task

FIXTURE = Path(__file__).parent / "fixture_task"
TOKEN = "hf_FakeTokenForTestsOnly0123456789abcdef"
ASKS = "FROM python:3.12-slim\nRUN --mount=type=secret,id=hf_token true\n"


@pytest.fixture
def no_hub_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No token anywhere on this machine; returns where `hf auth login` would save one."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hub"))
    monkeypatch.setenv("ARX_HOME", str(tmp_path / "arx-home"))
    return tmp_path / "hub" / "token"


def test_the_token_is_hf_token_else_the_one_the_hub_saved(
    no_hub_login: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert hf_token() is None

    no_hub_login.parent.mkdir(parents=True)
    no_hub_login.write_text(f"{TOKEN}\n")
    assert hf_token() == TOKEN

    monkeypatch.setenv("HF_TOKEN", "hf_FromTheShell")
    assert hf_token() == "hf_FromTheShell"


def test_only_a_dockerfile_that_asks_for_the_secret_gets_the_token(
    tmp_path: Path,
    no_hub_login: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asks = tmp_path / "asks" / "Dockerfile"
    plain = tmp_path / "plain" / "Dockerfile"
    for path, text in ((asks, ASKS), (plain, "FROM python:3.12-slim\n")):
        path.parent.mkdir()
        path.write_text(text)

    assert build_token(asks) is None
    assert "has no Hugging Face token" in capsys.readouterr().out

    monkeypatch.setenv("HF_TOKEN", TOKEN)
    assert build_token(asks) == TOKEN
    assert build_token(plain) is None
    assert build_token(tmp_path / "missing" / "Dockerfile") is None


class FakeBuild:
    """Stands in for `docker build`: keeps the command and the secret file as the build saw it."""

    def __init__(self, fails: bool = False) -> None:
        self.fails = fails
        self.command = ""
        self.secret_text: str | None = None
        self.secret_mode: int | None = None

    def run(self, argv: list[str], check: bool) -> SimpleNamespace:
        self.command = argv[-1]
        if "src=" in self.command:
            secret_path = Path(self.command.split("src=")[1].split()[0])
            self.secret_text = secret_path.read_text()
            self.secret_mode = stat.S_IMODE(secret_path.stat().st_mode)
        if self.fails:
            raise subprocess.CalledProcessError(1, argv)
        return SimpleNamespace(returncode=0)


def build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dockerfile_text: str,
    fails: bool = False,
) -> FakeBuild:
    dockerfile = tmp_path / "context" / "Dockerfile"
    dockerfile.parent.mkdir(exist_ok=True)
    dockerfile.write_text(dockerfile_text)
    fake = FakeBuild(fails)
    monkeypatch.setattr(
        images,
        "subprocess",
        SimpleNamespace(run=fake.run, CalledProcessError=subprocess.CalledProcessError),
    )
    monkeypatch.setattr(images, "image_exists", lambda box, image: False)
    images.build_image(LocalBox(), "arx-t-environment:abc", "/box/context", dockerfile)
    return fake


def secret_files(tmp_path: Path) -> list[Path]:
    return list((tmp_path / "arx-home").rglob("build-secret.*"))


@pytest.mark.usefixtures("no_hub_login")
def test_a_box_build_gets_the_token_as_a_secret_file_never_as_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)

    fake = build(tmp_path, monkeypatch, ASKS)

    assert fake.command.startswith("docker build --secret id=hf_token,src=")
    assert TOKEN not in fake.command
    assert (fake.secret_text, fake.secret_mode) == (TOKEN, 0o600)
    assert secret_files(tmp_path) == []


@pytest.mark.usefixtures("no_hub_login")
def test_the_secret_file_goes_when_the_build_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)

    with pytest.raises(subprocess.CalledProcessError):
        build(tmp_path, monkeypatch, ASKS, fails=True)

    assert secret_files(tmp_path) == []


@pytest.mark.usefixtures("no_hub_login")
def test_without_a_token_or_a_dockerfile_that_asks_there_is_no_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_token = build(tmp_path, monkeypatch, ASKS)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    not_asked = build(tmp_path, monkeypatch, "FROM python:3.12-slim\n")

    for fake in (without_token, not_asked):
        assert fake.command == "docker build -t arx-t-environment:abc /box/context"
    assert not (tmp_path / "arx-home" / "local-box" / "tools").exists()


def deploy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dockerfile_text: str) -> list[dict]:
    """ensure_modal_judge for a Modal copy of the fixture task, every Modal call recorded."""
    task_dir = tmp_path / "task"
    shutil.copytree(FIXTURE, task_dir)
    (task_dir / "environment" / "Dockerfile").write_text(dockerfile_text)
    config = task_dir / "task.toml"
    config.write_text(config.read_text().replace('location = "box"', 'location = "modal"'))
    calls: list[dict] = []

    def fake_modal(
        settings: Settings,
        *args: str,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        call = {"args": args, "env": extra_env or {}}
        if "--from-json" in args:
            contents = Path(args[args.index("--from-json") + 1])
            call["contents"] = json.loads(contents.read_text())
        calls.append(call)
        return "[]"

    monkeypatch.setattr(judges, "_modal", fake_modal)
    monkeypatch.setattr(judges, "_web_url", lambda app_name, settings: "https://judge")
    judges.ensure_modal_judge(load_task(task_dir), Settings())
    return calls


@pytest.mark.usefixtures("no_hub_login")
def test_a_modal_judge_build_gets_the_named_secret_only_with_a_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_token = deploy(tmp_path / "first", monkeypatch, ASKS)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    with_token = deploy(tmp_path / "second", monkeypatch, ASKS)

    stored = [call for call in with_token if call["args"][:2] == ("secret", "create")]
    deployed = [call for call in with_token if call["args"][0] == "deploy"]
    assert stored[-1]["args"][2] == "arx-hf-token" and "--force" in stored[-1]["args"]
    assert stored[-1]["contents"] == {"HF_TOKEN": TOKEN}
    assert all(TOKEN not in " ".join(call["args"]) for call in with_token)
    assert deployed[0]["env"]["ARX_BUILD_SECRET"] == "arx-hf-token"
    assert TOKEN not in json.dumps(deployed[0]["env"])

    assert not any("arx-hf-token" in call["args"] for call in without_token)
    assert "ARX_BUILD_SECRET" not in without_token[-1]["env"]


@pytest.mark.usefixtures("no_hub_login")
def test_two_runs_started_together_deploy_one_judge_with_one_set_of_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the lock each run made its own tokens and wrote them to the app's secret, and the
    judge could come up holding the tokens of the run whose record was not the one saved."""
    task_dir = tmp_path / "task"
    shutil.copytree(FIXTURE, task_dir)
    config = task_dir / "task.toml"
    config.write_text(config.read_text().replace('location = "box"', 'location = "modal"'))
    task = load_task(task_dir)
    app_name = judges.modal_app_name(task)
    secrets_written: list[str] = []
    deploys: list[dict[str, str] | None] = []
    both_looked = threading.Barrier(2, timeout=2.0)

    def fake_modal(
        settings: Settings,
        *args: str,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        if args[:2] == ("app", "list"):
            # Hold the first look until the second run is looking too, which is the moment two
            # runs without a lock both decide to deploy. With the lock the wait runs out.
            try:
                both_looked.wait()
            except threading.BrokenBarrierError:
                pass
            listed = [{"description": app_name, "state": "deployed"}] if deploys else []
            return json.dumps(listed)
        if args[:2] == ("secret", "create") and args[2] == app_name:
            tokens = [word for word in args if word.startswith("ARX_JUDGE_SUBMIT_TOKEN=")]
            secrets_written.append(tokens[0])
        if args[0] == "deploy":
            deploys.append(extra_env)
        return "[]"

    monkeypatch.setattr(judges, "_modal", fake_modal)
    monkeypatch.setattr(judges, "_web_url", lambda app_name, settings: "https://judge")
    records: list[dict] = []

    def start_run() -> None:
        record = judges.ensure_modal_judge(task, Settings())
        records.append(record)

    runs = [threading.Thread(target=start_run) for _ in range(2)]
    for run in runs:
        run.start()
    for run in runs:
        run.join(timeout=20.0)

    assert len(records) == 2
    assert len(deploys) == 1
    assert records[0]["submit_token"] == records[1]["submit_token"]
    assert secrets_written == [f"ARX_JUDGE_SUBMIT_TOKEN={records[0]['submit_token']}"]

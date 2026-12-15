"""TPU tasks: [environment.tpu] as arx reads it, the machine that is the slice, what the box
reports of its chips, and what the run's container is given to drive them."""

import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from arx import runs
from arx.compose import compose_project
from arx.instances import EC2, GCE, BoxInfo, choose_instance_type, cloud_of, tpu_instance_type
from arx.modal_hosts import host_class_for
from arx.runs import BOX_AUTO, BOX_NEW, RunRequest, choose_box, launch_new_box
from arx.task import Task, Tpu, load_task
from arx.tpu import VBAR_SOCKET, VFIO_CONTAINER, BoxTpu, parse_probe, slice_for_run
from tests.test_task_and_compose import FIXTURE, make_plan

TPU_TABLES = """
[environment.tpu]
type = "v6e"
topology = "2x2"

[verifier.environment]
cpus = 2
memory_mb = 4096
"""

VERIFIER_TPU = """
[verifier.environment.tpu]
type = "v6e"
topology = "1x1"
"""

# What tpu.PROBE prints on a ct6e-standard-4t: the VFIO nodes, the VM's tpu-env metadata, then the
# vBar agent's socket as the box's setup has the agent make it.
PROBE_OUTPUT = """/dev/vfio/0
/dev/vfio/1
/dev/vfio/2
/dev/vfio/3
/dev/vfio/vfio
TPU-ENV
TPU_WORKER_ID: '0'
CONSUMER_PROJECT_ID: 'a-project'
ZONE: 'europe-west4-a'
TPU_RUNTIME_METRICS_PORTS: '8431,8432,8433,8434,8435,8436,8437,8438'
TPU_ACCELERATOR_TYPE: 'v6e-4'
TOPOLOGY: '2x2'
HOST_BOUNDS: '1,1,1'
CHIPS_PER_HOST_BOUNDS: '2,2,1'

VBAR-SOCKET
srwxrwxrwx
"""

SLICE = Tpu("v6e", "2x2")


def tpu_task(tmp_path: Path, tables: str = TPU_TABLES) -> Task:
    """The fixture task, asking for a TPU slice as well, and graded on Modal as a TPU task is."""
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    config = directory / "task.toml"
    config.write_text(config.read_text().replace('location = "box"', 'location = "modal"') + tables)
    return load_task(directory)


class ProbedBox:
    """A Compute Engine box that answers tpu.PROBE with `output`."""

    name = "box-1a2b"
    cloud = GCE

    def __init__(self, output: str = PROBE_OUTPUT) -> None:
        self.output = output

    def run(self, command: str, check: bool = True) -> SimpleNamespace:
        return SimpleNamespace(stdout=self.output, returncode=0)


def test_a_task_asks_for_a_tpu_slice_as_harbor_reads_it(tmp_path: Path) -> None:
    task = tpu_task(tmp_path)

    assert task.environment.tpu == SLICE
    assert (SLICE.chips, SLICE.accelerator_type) == (4, "v6e-4")
    assert task.verifier_resources.tpu is None and task.verifier_resources.cpus == 2
    assert load_task(FIXTURE).environment.tpu is None

    # Without a [verifier.environment] the judge gets the task's resources, less the TPU.
    inherited = tpu_task(tmp_path / "inherited", TPU_TABLES.split("[verifier.environment]")[0])
    assert inherited.verifier_resources.tpu is None
    assert inherited.verifier_resources.cpus == inherited.environment.cpus


@pytest.mark.parametrize(
    ("spelling", "topology", "slice_"),
    [
        ("Trillium", "2x2x1", Tpu("v6e", "2x2")),
        ("tpu-v6e-slice", "1x1", Tpu("v6e", "1x1")),
        ("v6e", "2X4", Tpu("v6e", "2x4")),
    ],
)
def test_harbors_spellings_of_a_slice_are_one_slice(
    tmp_path: Path,
    spelling: str,
    topology: str,
    slice_: Tpu,
) -> None:
    tables = TPU_TABLES.replace('"v6e"', f'"{spelling}"').replace('"2x2"', f'"{topology}"')

    assert tpu_task(tmp_path, tables).environment.tpu == slice_


@pytest.mark.parametrize(
    ("tables", "refusal"),
    [
        (TPU_TABLES.replace('"v6e"', '"v5p"'), "type must be one of"),
        (TPU_TABLES.replace('"2x2"', '"four"'), 'needs a topology such as "2x2"'),
        (TPU_TABLES + VERIFIER_TPU, "grading on a TPU is not built"),
        (TPU_TABLES.replace('type = "v6e"\n', ""), "type must be one of"),
    ],
)
def test_a_tpu_table_arx_cannot_serve_is_refused(
    tmp_path: Path,
    tables: str,
    refusal: str,
) -> None:
    with pytest.raises(ValueError, match=refusal):
        tpu_task(tmp_path, tables)


def test_a_task_asks_for_a_tpu_slice_or_for_gpus_and_is_graded_on_modal(tmp_path: Path) -> None:
    directory = tmp_path / "task"
    shutil.copytree(FIXTURE, directory)
    config = directory / "task.toml"
    text = config.read_text()
    config.write_text(text + TPU_TABLES)

    with pytest.raises(ValueError, match=r'needs \[judge\] location = "modal"'):
        load_task(directory)

    config.write_text(text.replace("[environment]\n", "[environment]\ngpus = 1\n") + TPU_TABLES)
    with pytest.raises(ValueError, match="a TPU slice or for GPUs, never both"):
        load_task(directory)


def test_a_slice_is_one_machine_type_on_compute_engine() -> None:
    assert tpu_instance_type(Tpu("v6e", "1x1")).name == "ct6e-standard-1t"
    assert tpu_instance_type(SLICE).name == "ct6e-standard-4t"
    assert tpu_instance_type(Tpu("v6e", "2x4")).name == "ct6e-standard-8t"
    assert cloud_of("ct6e-standard-4t") == GCE and tpu_instance_type(SLICE).cloud == GCE
    with pytest.raises(ValueError, match="the slices that are one machine are v6e 1x1, v6e 2x2"):
        tpu_instance_type(Tpu("v6e", "4x4"))

    # A task with no TPU never lands on a TPU machine for its 180 CPUs.
    with pytest.raises(ValueError, match="no listed instance type fits"):
        choose_instance_type(0, None, 150, 600)


def test_the_box_reports_its_slice() -> None:
    found = parse_probe(PROBE_OUTPUT)

    assert found.accelerator_type == "v6e-4" and found.chips == 4
    assert found.devices == (*(f"/dev/vfio/{chip}" for chip in range(4)), VFIO_CONTAINER)
    assert found.environment == {
        "TPU_SKIP_MDS_QUERY": "1",
        "TPU_ACCELERATOR_TYPE": "v6e-4",
        "TPU_WORKER_ID": "0",
        "TPU_WORKER_HOSTNAMES": "localhost",
        "TPU_HOST_BOUNDS": "1,1,1",
        "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1",
        "VBAR_CONTROL_SERVICE_URL": "unix:///run/tpu-plugin/vbar.sock",
        "TPU_RUNTIME_METRICS_PORTS": "8431,8432,8433,8434,8435,8436,8437,8438",
    }
    assert found.vbar_open
    assert parse_probe("\nTPU-ENV\n") is None

    # A VM whose metadata names no metrics ports gives libtpu none to open.
    no_ports = "\n".join(line for line in PROBE_OUTPUT.splitlines() if "METRICS" not in line)
    assert "TPU_RUNTIME_METRICS_PORTS" not in parse_probe(no_ports).environment


def test_a_run_takes_the_whole_slice_of_a_box_that_is_its_slice() -> None:
    held = {"record": {"run": "r1", "tpu": "v6e-4"}, "status": "running"}
    over = {"record": {"run": "r0", "tpu": "v6e-4"}, "status": "finished"}

    assert slice_for_run(ProbedBox(), SLICE, [over]).chips == 4
    with pytest.raises(RuntimeError, match="has no TPU chips"):
        slice_for_run(ProbedBox("\nTPU-ENV\n"), SLICE, [])
    with pytest.raises(RuntimeError, match="is a v6e-4 slice with 4 chips bound; the task asks"):
        slice_for_run(ProbedBox(), Tpu("v6e", "1x1"), [])
    with pytest.raises(RuntimeError, match="slice is held by r1"):
        slice_for_run(ProbedBox(), SLICE, [over, held])


def test_a_run_is_refused_a_box_whose_vbar_socket_its_agent_could_not_use() -> None:
    # As Google's image leaves the socket (root alone), and with no socket at all: the agent
    # between two starts, or a box that is not set up for it.
    roots_alone = PROBE_OUTPUT.replace("srwxrwxrwx", "srwxr-xr-x")
    none = PROBE_OUTPUT.replace("srwxrwxrwx", "")

    assert not parse_probe(roots_alone).vbar_open and not parse_probe(none).vbar_open
    for output in (roots_alone, none):
        with pytest.raises(RuntimeError, match=f"no socket open to a run's user at {VBAR_SOCKET}"):
            slice_for_run(ProbedBox(output), SLICE, [])


def test_a_tpu_box_takes_only_tasks_that_ask_for_its_slice() -> None:
    with pytest.raises(RuntimeError, match="is a TPU box, for tasks that ask for its slice"):
        slice_for_run(ProbedBox(), None, [])

    # A box with no chips gives a task that asks for none nothing, and an EC2 box is not asked.
    assert slice_for_run(ProbedBox("\nTPU-ENV\n"), None, []) is None
    on_ec2 = ProbedBox()
    on_ec2.cloud = EC2
    assert slice_for_run(on_ec2, None, []) is None


def test_main_gets_the_chips_and_libtpus_settings() -> None:
    plan = replace(make_plan(), tpu=parse_probe(PROBE_OUTPUT))

    main = compose_project(plan)["services"]["main"]
    plain = compose_project(make_plan())["services"]["main"]

    assert main["devices"][0] == "/dev/vfio/0:/dev/vfio/0" and len(main["devices"]) == 5
    assert main["ulimits"] == {
        "memlock": {"soft": -1, "hard": -1},
        "nofile": {"soft": 100_000, "hard": 100_000},
    }
    assert main["cap_add"] == ["SYS_NICE"]
    assert main["environment"]["TPU_ACCELERATOR_TYPE"] == "v6e-4"
    assert main["environment"]["TPU_RUNTIME_METRICS_PORTS"].startswith("8431,")
    assert "privileged" not in main
    assert "devices" not in plain and "ulimits" not in plain and "cap_add" not in plain


def test_main_reaches_the_vbar_agent_through_its_socket_and_needs_no_network_for_it() -> None:
    socket_dir = "/run/tpu-plugin:/run/tpu-plugin:ro"
    for network_mode in ("no-network", "public"):
        plan = replace(make_plan(), tpu=parse_probe(PROBE_OUTPUT), network_mode=network_mode)
        plain = compose_project(replace(make_plan(), network_mode=network_mode))["services"]

        services = compose_project(plan)["services"]

        main = services["main"]
        assert main["environment"]["VBAR_CONTROL_SERVICE_URL"] == f"unix://{VBAR_SOCKET}"
        assert socket_dir in main["volumes"] and socket_dir not in plain["main"]["volumes"]
        # Nothing of the run's networks is for the chips: they are as for a task without any.
        assert main["networks"] == plain["main"]["networks"] and "extra_hosts" not in main
        assert main["environment"].get("NO_PROXY") == plain["main"]["environment"].get("NO_PROXY")
        assert services.get("proxy") == plain.get("proxy")


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> dict:
    """The clouds' boxes and launches, as in test_choose_box: `listed` is what they list, `busy`
    the boxes with a run going, `launched` the machine types launched."""
    world = {"listed": [], "busy": set(), "launched": []}

    def launch(settings: object, name: str, machine_type: str, disk_gb: int, spot: bool) -> None:
        world["launched"].append(machine_type)

    monkeypatch.setattr(runs.clouds, "list_all_boxes", lambda settings: (world["listed"], {}))
    monkeypatch.setattr(runs.clouds, "launch_box", launch)
    monkeypatch.setattr(runs.clouds, "launch_place", lambda settings, machine_type: "a place")
    monkeypatch.setattr(runs, "connect_box", lambda settings, name: name)
    monkeypatch.setattr(runs, "connect_box_info", lambda settings, info: info.name)
    monkeypatch.setattr(runs, "wait_for_ssh", lambda box: None)
    monkeypatch.setattr(runs.clouds, "wait_until_set_up", lambda box: None)
    monkeypatch.setattr(
        runs,
        "read_runs",
        lambda box: [{"status": "running"}] if box in world["busy"] else [],
    )
    monkeypatch.setattr(runs, "gpu_count", lambda box: 0)
    monkeypatch.setattr(runs, "gpus_in_use", lambda box_runs: [])
    return world


def box_info(name: str, machine_type: str) -> BoxInfo:
    launched = datetime(2026, 1, 1, tzinfo=UTC)
    return BoxInfo(name, f"arx-{name}", machine_type, "running", "203.0.113.7", launched, "zone-a")


SETTINGS = SimpleNamespace(disk_gb=200)


def test_a_tpu_task_launches_the_machine_that_is_its_slice(tmp_path: Path, boxes: dict) -> None:
    task = tpu_task(tmp_path)

    launch_new_box(task, RunRequest(task_dir=task.directory, box=BOX_NEW), SETTINGS, 0)
    assert boxes["launched"] == ["ct6e-standard-4t"]

    wrong = RunRequest(task_dir=task.directory, box=BOX_NEW, instance_type="g6e.xlarge")
    with pytest.raises(ValueError, match="the TPU slice that is a ct6e-standard-4t"):
        launch_new_box(task, wrong, SETTINGS, 0)


def test_a_tpu_box_is_shared_only_by_a_run_of_its_slice(tmp_path: Path, boxes: dict) -> None:
    task = tpu_task(tmp_path)
    boxes["listed"] = [
        box_info("box-cpu", "m7i.large"),
        box_info("box-small", "ct6e-standard-1t"),
        box_info("box-held", "ct6e-standard-4t"),
        box_info("box-free", "ct6e-standard-4t"),
    ]
    boxes["busy"] = {"box-held"}

    assert choose_box(task, RunRequest(task_dir=task.directory, box=BOX_AUTO), SETTINGS) == (
        "box-free"
    )

    # A task with no TPU leaves the TPU machines alone, idle or not.
    plain = RunRequest(task_dir=FIXTURE, box=BOX_AUTO)
    assert choose_box(load_task(FIXTURE), plain, SETTINGS) == "box-cpu"
    assert boxes["launched"] == []


def test_rollouts_of_a_tpu_task_are_started_one_by_one(tmp_path: Path, boxes: dict) -> None:
    task = tpu_task(tmp_path)
    request = RunRequest(task_dir=task.directory, box=BOX_NEW, rollouts=2)

    with pytest.raises(ValueError, match="a TPU run takes its box's whole slice"):
        choose_box(task, request, SETTINGS)
    assert boxes["launched"] == []


def test_modal_has_no_tpus(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="asks for a TPU slice, and Modal has none"):
        host_class_for(tpu_task(tmp_path))


def test_a_runs_record_says_its_slice() -> None:
    plan = replace(make_plan(), tpu=BoxTpu("v6e-4", ("/dev/vfio/0", VFIO_CONTAINER)))

    assert runs.run_record(plan, "launch-1", None, "europe-west4-a")["tpu"] == "v6e-4"
    assert runs.run_record(make_plan(), "launch-1", None, "us-west-2")["tpu"] is None

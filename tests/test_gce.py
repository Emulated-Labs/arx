"""Compute Engine boxes: what arx asks gcloud for in each way of asking, what a new box sets up on
its first boot, how Compute Engine's listing reads as arx's, and how the two clouds sit behind
clouds.py."""

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from arx import clouds, ec2, gce, tpu
from arx.instances import EC2, FLEX_START, GCE, ON_DEMAND, RESERVATION, SPOT, BoxInfo
from arx.settings import GceSettings, Settings, gce_settings

SETTINGS = GceSettings(project="a-project", zone="europe-west4-a")

# One VM as `gcloud compute instances list --format json` gives it, cut to what arx reads.
INSTANCE = {
    "name": "arx-box-1a2b",
    "labels": {"arx-box": "box-1a2b"},
    "machineType": "https://www.googleapis.com/compute/v1/projects/a-project/zones/europe-west4-a/"
    "machineTypes/ct6e-standard-4t",
    "zone": "https://www.googleapis.com/compute/v1/projects/a-project/zones/europe-west4-a",
    "status": "RUNNING",
    "creationTimestamp": "2026-11-05T06:58:01.123-08:00",
    "networkInterfaces": [{"accessConfigs": [{"natIP": "203.0.113.9"}]}],
    "scheduling": {"provisioningModel": "FLEX_START"},
}


class FakeGcloud:
    """gce._gcloud, with every command recorded. `refuse` makes a create fail, `rules` is what
    the firewall rule listing answers, `startup_script` what the last create was given to run."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.refuse = False
        self.startup_script = ""
        self.rules: list[dict] = []
        self.instances: list[dict] = []

    def __call__(self, project: str, *arguments: str, timeout: float | None = None) -> object:
        self.calls.append(list(arguments))
        command = arguments[:3]
        if command == ("compute", "firewall-rules", "list"):
            return self.rules
        if command == ("compute", "instances", "list"):
            return self.instances
        if command == ("compute", "instances", "create"):
            script = flag(list(arguments), "--metadata-from-file").removeprefix("startup-script=")
            self.startup_script = Path(script).read_text()
            if self.refuse:
                raise gce.GcloudError("The zone does not have enough resources")
        return None

    def made(self, *command: str) -> list[list[str]]:
        return [call for call in self.calls if tuple(call[: len(command)]) == command]


@pytest.fixture
def gcloud(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeGcloud:
    fake = FakeGcloud()
    key = tmp_path / "arx-gce"
    key.with_suffix(".pub").write_text("ssh-ed25519 AAAAC3 arx\n")
    gce.allow_this_machine.cache_clear()
    monkeypatch.setattr(gce, "_gcloud", fake)
    monkeypatch.setattr(gce, "ensure_key", lambda: key)
    monkeypatch.setattr(gce, "ensure_firewall", lambda project, network: None)
    return fake


def flag(call: list[str], name: str) -> str:
    return call[call.index(name) + 1]


def test_a_tpu_machine_boots_googles_tpu_image_with_only_arxs_key(gcloud: FakeGcloud) -> None:
    gce.launch_box(SETTINGS, "box-1a2b", "ct6e-standard-4t", 200)

    (create,) = gcloud.made("compute", "instances", "create")
    assert create[3] == "arx-box-1a2b" and flag(create, "--zone") == "europe-west4-a"
    assert flag(create, "--image-family") == gce.TPU_IMAGE[1]
    assert flag(create, "--boot-disk-type") == "hyperdisk-balanced"
    assert flag(create, "--boot-disk-size") == "200GB"
    assert flag(create, "--labels") == "arx-box=box-1a2b"
    assert flag(create, "--maintenance-policy") == "TERMINATE"
    assert flag(create, "--metadata").endswith("ssh-keys=ubuntu:ssh-ed25519 AAAAC3 arx")
    assert "--no-service-account" in create and "--no-scopes" in create
    assert gcloud.startup_script == gce.STARTUP_SCRIPT


def test_any_other_machine_boots_plain_ubuntu(gcloud: FakeGcloud) -> None:
    gce.launch_box(SETTINGS, "box-1a2b", "n2-standard-8", 100)

    (create,) = gcloud.made("compute", "instances", "create")
    assert flag(create, "--image-family") == gce.PLAIN_IMAGE[1]
    assert flag(create, "--boot-disk-type") == "pd-balanced"
    assert "--maintenance-policy" not in create


def provisioning_of(create: list[str]) -> list[str]:
    """What a create says of how the machine is asked for."""
    return create[create.index("--provisioning-model") : create.index("--metadata-from-file")]


def test_a_machine_is_asked_for_as_the_gce_table_says(gcloud: FakeGcloud) -> None:
    flex_start = replace(SETTINGS, provisioning=FLEX_START, flex_wait_seconds=600, max_run_hours=24)
    reserved = replace(SETTINGS, provisioning=RESERVATION, reservation="december")
    for settings in (SETTINGS, replace(SETTINGS, provisioning=SPOT), flex_start, reserved):
        gce.launch_box(settings, "box-1a2b", "ct6e-standard-4t", 200)

    on_demand, spot, flex, reservation = map(
        provisioning_of, gcloud.made("compute", "instances", "create")
    )
    assert on_demand == ["--provisioning-model", "STANDARD", "--reservation-affinity", "none"]
    assert spot == ["--provisioning-model", "SPOT", "--reservation-affinity", "none"]
    assert flex[:2] == ["--provisioning-model", "FLEX_START"]
    assert flag(flex, "--request-valid-for-duration") == "600s"
    assert flag(flex, "--max-run-duration") == "24h"
    assert flag(flex, "--instance-termination-action") == "DELETE"
    assert reservation[:2] == ["--provisioning-model", "RESERVATION_BOUND"]
    assert flag(reservation, "--reservation-affinity") == "specific"
    assert flag(reservation, "--reservation") == "december"


def test_spot_on_the_command_line_outranks_the_gce_table(gcloud: FakeGcloud) -> None:
    flex_start = replace(SETTINGS, provisioning=FLEX_START)

    gce.launch_box(flex_start, "box-1a2b", "ct6e-standard-4t", 200, spot=True)

    (create,) = gcloud.made("compute", "instances", "create")
    assert flag(create, "--provisioning-model") == "SPOT" and "--max-run-duration" not in create


def test_a_zone_with_no_machine_to_give_refuses_in_googles_words(gcloud: FakeGcloud) -> None:
    gcloud.refuse = True

    with pytest.raises(RuntimeError) as refused:
        gce.launch_box(SETTINGS, "box-1a2b", "ct6e-standard-4t", 200)

    message = str(refused.value)
    assert "europe-west4-a gave no ct6e-standard-4t (on-demand)" in message
    assert "does not have enough resources" in message
    assert gcloud.made("compute", "instances", "delete") == []


def test_an_interrupted_launch_withdraws_its_request(
    gcloud: FakeGcloud,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(project: str, *arguments: str, timeout: float | None = None) -> None:
        gcloud.calls.append(list(arguments))
        if arguments[:3] == ("compute", "instances", "create"):
            raise KeyboardInterrupt

    monkeypatch.setattr(gce, "_gcloud", interrupted)

    with pytest.raises(KeyboardInterrupt):
        gce.launch_box(SETTINGS, "box-1a2b", "ct6e-standard-4t", 200)

    (delete,) = gcloud.made("compute", "instances", "delete")
    assert delete[3] == "arx-box-1a2b" and flag(delete, "--zone") == "europe-west4-a"


def test_a_new_box_guards_its_metadata_server_before_docker_is_there() -> None:
    script = gce.STARTUP_SCRIPT
    guard = script.index("systemctl enable --now arx-metadata-guard.service")
    docker = script.index("apt-get install")

    # Containers keep DNS, which the metadata server's address also answers, and nothing else.
    assert '"-p udp --dport 53 -j RETURN" "-p tcp --dport 53 -j RETURN" "-j DROP"' in script
    assert "iptables -t raw -A PREROUTING -d 169.254.169.254 $RULE" in script
    assert guard < docker and "Requires=arx-metadata-guard.service" in script
    assert "docker.io docker-buildx docker-compose-v2" in script
    assert script.rstrip().endswith(f"touch {gce.READY_MARKER}")


def test_a_tpu_box_has_the_vbar_agent_open_its_socket_to_a_runs_user() -> None:
    script = gce.STARTUP_SCRIPT
    unit = "snap.vbarcontrolagent.vbarcontrolagent.service"

    # Only where the image has the agent, by a drop-in the agent reads at each start, and with a
    # restart only while the socket is not yet open: a later boot leaves the agent alone.
    assert f"VBAR={unit}\nif systemctl cat $VBAR > /dev/null 2>&1; then" in script
    assert "printf '[Service]\\nUMask=0000\\n' > /etc/systemd/system/$VBAR.d/arx.conf" in script
    open_already = f'[ "$(stat -c %a {tpu.VBAR_SOCKET} 2> /dev/null)" = 777 ]'
    assert f"{open_already} || systemctl restart $VBAR" in script
    assert script.index("UMask=0000") < script.index("apt-get install")


def test_a_launch_waits_for_the_new_box_to_set_itself_up(monkeypatch: pytest.MonkeyPatch) -> None:
    class Box:
        name = "box-1a2b"
        cloud = GCE
        answers = [1, 1, 0]

        def run(self, command: str, check: bool = True) -> SimpleNamespace:
            assert command == f"test -f {gce.READY_MARKER}"
            return SimpleNamespace(returncode=self.answers.pop(0))

    monkeypatch.setattr(gce.time, "sleep", lambda seconds: None)
    box = Box()

    clouds.wait_until_set_up(box)
    assert box.answers == []

    # An EC2 box is ready from its image: it is not asked.
    box.cloud = EC2
    clouds.wait_until_set_up(box)

    box.cloud, box.answers = GCE, [1] * 3
    with pytest.raises(TimeoutError, match="was not set up within 0 s"):
        gce.wait_until_set_up(box, seconds=0)


def test_a_launch_needs_a_project_and_a_zone() -> None:
    with pytest.raises(ValueError, match=r"set `project` in the \[gce\] table"):
        gce.launch_box(GceSettings(), "box-1a2b", "ct6e-standard-4t", 200)
    with pytest.raises(ValueError, match=r"set `zone` in the \[gce\] table"):
        gce.launch_box(GceSettings(project="a-project"), "box-1a2b", "ct6e-standard-4t", 200)


def test_a_box_that_was_started_again_counts_its_time_up_from_that_start() -> None:
    restarted = dict(INSTANCE, lastStartTimestamp="2026-11-06T01:00:00.000-08:00")

    assert gce._box_info(restarted).launched_at == datetime(2026, 11, 6, 9, 0, tzinfo=UTC)


def test_a_listed_vm_reads_as_a_box_in_arxs_words(gcloud: FakeGcloud) -> None:
    stopped = dict(INSTANCE, name="arx-box-9f00", labels={"arx-box": "box-9f00"})
    stopped.update(status="TERMINATED", networkInterfaces=[{}])
    stopped["scheduling"] = {"provisioningModel": "SPOT"}
    stopped["creationTimestamp"] = "2026-11-04T06:58:01.123-08:00"
    gcloud.instances = [INSTANCE, stopped]

    older, box = gce.list_boxes(SETTINGS)

    assert box == BoxInfo(
        name="box-1a2b",
        instance_id="arx-box-1a2b",
        instance_type="ct6e-standard-4t",
        state="running",
        public_ip="203.0.113.9",
        launched_at=datetime(2026, 11, 5, 14, 58, 1, 123000, tzinfo=UTC),
        region="europe-west4-a",
        market=FLEX_START,
        cloud=GCE,
    )
    assert box.place == GCE
    assert (older.name, older.state, older.public_ip, older.market) == (
        "box-9f00",
        "stopped",
        None,
        SPOT,
    )
    (listing,) = gcloud.made("compute", "instances", "list")
    assert flag(listing, "--filter") == "labels.arx-box:*"


def test_a_start_waits_for_googles_answer_and_a_stop_does_not(gcloud: FakeGcloud) -> None:
    """A zone with no machine for a stopped box (a TPU machine's, often) refuses the start only as
    the request ends, so the start is not sent off with --async, as the stop is."""
    gce.stop_box("a-project", "europe-west4-a", "arx-box-1a2b")
    gce.start_box("a-project", "europe-west4-a", "arx-box-1a2b")
    (stop,) = gcloud.made("compute", "instances", "stop")
    (start,) = gcloud.made("compute", "instances", "start")
    assert "arx-box-1a2b" in stop and "--async" in stop
    assert "arx-box-1a2b" in start and "--async" not in start


def test_the_firewall_rule_admits_this_machine_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGcloud()
    monkeypatch.setattr(gce, "_gcloud", fake)
    monkeypatch.setattr(gce.urllib.request, "urlopen", lambda url, timeout: AddressReply())

    gce.ensure_firewall("a-project", "default")
    (create,) = fake.made("compute", "firewall-rules", "create")
    assert flag(create, "--source-ranges") == "198.51.100.7/32"
    assert flag(create, "--target-tags") == "arx-box" and flag(create, "--allow") == "tcp:22"

    fake.rules = [{"network": "https://compute/networks/default", "sourceRanges": ["192.0.2.1/32"]}]
    gce.ensure_firewall("a-project", "default")
    (update,) = fake.made("compute", "firewall-rules", "update")
    assert flag(update, "--source-ranges") == "192.0.2.1/32,198.51.100.7/32"

    fake.rules[0]["sourceRanges"].append("198.51.100.7/32")
    gce.ensure_firewall("a-project", "default")
    assert len(fake.made("compute", "firewall-rules", "update")) == 1

    with pytest.raises(RuntimeError, match="is on network default"):
        gce.ensure_firewall("a-project", "another")


class AddressReply:
    def read(self) -> bytes:
        return b"198.51.100.7\n"


def test_a_gcloud_failure_is_said_on_one_line() -> None:
    stderr = (
        "ERROR: (gcloud.compute.instances.create) Could not fetch resource:\n"
        " - The zone 'projects/a-project/zones/us-central1-a' does not have enough resources "
        "available to fulfill the request.  Try a different zone, or try again later.\n"
    )

    assert gce._said(stderr).startswith(
        "(gcloud.compute.instances.create) The zone 'projects/a-project/zones/us-central1-a' "
        "does not have enough resources"
    )


def test_a_refusal_is_said_without_the_warnings_before_it_or_the_links_in_its_details() -> None:
    # As gcloud printed it for a TPU machine a zone had none of, 2026-12-03.
    stderr = (
        "WARNING: Some requests generated warnings:\n"
        " - Disk size: '100 GB' is larger than image size: '10 GB'. You might need to resize the "
        "root repartition manually if the operating system does not support automatic resizing.\n"
        "\n"
        "ERROR: (gcloud.compute.instances.create) Could not fetch resource:\n"
        " - code: ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS\n"
        "   errorDetails:\n"
        "   - help:\n"
        "       links:\n"
        "       - description: Troubleshooting documentation\n"
        "         url: https://cloud.google.com/compute/docs/resource-error\n"
        "   - localizedMessage:\n"
        "       locale: en-US\n"
        "       message: A ct6e-standard-4t VM instance with 4 TPU_V6_LITEPOD accelerator(s) is "
        "currently unavailable in the us-central1-b zone.\n"
    )

    assert gce._said(stderr) == (
        "(gcloud.compute.instances.create) code: ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS: "
        "A ct6e-standard-4t VM instance with 4 TPU_V6_LITEPOD accelerator(s) is currently "
        "unavailable in the us-central1-b zone."
    )


def test_compute_engine_is_only_looked_in_with_a_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))
    launched = datetime(2026, 1, 1, tzinfo=UTC)
    on_ec2 = BoxInfo("box-e", "i-e", "m7i.large", "running", "10.0.0.1", launched, "us-west-2")
    on_gce = replace(on_ec2, name="box-g", instance_type="ct6e-standard-4t", cloud=GCE)
    monkeypatch.setattr(ec2, "list_boxes", lambda region, timeout=None: [on_ec2])
    monkeypatch.setattr(gce, "list_boxes", lambda settings, timeout=None: [on_gce])

    without = Settings(region="us-west-2")
    with_project = Settings(region="us-west-2", gce=GceSettings(project="a-project"))

    assert clouds.places(without) == ["us-west-2"]
    assert [box.name for box in clouds.list_all_boxes(without)[0]] == ["box-e"]
    assert clouds.places(with_project) == ["us-west-2", GCE]
    assert clouds.find_box(with_project, "box-g").cloud == GCE
    assert clouds.find_box(with_project, "box-e").cloud == EC2
    with pytest.raises(LookupError, match="in AWS us-west-2, Compute Engine"):
        clouds.find_box(with_project, "box-missing")


def test_compute_engine_out_of_reach_hides_no_ec2_box(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))

    def signed_out(settings: GceSettings, timeout: float | None = None) -> list:
        raise gce.GcloudError("You do not currently have an active account selected.")

    monkeypatch.setattr(ec2, "list_boxes", lambda region, timeout=None: [])
    monkeypatch.setattr(gce, "list_boxes", signed_out)
    settings = Settings(region="us-west-2", gce=GceSettings(project="a-project"))

    boxes, errors = clouds.list_all_boxes(settings)

    assert boxes == [] and list(errors) == [GCE]
    with pytest.raises(RuntimeError, match="Compute Engine could not be listed: You do not"):
        clouds.find_box(settings, "box-g")


def test_a_box_not_found_names_every_cloud_that_did_not_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARX_HOME", str(tmp_path))

    def no_credentials(region: str, timeout: float | None = None) -> list:
        raise RuntimeError("Unable to locate credentials")

    def login_lapsed(settings: GceSettings, timeout: float | None = None) -> list:
        raise gce.GcloudError("Reauthentication failed. Please run: $ gcloud auth login")

    monkeypatch.setattr(ec2, "list_boxes", no_credentials)
    monkeypatch.setattr(gce, "list_boxes", login_lapsed)
    settings = Settings(region="us-west-2", gce=GceSettings(project="a-project"))

    with pytest.raises(RuntimeError) as raised:
        clouds.find_box(settings, "box-g")

    message = str(raised.value)
    assert "AWS us-west-2 could not be listed: Unable to locate credentials" in message
    assert "Compute Engine could not be listed: Reauthentication failed" in message


def test_a_machine_types_name_says_its_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    launches = []
    monkeypatch.setattr(
        gce,
        "launch_box",
        lambda settings, name, machine_type, disk_gb, spot=False: launches.append((GCE, spot)),
    )
    monkeypatch.setattr(
        ec2,
        "launch_box",
        lambda region, name, machine_type, disk_gb, spot=False: launches.append((EC2, spot)),
    )
    monkeypatch.setattr(ec2, "wait_for_state", lambda region, instance_id, state: None)
    in_a_zone = GceSettings(project="a-project", zone="europe-west4-a")
    settings = Settings(region="us-west-2", gce=in_a_zone)

    clouds.launch_box(settings, "box-1", "ct6e-standard-4t", 200)
    clouds.launch_box(settings, "box-2", "ct6e-standard-4t", 200, spot=True)
    clouds.launch_box(settings, "box-3", "g6e.xlarge", 200, spot=True)

    assert launches == [(GCE, False), (GCE, True), (EC2, True)]
    assert clouds.launch_place(settings, "ct6e-standard-4t") == "europe-west4-a of a-project"
    assert clouds.launch_place(settings, "g6e.xlarge") == "us-west-2"


def test_the_gce_table_is_checked_as_the_modal_table_is() -> None:
    settings = gce_settings({"project": "a-project", "zone": "europe-west4-a"})

    assert settings.zone == "europe-west4-a" and settings.provisioning == ON_DEMAND
    assert gce_settings({"provisioning": "reservation", "reservation": "december"}).reservation
    with pytest.raises(ValueError, match="unknown keys: zones"):
        gce_settings({"zones": ["zone-a"]})
    with pytest.raises(ValueError, match="provisioning must be one of"):
        gce_settings({"provisioning": "preemptible"})
    with pytest.raises(ValueError, match="`reservation`, the name of the one to use, go together"):
        gce_settings({"provisioning": "reservation"})
    with pytest.raises(ValueError, match="max_run_hours must be from 1 to 168"):
        gce_settings({"max_run_hours": 200})
    with pytest.raises(ValueError, match="max_run_hours must be from 1 to 168"):
        gce_settings({"max_run_hours": True})
    with pytest.raises(ValueError, match="flex_wait_seconds must be a positive integer"):
        gce_settings({"flex_wait_seconds": 0})
    with pytest.raises(ValueError, match="flex_wait_seconds must be a positive integer"):
        gce_settings({"flex_wait_seconds": True})


def test_ready_marker_requires_active_metadata_guard() -> None:
    assert "systemctl is-active --quiet arx-metadata-guard.service" in gce.STARTUP_SCRIPT


def test_launch_returns_box_info_and_caches_firewall_check(
    gcloud: FakeGcloud,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    firewall_calls = 0

    def count_firewall(project: str, network: str) -> None:
        nonlocal firewall_calls
        firewall_calls += 1

    def create_returning_instance(
        project: str, *arguments: str, timeout: float | None = None
    ) -> object:
        gcloud(project, *arguments, timeout=timeout)
        return [INSTANCE] if arguments[:3] == ("compute", "instances", "create") else None

    gce.allow_this_machine.cache_clear()
    monkeypatch.setattr(gce, "ensure_firewall", count_firewall)
    monkeypatch.setattr(gce, "_gcloud", create_returning_instance)

    first = gce.launch_box(SETTINGS, "box-1a2b", "ct6e-standard-4t", 200)
    second = gce.launch_box(SETTINGS, "box-1a2b", "ct6e-standard-4t", 200)

    assert first is not None and first.name == "box-1a2b" and first.public_ip == "203.0.113.9"
    assert second is not None and firewall_calls == 1


def test_terminate_unchecked_ignores_not_found_and_warns_otherwise(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def missing(project: str, *arguments: str, timeout: float | None = None) -> None:
        raise gce.GcloudError("The resource 'arx-box-1a2b' was not found")

    monkeypatch.setattr(gce, "_gcloud", missing)
    gce.terminate_box("a-project", "europe-west4-a", "arx-box-1a2b", check=False)
    assert capsys.readouterr().err == ""

    def auth_error(project: str, *arguments: str, timeout: float | None = None) -> None:
        raise gce.GcloudError("Reauthentication failed")

    monkeypatch.setattr(gce, "_gcloud", auth_error)
    gce.terminate_box("a-project", "europe-west4-a", "arx-box-1a2b", check=False)
    assert "Reauthentication failed" in capsys.readouterr().err


def test_ended_run_does_not_hold_tpu_slice_and_scalar_tpu_is_refused() -> None:
    from arx.task import _tpu

    assert not tpu.holds_slice({"record": {"tpu": "v6e-4"}, "status": "ended"})
    assert tpu.holds_slice({"record": {"tpu": "v6e-4"}, "status": "paused"})
    with pytest.raises(ValueError, match="must be a table"):
        _tpu("v6e-4")


def test_shared_or_new_box_skips_gpu_probe_when_no_gpu_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arx import runs
    from tests.test_task_and_compose import FIXTURE

    info = gce._box_info(INSTANCE)
    monkeypatch.setattr(runs.clouds, "list_all_boxes", lambda settings: ([info], {}))
    monkeypatch.setattr(runs, "connect_box_info", lambda settings, listed: listed.name)
    monkeypatch.setattr(runs, "read_runs", lambda box: [])
    monkeypatch.setattr(runs, "gpu_count", lambda box: pytest.fail("probed GPUs for TPU task"))
    task = replace(
        runs.load_task(FIXTURE),
        environment=replace(runs.load_task(FIXTURE).environment, tpu=tpu.Tpu("v6e", "2x2")),
    )
    assert runs.shared_or_new_box(task, runs.RunRequest(task_dir=FIXTURE), Settings(), 0) == (
        "box-1a2b"
    )

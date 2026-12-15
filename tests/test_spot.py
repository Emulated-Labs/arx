"""Spot boxes: `--spot` launches a box as a persistent spot request that AWS stops (never
terminates) on interruption, `arx box ls` says which boxes are spot, and terminating a spot box
cancels its request first so AWS does not launch it again. Without `--spot` nothing changes."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from arx import ec2, runs
from arx.box import LOCAL_BOX
from arx.cli import build_parser, run_request
from arx.runs import BOX_NEW, RunRequest, choose_box, launch_new_box
from arx.task import load_task
from tests.test_task_and_compose import FIXTURE


class FakeEC2:
    """The EC2 calls launch_box and terminate_box make, recorded in order."""

    def __init__(self, instances: list[dict] | None = None, capacity: bool = True) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.instances = instances or []
        self.capacity = capacity

        # What describe_spot_instance_requests answers, one (state, status) per call; the last
        # one repeats.
        self.request_states: list[tuple[str, str]] = []

    def describe_spot_instance_requests(
        self,
        SpotInstanceRequestIds: list[str],  # noqa: N803
    ) -> dict:
        self.calls.append(("describe_spot_instance_requests", {"ids": SpotInstanceRequestIds}))
        state, status = (
            self.request_states.pop(0) if len(self.request_states) > 1 else self.request_states[0]
        )
        return {"SpotInstanceRequests": [{"State": state, "Status": {"Code": status}}]}

    def start_instances(self, InstanceIds: list[str]) -> dict:  # noqa: N803
        self.calls.append(("start_instances", {"InstanceIds": InstanceIds}))
        return {}

    def describe_images(self, ImageIds: list[str]) -> dict:  # noqa: N803 (boto3 names)
        return {"Images": [{"RootDeviceName": "/dev/sda1"}]}

    def describe_instance_type_offerings(self, **kwargs: object) -> dict:
        return {"InstanceTypeOfferings": [{"Location": "us-west-2a"}, {"Location": "us-west-2b"}]}

    def describe_subnets(self, **kwargs: object) -> dict:
        return {
            "Subnets": [
                {"AvailabilityZone": "us-west-2a", "SubnetId": "subnet-a"},
                {"AvailabilityZone": "us-west-2b", "SubnetId": "subnet-b"},
            ]
        }

    def run_instances(self, **launch: object) -> dict:
        self.calls.append(("run_instances", launch))
        if not self.capacity:
            error = {"Error": {"Code": "InsufficientInstanceCapacity", "Message": "none"}}
            raise ClientError(error, "RunInstances")
        return {"Instances": [{"InstanceId": "i-new"}]}

    def describe_instances(self, InstanceIds: list[str]) -> dict:  # noqa: N803
        self.calls.append(("describe_instances", {"InstanceIds": InstanceIds}))
        return {"Reservations": [{"Instances": self.instances}]}

    def cancel_spot_instance_requests(
        self,
        SpotInstanceRequestIds: list[str],  # noqa: N803
    ) -> dict:
        self.calls.append(("cancel_spot_instance_requests", {"ids": SpotInstanceRequestIds}))
        return {}

    def terminate_instances(self, InstanceIds: list[str]) -> dict:  # noqa: N803
        self.calls.append(("terminate_instances", {"InstanceIds": InstanceIds}))
        return {}


class FakeSSM:
    def get_parameter(self, Name: str) -> dict:  # noqa: N803
        return {"Parameter": {"Value": "ami-123"}}


@pytest.fixture
def fake_ec2(monkeypatch: pytest.MonkeyPatch) -> FakeEC2:
    client = FakeEC2()
    monkeypatch.setattr(ec2, "_ec2", lambda region, timeout=None: client)
    monkeypatch.setattr(ec2.boto3, "client", lambda service, region_name=None: FakeSSM())
    monkeypatch.setattr(ec2, "ensure_key_pair", lambda region: Path("/dev/null"))
    monkeypatch.setattr(ec2, "ensure_security_group", lambda region: "sg-1")
    return client


def launched(client: FakeEC2) -> dict:
    return next(arguments for name, arguments in client.calls if name == "run_instances")


def test_an_on_demand_launch_is_unchanged(fake_ec2: FakeEC2) -> None:
    assert ec2.launch_box("us-west-2", "box-1a2b", "c7a.48xlarge", 200) == "i-new"

    assert "InstanceMarketOptions" not in launched(fake_ec2)


def test_a_spot_launch_is_a_persistent_request_stopped_on_interruption(fake_ec2: FakeEC2) -> None:
    ec2.launch_box("us-west-2", "box-1a2b", "c7a.48xlarge", 200, spot=True)

    options = launched(fake_ec2)["InstanceMarketOptions"]
    assert options["MarketType"] == "spot"
    assert options["SpotOptions"] == {
        "SpotInstanceType": "persistent",
        "InstanceInterruptionBehavior": "stop",
    }
    assert "MaxPrice" not in options["SpotOptions"]


def test_no_spot_capacity_in_any_zone_says_so(fake_ec2: FakeEC2) -> None:
    fake_ec2.capacity = False

    with pytest.raises(RuntimeError) as refused:
        ec2.launch_box("us-west-2", "box-1a2b", "c7a.48xlarge", 200, spot=True)

    assert "no spot capacity for c7a.48xlarge in us-west-2a, us-west-2b" in str(refused.value)
    assert "without --spot" in str(refused.value)
    assert len([name for name, _ in fake_ec2.calls if name == "run_instances"]) == 2


def test_terminating_a_spot_box_cancels_its_request_first(fake_ec2: FakeEC2) -> None:
    fake_ec2.instances = [{"InstanceId": "i-spot", "SpotInstanceRequestId": "sir-1"}]

    ec2.terminate_box("us-west-2", "i-spot")

    names = [name for name, _ in fake_ec2.calls]
    assert names == ["describe_instances", "cancel_spot_instance_requests", "terminate_instances"]
    assert fake_ec2.calls[1][1] == {"ids": ["sir-1"]}


def test_terminating_an_on_demand_box_cancels_nothing(fake_ec2: FakeEC2) -> None:
    fake_ec2.instances = [{"InstanceId": "i-od"}]

    ec2.terminate_box("us-west-2", "i-od")

    assert [name for name, _ in fake_ec2.calls] == ["describe_instances", "terminate_instances"]


def instance(**extra: object) -> dict:
    return {
        "InstanceId": "i-1",
        "InstanceType": "c7a.48xlarge",
        "State": {"Name": "running"},
        "PublicIpAddress": "203.0.113.7",
        "LaunchTime": datetime(2026, 1, 1, tzinfo=UTC),
        "Tags": [{"Key": ec2.TAG, "Value": "box-1a2b"}],
        **extra,
    }


def test_a_box_says_whether_it_is_spot() -> None:
    spot = ec2._box_info(instance(InstanceLifecycle="spot", SpotInstanceRequestId="sir-1"), "r")
    on_demand = ec2._box_info(instance(), "r")

    assert (spot.market, spot.spot_request_id) == (ec2.SPOT, "sir-1")
    assert (on_demand.market, on_demand.spot_request_id) == (ec2.ON_DEMAND, None)


@pytest.mark.parametrize("box", [LOCAL_BOX, "box-1a2b"])
def test_spot_is_refused_where_no_box_is_launched(box: str) -> None:
    request = RunRequest(task_dir=FIXTURE, box=box, spot=True)

    with pytest.raises(ValueError, match="--spot is for a box that arx launches"):
        choose_box(load_task(FIXTURE), request, settings=None)


def test_the_command_line_takes_spot() -> None:
    parser = build_parser()

    default_arguments = parser.parse_args(["run", "a-task"])
    spot_arguments = parser.parse_args(["run", "a-task", "--box", "new", "--spot"])

    default = run_request(default_arguments, rollouts=1)
    spot = run_request(spot_arguments, rollouts=1)

    assert (default.spot, spot.spot) == (False, True)


@pytest.mark.parametrize("spot", [False, True])
def test_a_new_box_is_launched_as_the_request_says(
    monkeypatch: pytest.MonkeyPatch,
    spot: bool,
) -> None:
    launches = []

    class Settings:
        region = "us-west-2"
        disk_gb = 200

    def launch(region: str, name: str, instance_type: str, disk_gb: int, spot: bool = False) -> str:
        launches.append((instance_type, spot))
        return "i-new"

    monkeypatch.setattr(runs.clouds, "list_all_boxes", lambda settings: ([], {}))
    monkeypatch.setattr(ec2, "launch_box", launch)
    monkeypatch.setattr(ec2, "wait_for_state", lambda region, instance_id, state: None)
    monkeypatch.setattr(runs, "connect_box", lambda settings, name: name)
    monkeypatch.setattr(runs, "wait_for_ssh", lambda box: None)
    monkeypatch.setattr(runs.clouds, "wait_until_set_up", lambda box: None)
    request = RunRequest(task_dir=FIXTURE, box=BOX_NEW, instance_type="c7a.48xlarge", spot=spot)

    launch_new_box(load_task(FIXTURE), request, Settings(), gpus_needed=0)

    assert launches == [("c7a.48xlarge", spot)]


def test_starting_a_spot_box_waits_for_its_request_to_settle(
    fake_ec2: FakeEC2,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ec2.time, "sleep", lambda seconds: None)
    fake_ec2.instances = [{"InstanceId": "i-spot", "SpotInstanceRequestId": "sir-1"}]
    fake_ec2.request_states = [
        ("active", "marked-for-stop"),
        ("active", "marked-for-stop"),
        ("disabled", "instance-stopped-by-user"),
    ]

    ec2.start_box("us-west-2", "i-spot")

    names = [name for name, _ in fake_ec2.calls]
    assert names.count("describe_spot_instance_requests") == 3
    assert names[-1] == "start_instances"


def test_a_spot_box_aws_stopped_is_left_for_aws_to_start(
    fake_ec2: FakeEC2,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ec2.time, "sleep", lambda seconds: None)
    fake_ec2.instances = [{"InstanceId": "i-spot", "SpotInstanceRequestId": "sir-1"}]
    fake_ec2.request_states = [("disabled", "instance-stopped-no-capacity")]

    with pytest.raises(RuntimeError, match="starts again on its own when capacity returns"):
        ec2.start_box("us-west-2", "i-spot")

    assert "start_instances" not in [name for name, _ in fake_ec2.calls]


def test_an_on_demand_box_starts_at_once(fake_ec2: FakeEC2) -> None:
    fake_ec2.instances = [{"InstanceId": "i-od"}]

    ec2.start_box("us-west-2", "i-od")

    assert [name for name, _ in fake_ec2.calls] == ["describe_instances", "start_instances"]

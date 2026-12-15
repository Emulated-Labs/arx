"""EC2 boxes: launched, listed, stopped, started and terminated by tag.

A box is an instance tagged `arx:box=<name>`. The tags are the source of truth, so any machine with
the same AWS account sees the same boxes. Nothing here terminates an instance except `terminate`,
which the CLI only calls on an explicit `arx box rm`.
"""

from __future__ import annotations

import functools
import time
import urllib.request
from pathlib import Path

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ClientError

from arx.instances import EC2, ON_DEMAND, SPOT, BoxInfo
from arx.settings import Settings, load_records, ssh_dir

TAG = "arx:box"
KEY_NAME = "arx"
SECURITY_GROUP_NAME = "arx-ssh"
CAPACITY_ERRORS = ("InsufficientInstanceCapacity", "Unsupported")

# A spot box is a persistent request that AWS stops, not terminates, when it takes the capacity
# back, and starts again by itself when capacity returns: the disk and every run on it are kept,
# and a run's clock only counts while its container is up (supervise.sh), so it resumes with the
# budget it had left. No price is set, so the most it is ever charged is the on-demand price.
SPOT_OPTIONS = {
    "MarketType": "spot",
    "SpotOptions": {"SpotInstanceType": "persistent", "InstanceInterruptionBehavior": "stop"},
}

# The AWS Deep Learning base image: NVIDIA driver, Docker and the NVIDIA container toolkit.
AMI_PARAMETER = (
    "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
)


def _ec2(region: str, timeout: float | None = None) -> BaseClient:
    """An EC2 client; with `timeout`, one that gives up quickly (short connect and read
    timeouts, one retry) instead of botocore's minute-long defaults."""
    if timeout is None:
        return boto3.client("ec2", region_name=region)
    config = Config(
        connect_timeout=timeout,
        read_timeout=timeout,
        retries={"max_attempts": 2, "mode": "standard"},
    )
    return boto3.client("ec2", region_name=region, config=config)


def box_regions(settings: Settings) -> list[str]:
    """Every region to look in for boxes: the launch region, then the configured `regions`, or,
    when none are configured, every region this machine holds a key for or launched a run in.
    So a box is found wherever it is, without pointing ARX_REGION at it first."""
    if settings.regions:
        return list(dict.fromkeys([settings.region, *settings.regions]))

    keys = sorted(ssh_dir().glob(f"{KEY_NAME}-*.pem"))
    with_keys = [path.stem.removeprefix(f"{KEY_NAME}-") for path in keys]
    with_runs = [
        record["region"]
        for record in load_records("runs")
        if record.get("region") and record.get("cloud", EC2) == EC2
    ]
    return list(dict.fromkeys([settings.region, *with_keys, *with_runs]))


def key_path(region: str) -> Path:
    return ssh_dir() / f"{KEY_NAME}-{region}.pem"


def ensure_key_pair(region: str) -> Path:
    """The key every box is launched with, created once per region and kept in ~/.config/arx/ssh."""
    path = key_path(region)
    ec2 = _ec2(region)
    try:
        ec2.describe_key_pairs(KeyNames=[KEY_NAME])
        exists = True
    except ClientError:
        exists = False

    if exists and path.is_file():
        return path
    if exists:
        raise RuntimeError(
            f"key pair {KEY_NAME!r} exists in {region} but {path} is missing; "
            f"delete the key pair in AWS or copy the .pem there"
        )

    response = ec2.create_key_pair(KeyName=KEY_NAME, KeyType="ed25519")
    path.write_text(response["KeyMaterial"])
    path.chmod(0o600)
    return path


def ensure_security_group(region: str) -> str:
    """A group that admits ssh from this machine's current public address (added on demand)."""
    ec2 = _ec2(region)
    by_name = [{"Name": "group-name", "Values": [SECURITY_GROUP_NAME]}]
    found = ec2.describe_security_groups(Filters=by_name)["SecurityGroups"]
    if found:
        group_id = found[0]["GroupId"]
    else:
        default_vpcs = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])
        vpc_id = default_vpcs["Vpcs"][0]["VpcId"]
        group_id = ec2.create_security_group(
            GroupName=SECURITY_GROUP_NAME,
            Description="ssh into arx boxes",
            VpcId=vpc_id,
        )["GroupId"]

    my_address = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=10).read()
    cidr = my_address.decode().strip() + "/32"
    try:
        ec2.authorize_security_group_ingress(
            GroupId=group_id,
            IpPermissions=[
                {
                    "IpProtocol": "tcp",
                    "FromPort": 22,
                    "ToPort": 22,
                    "IpRanges": [{"CidrIp": cidr, "Description": "arx"}],
                }
            ],
        )
    except ClientError as error:
        if error.response["Error"]["Code"] != "InvalidPermission.Duplicate":
            raise
    return group_id


@functools.cache
def allow_this_machine(region: str) -> str:
    """`ensure_security_group`, once per process: a laptop whose public address changed (new
    network, Wi-Fi reconnect) can reach its boxes again on its next command."""
    return ensure_security_group(region)


def launch_box(region: str, name: str, instance_type: str, disk_gb: int, spot: bool = False) -> str:
    """Launch a box and return its instance id: on demand, or with `spot` as a persistent spot
    request that is stopped on interruption (SPOT_OPTIONS)."""
    ec2 = _ec2(region)
    ssm = boto3.client("ssm", region_name=region)
    ami_id = ssm.get_parameter(Name=AMI_PARAMETER)["Parameter"]["Value"]
    root_device = ec2.describe_images(ImageIds=[ami_id])["Images"][0]["RootDeviceName"]
    ensure_key_pair(region)
    group_id = ensure_security_group(region)

    launch = {
        "ImageId": ami_id,
        "InstanceType": instance_type,
        "KeyName": KEY_NAME,
        "SecurityGroupIds": [group_id],
        "MinCount": 1,
        "MaxCount": 1,
        "BlockDeviceMappings": [
            {
                "DeviceName": root_device,
                "Ebs": {"VolumeSize": disk_gb, "VolumeType": "gp3", "DeleteOnTermination": True},
            }
        ],
        "TagSpecifications": [
            {
                "ResourceType": "instance",
                "Tags": [{"Key": TAG, "Value": name}, {"Key": "Name", "Value": f"arx-{name}"}],
            }
        ],
    }
    if spot:
        launch["InstanceMarketOptions"] = SPOT_OPTIONS

    # GPU capacity differs by availability zone: try every zone that offers the type.
    tried = []
    for zone, subnet_id in _default_subnets(region, instance_type):
        try:
            response = ec2.run_instances(**launch, SubnetId=subnet_id)
        except ClientError as error:
            if error.response["Error"]["Code"] not in CAPACITY_ERRORS:
                raise
            tried.append(zone)
            continue
        return response["Instances"][0]["InstanceId"]
    market = "spot " if spot else ""
    without_spot = ", without --spot" if spot else ""
    raise RuntimeError(
        f"no {market}capacity for {instance_type} in {', '.join(tried) or region}; try again "
        f"later, another --instance{without_spot}, or another region (ARX_REGION)"
    )


def _default_subnets(region: str, instance_type: str) -> list[tuple[str, str]]:
    """The default subnet of every availability zone that offers this instance type."""
    ec2 = _ec2(region)
    offerings = ec2.describe_instance_type_offerings(
        LocationType="availability-zone",
        Filters=[{"Name": "instance-type", "Values": [instance_type]}],
    )["InstanceTypeOfferings"]
    zones = {offering["Location"] for offering in offerings}
    subnets = ec2.describe_subnets(Filters=[{"Name": "default-for-az", "Values": ["true"]}])
    return sorted(
        (subnet["AvailabilityZone"], subnet["SubnetId"])
        for subnet in subnets["Subnets"]
        if subnet["AvailabilityZone"] in zones
    )


def list_boxes(region: str, timeout: float | None = None) -> list[BoxInfo]:
    """The boxes of one region, oldest first: every tagged instance that is not terminated."""
    ec2 = _ec2(region, timeout)
    filters = [
        {"Name": "tag-key", "Values": [TAG]},
        {
            "Name": "instance-state-name",
            "Values": ["pending", "running", "stopping", "stopped"],
        },
    ]
    reservations = ec2.describe_instances(Filters=filters)["Reservations"]
    boxes = [
        _box_info(instance, region)
        for reservation in reservations
        for instance in reservation["Instances"]
    ]
    return sorted(boxes, key=lambda box: box.launched_at)


def wait_for_state(region: str, instance_id: str, state: str) -> None:
    waiter_names = {
        "running": "instance_running",
        "stopped": "instance_stopped",
        "terminated": "instance_terminated",
    }
    _ec2(region).get_waiter(waiter_names[state]).wait(InstanceIds=[instance_id])


def start_box(region: str, instance_id: str) -> None:
    """Start a stopped box. A spot box can be started only once its request has settled: after
    `arx box stop` AWS holds the request in a passing state (marked-for-stop) for a while and
    refuses a start, so this waits for it; a spot box that AWS itself stopped to take its capacity
    back cannot be started by hand at all (AWS starts it again when capacity returns), which is
    said instead of failing."""
    ec2 = _ec2(region)
    request_id = _spot_request_id(ec2, instance_id)
    if request_id:
        _wait_until_startable(ec2, request_id)
    ec2.start_instances(InstanceIds=[instance_id])


def _spot_request_id(ec2: BaseClient, instance_id: str) -> str | None:
    reservations = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"]
    for reservation in reservations:
        for instance in reservation["Instances"]:
            if instance.get("SpotInstanceRequestId"):
                return instance["SpotInstanceRequestId"]
    return None


def _wait_until_startable(
    ec2: BaseClient,
    request_id: str,
    seconds: float = 600,
    poll: float = 10,
) -> None:
    """Wait until a stopped spot box's request lets it start: `disabled` after a stop by hand.
    Any other stopped status (by price, for lack of capacity) means AWS stopped it and will start
    it again itself."""
    deadline = time.monotonic() + seconds
    while True:
        response = ec2.describe_spot_instance_requests(SpotInstanceRequestIds=[request_id])
        request = response["SpotInstanceRequests"][0]
        status = request.get("Status", {}).get("Code", "")
        if request["State"] == "disabled" and status == "instance-stopped-by-user":
            return
        if status.startswith("instance-stopped-") and status != "instance-stopped-by-user":
            raise RuntimeError(
                f"AWS stopped this spot box to take its capacity back ({status}); it starts "
                "again on its own when capacity returns, and its runs resume then"
            )
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"this spot box's request is still {request['State']} ({status}) after "
                f"{seconds:.0f} s; try `arx box start` again in a few minutes"
            )
        time.sleep(poll)


def stop_box(region: str, instance_id: str) -> None:
    _ec2(region).stop_instances(InstanceIds=[instance_id])


def terminate_box(region: str, instance_id: str) -> None:
    """Terminate a box. A spot box's persistent request is cancelled first: terminating the
    instance alone leaves the request open, and AWS would launch a new box from it."""
    ec2 = _ec2(region)
    reservations = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"]
    request_ids = [
        instance["SpotInstanceRequestId"]
        for reservation in reservations
        for instance in reservation["Instances"]
        if instance.get("SpotInstanceRequestId")
    ]
    if request_ids:
        ec2.cancel_spot_instance_requests(SpotInstanceRequestIds=request_ids)
    ec2.terminate_instances(InstanceIds=[instance_id])


def _box_info(instance: dict, region: str) -> BoxInfo:
    tags = {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}
    return BoxInfo(
        name=tags[TAG],
        instance_id=instance["InstanceId"],
        instance_type=instance["InstanceType"],
        state=instance["State"]["Name"],
        public_ip=instance.get("PublicIpAddress"),
        launched_at=instance["LaunchTime"],
        region=region,
        market=SPOT if instance.get("InstanceLifecycle") == SPOT else ON_DEMAND,
        spot_request_id=instance.get("SpotInstanceRequestId"),
    )

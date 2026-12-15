"""Compute Engine boxes: launched, listed, stopped, started and deleted by label, through gcloud.

A box is a VM labelled `arx-box=<name>` in the project that config.toml's [gce] table names. The
labels are the source of truth, as EC2's tags are (ec2.py). Every call is a `gcloud` command, run
as whoever is signed in to it (`gcloud auth login`): arx keeps no Google credential and needs no
Google library. Nothing here deletes a VM except `terminate_box`, which the CLI only calls on an
explicit `arx box rm`, and a launch that is interrupted while its request is still waiting.

A box is reached as an EC2 box is: over ssh as `ubuntu`, with a key of arx's own that the VM is
created with, through a firewall rule that admits this machine's public address. It has no
service account, and its containers cannot ask its metadata server anything but DNS
(STARTUP_SCRIPT), so nothing on it, a run's containers included, can act in the project or read
what the project says of the VM.

Compute Engine is where the TPUs are. A TPU slice is a machine type (ct6e-standard-4t is four v6e
chips; instances.py), created like any other VM. Google's older Cloud TPU API (`gcloud compute
tpus`) is not used: it is no longer developed and has no machines past v6e. A TPU machine is
unlike any other box in two ways:

    capacity   There is rarely one to be had on demand, so [gce] provisioning says how to ask
               (PROVISIONING), and `arx run --spot` asks for a spot machine.
    stops      A stopped one has given its chips back to the zone, so a start asks for a machine
               again, and Google may have none (start_box). A spot machine that Google takes
               back is stopped, not deleted: its disk and its runs are kept for the next start.
               (Stopped and started on one-chip spot machines, 2026-12-03. Google's pages say a
               TPU machine cannot be, of its older Cloud TPU API and of flex-start groups.)

It boots Google's Ubuntu image for TPUs, which binds the chips so that a container can be given
them (tpu.py). Any other machine type boots plain Ubuntu, which is enough to try arx on Compute
Engine without a TPU.
"""

from __future__ import annotations

import functools
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arx.instances import (
    FLEX_START,
    GCE,
    ON_DEMAND,
    RESERVATION,
    SPOT,
    SSH_USER,
    BoxInfo,
    find_instance_type,
)
from arx.settings import GceSettings, ssh_dir

if TYPE_CHECKING:
    from arx.box import Box

LABEL = "arx-box"
NETWORK_TAG = "arx-box"
FIREWALL_RULE = "arx-ssh"
KEY_NAME = "arx-gce"

# Google's Ubuntu images, as (project, family). The one for TPU machines has the chips bound to
# vfio-pci, their device nodes open to every user and the kernel flags libtpu wants. Neither has
# Docker, which STARTUP_SCRIPT installs.
TPU_IMAGE = ("ubuntu-os-accelerator-images", "ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e")
PLAIN_IMAGE = ("ubuntu-os-cloud", "ubuntu-2404-lts-amd64")

# How a machine is asked for ([gce] provisioning, or `--spot`), in Compute Engine's words:
#   on-demand    kept until it is deleted; for TPUs, the capacity least often there
#   spot         cheaper, and Google may take the machine back at any time
#   flex-start   the zone delivers the machine when it can, within flex_wait_seconds, and Google
#                deletes it max_run_hours after it starts
#   reservation  a machine of the reservation [gce] reservation names, one booked ahead for a
#                span of days (a future reservation in calendar mode)
PROVISIONING = {
    ON_DEMAND: "STANDARD",
    SPOT: "SPOT",
    FLEX_START: "FLEX_START",
    RESERVATION: "RESERVATION_BOUND",
}

# Compute Engine's states in EC2's words, which the rest of arx reads. TERMINATED is Compute
# Engine's word for stopped: a deleted VM is not listed at all.
STATES = {
    "PENDING": "pending",
    "PROVISIONING": "pending",
    "STAGING": "pending",
    "RUNNING": "running",
    "STOPPING": "stopping",
    "SUSPENDING": "stopping",
    "TERMINATED": "stopped",
    "SUSPENDED": "stopped",
}

# Written by STARTUP_SCRIPT once the box is set up; a launch waits for it (wait_until_set_up).
READY_MARKER = "/var/lib/arx-ready"

# Runs as root on every boot (the first sets the machine up, later ones find it done).
#  - The metadata server: a unit that runs before Docker, and that Docker requires, drops what a
#    container sends to the server's address, all but DNS. The address is also the VM's resolver,
#    which image builds and containers ask by name, so port 53 stays open. raw PREROUTING sees
#    only packets that come in through an interface, never the host's own, so the host keeps its
#    metadata server, and no chain of Docker's can come first.
#  - The vBar agent, on a TPU machine (the one image that has its unit): a drop-in has it make
#    its Unix socket open to every user, where Google's image leaves it to root alone, since a
#    run's agent is not root and reaches the vBar agent through that socket (tpu.py). The umask is
#    the agent's own, so each socket it makes as it starts is open, which a change of the file's
#    mode after a start is not. The first boot restarts the agent to make it so; later boots find
#    the drop-in already read.
#  - Docker, with its build and Compose plugins, from Ubuntu's own packages: Google's images come
#    without. A new VM's first boot can hold the package lock for a while, so the install waits.
#  - READY_MARKER last, and only with Docker answering.
STARTUP_SCRIPT = r"""#!/bin/bash
set -u
cat > /usr/local/sbin/arx-metadata-guard << 'GUARD'
#!/bin/sh
for RULE in "-p udp --dport 53 -j RETURN" "-p tcp --dport 53 -j RETURN" "-j DROP"; do
  iptables -t raw -C PREROUTING -d 169.254.169.254 $RULE 2> /dev/null \
    || iptables -t raw -A PREROUTING -d 169.254.169.254 $RULE
done
GUARD
chmod 755 /usr/local/sbin/arx-metadata-guard
cat > /etc/systemd/system/arx-metadata-guard.service << 'UNIT'
[Unit]
Description=Keep containers away from the metadata server
Before=docker.service
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/arx-metadata-guard
[Install]
WantedBy=multi-user.target
UNIT
mkdir -p /etc/systemd/system/docker.service.d
cat > /etc/systemd/system/docker.service.d/arx.conf << 'UNIT'
[Unit]
After=arx-metadata-guard.service
Requires=arx-metadata-guard.service
UNIT
systemctl daemon-reload
systemctl enable --now arx-metadata-guard.service

VBAR=snap.vbarcontrolagent.vbarcontrolagent.service
if systemctl cat $VBAR > /dev/null 2>&1; then
  mkdir -p /etc/systemd/system/$VBAR.d
  printf '[Service]\nUMask=0000\n' > /etc/systemd/system/$VBAR.d/arx.conf
  systemctl daemon-reload
  [ "$(stat -c %a /run/tpu-plugin/vbar.sock 2> /dev/null)" = 777 ] || systemctl restart $VBAR
fi

if ! command -v docker > /dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq -o DPkg::Lock::Timeout=300 \
    docker.io docker-buildx docker-compose-v2
fi
systemctl enable --now docker
systemctl is-active --quiet arx-metadata-guard.service \
  && docker info > /dev/null 2>&1 \
  && touch /var/lib/arx-ready
"""


class GcloudError(RuntimeError):
    """A gcloud command that failed, with what it said."""


def _gcloud(project: str, *arguments: str, timeout: float | None = None) -> Any:
    """Run a gcloud command in the project and return what it printed, read as JSON (None when it
    printed nothing). `timeout` bounds the call, for callers that must not wait long."""
    argv = ["gcloud", *arguments, "--project", project, "--format", "json", "--quiet"]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise RuntimeError(
            "Compute Engine boxes need the gcloud command (https://cloud.google.com/sdk), signed "
            "in with `gcloud auth login`"
        ) from None
    except subprocess.TimeoutExpired:
        raise GcloudError(
            f"gcloud {' '.join(arguments[:3])} timed out after {timeout:g}s"
        ) from None
    if result.returncode != 0:
        raise GcloudError(_said(result.stderr) or f"gcloud exited {result.returncode}")
    return json.loads(result.stdout) if result.stdout.strip() else None


def _said(stderr: str) -> str:
    """What a failed gcloud command said, on one line: its error, without the warnings printed
    before it, the lines that only say where to read more, or, when the error comes as a code
    with details, anything of the details but their message."""
    lines = [line.strip(" -") for line in stderr.strip().splitlines()]
    errors = [index for index, line in enumerate(lines) if line.startswith("ERROR: ")]
    lines = lines[errors[0] :] if errors else lines
    kept = [line for line in lines if line and not line.startswith(("WARNING", "To "))]
    text = " ".join(kept).removeprefix("ERROR: ").replace("Could not fetch resource: ", "")
    return re.sub(r" errorDetails: .*? message: ", ": ", text)[:400]


def require_project(gce: GceSettings) -> str:
    if not gce.project:
        raise ValueError(
            "Compute Engine boxes need a project: set `project` in the [gce] table of "
            "~/.config/arx/config.toml"
        )
    return gce.project


def require_zone(gce: GceSettings) -> str:
    if not gce.zone:
        raise ValueError(
            "a Compute Engine box is launched in a zone: set `zone` in the [gce] table of "
            "~/.config/arx/config.toml (`gcloud compute machine-types list --filter name=<type>` "
            "lists the zones that offer a machine type)"
        )
    return gce.zone


def key_path() -> Path:
    return ssh_dir() / KEY_NAME


def ensure_key() -> Path:
    """The key every Compute Engine box is created with, made once and kept in
    ~/.config/arx/ssh, its public half beside it."""
    path = key_path()
    if not path.is_file():
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "arx", "-f", str(path)],
            check=True,
        )
    return path


def ensure_firewall(project: str, network: str) -> None:
    """A rule on the boxes' network that admits ssh to them from this machine's current public
    address (added on demand), as ec2.ensure_security_group does."""
    my_address = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=10).read()
    cidr = my_address.decode().strip() + "/32"
    by_name = ["--filter", f"name={FIREWALL_RULE}"]
    found = _gcloud(project, "compute", "firewall-rules", "list", *by_name)
    if not found:
        create = ["compute", "firewall-rules", "create", FIREWALL_RULE]
        create += ["--network", network, "--direction", "INGRESS", "--allow", "tcp:22"]
        create += ["--source-ranges", cidr, "--target-tags", NETWORK_TAG]
        create += ["--description", "ssh into arx boxes"]
        _gcloud(project, *create)
        return

    rule = found[0]
    if rule["network"].rsplit("/", 1)[-1] != network:
        raise RuntimeError(
            f"firewall rule {FIREWALL_RULE} is on network {rule['network'].rsplit('/', 1)[-1]}, "
            f"and config.toml's [gce] network is {network}; delete the rule or set the network"
        )
    admitted = rule.get("sourceRanges", [])
    if cidr not in admitted:
        update = ["compute", "firewall-rules", "update", FIREWALL_RULE]
        _gcloud(project, *update, "--source-ranges", ",".join([*admitted, cidr]))


@functools.cache
def allow_this_machine(project: str, network: str) -> None:
    """`ensure_firewall`, once per process: a laptop whose public address changed (new network,
    Wi-Fi reconnect) can reach its boxes again on its next command."""
    ensure_firewall(project, network)


def launch_box(
    gce: GceSettings,
    name: str,
    machine_type: str,
    disk_gb: int,
    spot: bool = False,
) -> BoxInfo | None:
    """Create a box in the [gce] zone and return its BoxInfo when gcloud prints it (None
    otherwise): asked for as [gce] provisioning says, or as a spot machine with `spot`. A zone
    with no machine to give, or no quota for it, refuses in Google's words."""
    project = require_project(gce)
    zone = require_zone(gce)
    machine = find_instance_type(machine_type)
    is_tpu = machine is not None and machine.tpu is not None
    provisioning = SPOT if spot else gce.provisioning

    public_key = ensure_key().with_suffix(".pub").read_text().strip()
    allow_this_machine(project, gce.network)
    image_project, image_family = TPU_IMAGE if is_tpu else PLAIN_IMAGE
    instance = f"arx-{name}"
    create = ["compute", "instances", "create", instance, "--machine-type", machine_type]
    create += ["--zone", zone, "--image-project", image_project, "--image-family", image_family]

    # TPU v6e machines boot only from Hyperdisk, and take only a gVNIC network card.
    disk_type = "hyperdisk-balanced" if is_tpu else "pd-balanced"
    create += ["--boot-disk-size", f"{disk_gb}GB", "--boot-disk-type", disk_type]
    create += ["--network-interface", f"network={gce.network},nic-type=GVNIC"]
    create += ["--tags", NETWORK_TAG, "--labels", f"{LABEL}={name}"]

    # Only arx's key logs in: not the project's keys, and not OS Login, which would ignore it.
    logins = f"enable-oslogin=FALSE,block-project-ssh-keys=TRUE,ssh-keys={SSH_USER}:{public_key}"
    create += ["--metadata", logins]

    # No identity in the project for anything on the box to use.
    create += ["--no-service-account", "--no-scopes"]
    if is_tpu:
        # A TPU machine cannot move to another host for maintenance.
        create += ["--maintenance-policy", "TERMINATE"]
    create += provisioning_flags(gce, provisioning)

    print(f"asking {zone} for {machine_type} ({provisioning})")

    # The startup script goes in as a file: its commas would split a --metadata value.
    with tempfile.NamedTemporaryFile("w", suffix=".sh") as script:
        script.write(STARTUP_SCRIPT)
        script.flush()
        create += ["--metadata-from-file", f"startup-script={script.name}"]
        try:
            created = _gcloud(project, *create)
        except GcloudError as error:
            raise RuntimeError(
                f"{zone} gave no {machine_type} ({provisioning}): {error}\n"
                "Try again later, or another zone or provisioning ([gce] in config.toml)"
            ) from None
        except KeyboardInterrupt:
            # The request may still be waiting, and would become a machine nobody asked for.
            print(f"deleting the request for {instance} in {zone}")
            terminate_box(project, zone, instance, check=False)
            raise
    if provisioning == FLEX_START:
        print(
            f"Google deletes a flex-start machine, with every run on it, {gce.max_run_hours} h "
            "after it starts: pull its runs before then"
        )
    if isinstance(created, list) and created and isinstance(created[0], dict):
        return _box_info(created[0])
    return None


def provisioning_flags(gce: GceSettings, provisioning: str) -> list[str]:
    """What `gcloud compute instances create` is told for one of PROVISIONING's ways of asking."""
    flags = ["--provisioning-model", PROVISIONING[provisioning]]
    if provisioning == FLEX_START:
        flags += ["--request-valid-for-duration", f"{gce.flex_wait_seconds}s"]
        flags += ["--max-run-duration", f"{gce.max_run_hours}h"]
        flags += ["--instance-termination-action", "DELETE"]
    if provisioning == RESERVATION:
        flags += ["--reservation-affinity", "specific", "--reservation", gce.reservation]
    else:
        # Never a reservation that happens to match: only the one that was named.
        flags += ["--reservation-affinity", "none"]
    return flags


def wait_until_set_up(box: Box, seconds: float = 1200) -> None:
    """Wait for a new box's STARTUP_SCRIPT to finish, before anything is put on the box: the
    metadata guard in place and Docker installed behind it."""
    deadline = time.monotonic() + seconds
    while box.run(f"test -f {READY_MARKER}", check=False).returncode != 0:
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"box {box.name} was not set up within {seconds:.0f} s; its startup script's "
                "output is in `sudo journalctl -u google-startup-scripts` on the box"
            )
        time.sleep(10)


def list_boxes(gce: GceSettings, timeout: float | None = None) -> list[BoxInfo]:
    """The project's boxes in every zone, oldest first: every labelled VM that still exists."""
    project = require_project(gce)
    labelled = ["--filter", f"labels.{LABEL}:*"]
    instances = _gcloud(project, "compute", "instances", "list", *labelled, timeout=timeout)
    boxes = [_box_info(instance) for instance in instances or []]
    return sorted(boxes, key=lambda box: box.launched_at)


def wait_until_running(project: str, zone: str, instance: str, seconds: float = 600) -> None:
    deadline = time.monotonic() + seconds
    while True:
        described = _gcloud(project, "compute", "instances", "describe", instance, "--zone", zone)
        if described["status"] == "RUNNING":
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"{instance} is still {described['status']} after {seconds:.0f} s")
        time.sleep(5)


def start_box(project: str, zone: str, instance: str) -> None:
    """Start a stopped box, and wait for Google's answer. A start asks the zone for a machine
    again, and a zone with none to give (a TPU zone, often) says so only as the request ends, so
    this does not return before it has: a refusal is raised with Google's reason."""
    _gcloud(project, "compute", "instances", "start", instance, "--zone", zone)


def stop_box(project: str, zone: str, instance: str) -> None:
    _gcloud(project, "compute", "instances", "stop", instance, "--zone", zone, "--async")


def terminate_box(project: str, zone: str, instance: str, check: bool = True) -> None:
    """Delete a box, its disk with it; a flex-start request still waiting is withdrawn the same
    way. With `check` false, a VM that is already gone is ignored silently and any other failure
    is printed to stderr so a leaked request is not hidden."""
    try:
        _gcloud(project, "compute", "instances", "delete", instance, "--zone", zone)
    except GcloudError as error:
        if check:
            raise
        if "was not found" not in str(error).lower():
            print(f"warning: could not delete {instance} in {zone}: {error}", file=sys.stderr)


def _box_info(instance: dict) -> BoxInfo:
    addresses = [
        access.get("natIP")
        for interface in instance.get("networkInterfaces", [])
        for access in interface.get("accessConfigs", [])
    ]
    asked_as = instance.get("scheduling", {}).get("provisioningModel", PROVISIONING[ON_DEMAND])
    markets = {model: market for market, model in PROVISIONING.items()}
    # When the machine last started, as EC2's launch time is: a box's time up is counted from it.
    started = instance.get("lastStartTimestamp") or instance["creationTimestamp"]
    return BoxInfo(
        name=instance["labels"][LABEL],
        instance_id=instance["name"],
        instance_type=instance["machineType"].rsplit("/", 1)[-1],
        state=STATES.get(instance["status"], instance["status"].lower()),
        public_ip=next((address for address in addresses if address), None),
        launched_at=datetime.fromisoformat(started),
        region=instance["zone"].rsplit("/", 1)[-1],
        market=markets.get(asked_as, ON_DEMAND),
        cloud=GCE,
    )

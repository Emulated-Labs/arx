"""An image's own settings (Env, User, WorkingDir), computed from its Dockerfile as Docker sets
them, for an image Modal builds (modal_images.py) and no registry describes.

A Modal run starts the supervisor with exactly the image's environment (modal_start.sh), since
Modal adds variables of its own to every image it starts. An image pushed to a registry carries its
settings in its config (registry.image_config). An image Modal builds does not show them, so they
are computed here as Docker does: the base image's config, read from its registry by digest, then
the Dockerfile's ARG, ENV, USER and WORKDIR instructions of the stages that lead to the last one,
with Docker's variable substitution. Nothing is built or run.

The base image's config is read anonymously, as `docker pull` reads a public image, and kept under
<arx home>/base-images/ by the digest it was read at.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from arx.settings import home

DOCKER_HUB = "registry-1.docker.io"

MANIFEST_TYPES = (
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
)

# The instructions that change what this module computes. Every other instruction (RUN, COPY,
# LABEL, ...) leaves Env, User and WorkingDir as they are.
TRACKED = ("FROM", "ARG", "ENV", "USER", "WORKDIR")

# A heredoc marker in an instruction: <<WORD, <<-WORD (tabs stripped), quoted or not.
HEREDOC = re.compile(r"<<(-?)([\"']?)([A-Za-z_][A-Za-z0-9_]*)\2")


@dataclass
class Stage:
    """One build stage's settings as they stand after its instructions so far."""

    env: list[tuple[str, str]]
    user: str
    workdir: str
    args: dict[str, str] = field(default_factory=dict)

    def config(self) -> dict:
        return {
            "Env": [f"{name}={value}" for name, value in self.env],
            "User": self.user,
            "WorkingDir": self.workdir,
        }

    def variables(self) -> dict[str, str]:
        """What a ${...} in this stage sees: its ARGs, then its ENV over them, as in Docker."""
        return {**self.args, **dict(self.env)}

    def set_env(self, name: str, value: str) -> None:
        """Set a variable in place when it exists (Docker keeps its position), else add it."""
        for index, (existing, _) in enumerate(self.env):
            if existing == name:
                self.env[index] = (name, value)
                return
        self.env.append((name, value))


def instructions(text: str) -> list[tuple[str, str]]:
    """The Dockerfile's instructions as (KEYWORD, arguments), with line continuations joined and
    comments dropped, honouring an `# escape=` parser directive."""
    escape = "\\"
    lines = text.splitlines()
    for line in lines:
        directive = re.match(r"^\s*#\s*([a-zA-Z]+)\s*=\s*(\S+)\s*$", line)
        if not directive:
            break
        if directive.group(1).lower() == "escape":
            escape = directive.group(2)

    result: list[tuple[str, str]] = []
    pending = ""
    index = 0
    while index < len(lines):
        raw = lines[index]
        index += 1
        stripped = raw.strip()
        if not pending and (not stripped or stripped.startswith("#")):
            continue
        if pending and stripped.startswith("#"):
            continue
        if stripped.endswith(escape):
            pending += raw.rstrip()[: -len(escape)] + " "
            continue
        full = (pending + raw).strip()
        pending = ""
        if not full:
            continue
        keyword, _, rest = full.partition(" ")
        result.append((keyword.upper(), rest.strip()))

        # A heredoc (`<<WORD`, `<<-WORD`, `<<'WORD'`) takes every following line up to its
        # terminator into this instruction, so none of them is read as an instruction.
        for strip_tabs, _, word in HEREDOC.findall(full):
            while index < len(lines):
                body = lines[index].lstrip("\t") if strip_tabs else lines[index]
                index += 1
                if body == word:
                    break
    if pending.strip():
        keyword, _, rest = pending.strip().partition(" ")
        result.append((keyword.upper(), rest.strip()))
    return result


def substitute(word: str, variables: dict[str, str], escape: str = "\\") -> str:
    """Docker's variable substitution: $NAME, ${NAME}, ${NAME:-word} and ${NAME:+word}, with the
    escape character keeping a `$` literal."""
    result = []
    index = 0
    while index < len(word):
        char = word[index]
        if char == escape and index + 1 < len(word) and word[index + 1] == "$":
            result.append("$")
            index += 2
            continue
        if char != "$":
            result.append(char)
            index += 1
            continue
        if index + 1 < len(word) and word[index + 1] == "{":
            end = word.index("}", index)
            body = word[index + 2 : end]
            index = end + 1
            match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?::([-+])(.*))?$", body, re.S)
            if not match:
                raise ValueError(f"unsupported substitution ${{{body}}}")
            name, operator, alternative = match.groups()
            value = variables.get(name)
            if operator == "-":
                result.append(value if value else substitute(alternative, variables, escape))
            elif operator == "+":
                result.append(substitute(alternative, variables, escape) if value else "")
            else:
                result.append(value or "")
            continue
        match = re.match(r"[A-Za-z_][A-Za-z0-9_]*", word[index + 1 :])
        if not match:
            result.append("$")
            index += 1
            continue
        result.append(variables.get(match.group(0), ""))
        index += 1 + len(match.group(0))
    return "".join(result)


def words(arguments: str, escape: str = "\\") -> list[str]:
    """The arguments split into words as Docker splits ENV and ARG: whitespace outside quotes
    separates words, quotes are removed, and the escape character keeps the next character. A
    `$` stays as written, for substitute() to read afterwards."""
    result: list[str] = []
    current: list[str] = []
    quote: str | None = None
    started = False
    index = 0
    while index < len(arguments):
        char = arguments[index]
        if quote is None and char.isspace():
            if started:
                result.append("".join(current))
                current, started = [], False
            index += 1
            continue
        started = True
        if char == escape and quote != "'" and index + 1 < len(arguments):
            following = arguments[index + 1]
            # A `$` stays escaped for substitute(); anything else is taken as it is.
            current.append(escape + following if following == "$" else following)
            index += 2
            continue
        if char == "$" and quote == "'":
            # Single quotes keep a `$` literal, so substitute() is told to leave it.
            current.append(escape + "$")
            index += 1
            continue
        if char in "\"'" and quote is None:
            quote = char
        elif char == quote:
            quote = None
        else:
            current.append(char)
        index += 1
    if started:
        result.append("".join(current))
    return result


def assignments(arguments: str, variables: dict[str, str]) -> list[tuple[str, str]]:
    """The NAME=value pairs of an ENV, in either of Docker's forms: `ENV a=1 b="two words"`, or the
    old `ENV NAME the rest of the line`. Every value is substituted with the variables as they
    stood before the instruction, as Docker does."""
    split = words(arguments)
    if split and "=" not in split[0]:
        name, _, value = arguments.strip().partition(" ")
        return [(name, substitute(value.strip(), variables))]
    pairs = []
    for word in split:
        name, _, value = word.partition("=")
        pairs.append((name, substitute(value, variables)))
    return pairs


def image_reference(text: str) -> tuple[str, str, str]:
    """(registry, repository, tag or digest) of an image reference as `docker pull` reads it."""
    name, digest = (text.split("@", 1) + [""])[:2]
    first = name.split("/", 1)[0]
    if "/" in name and ("." in first or ":" in first or first == "localhost"):
        registry, path = name.split("/", 1)
    else:
        registry, path = DOCKER_HUB, name
    if registry in ("docker.io", "index.docker.io"):
        registry = DOCKER_HUB
    repository, _, tag = path.partition(":") if ":" in path.rsplit("/", 1)[-1] else (path, "", "")
    if registry == DOCKER_HUB and "/" not in repository:
        repository = f"library/{repository}"
    return registry, repository, digest or tag or "latest"


def _get(url: str, accept: tuple[str, ...], token: str | None) -> tuple[bytes, dict]:
    headers = {"Accept": ", ".join(accept)} if accept else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read(), dict(response.headers)


def _anonymous_token(registry: str, repository: str) -> str | None:
    """A pull token for a public repository, from the registry's own challenge (as Docker gets
    one with no login), or None when the registry asks for none."""
    try:
        _get(f"https://{registry}/v2/", (), None)
        return None
    except urllib.error.HTTPError as error:
        challenge = error.headers.get("WWW-Authenticate", "")
    if not challenge.lower().startswith("bearer"):
        return None
    params = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
    query = urllib.parse.urlencode(
        {"service": params.get("service", ""), "scope": f"repository:{repository}:pull"}
    )
    body, _ = _get(f"{params['realm']}?{query}", (), None)
    found = json.loads(body)
    return found.get("token") or found.get("access_token")


def base_config(reference: str) -> dict:
    """The linux/amd64 config (Env, User, WorkingDir, ...) of a public image, read by digest and
    kept under <arx home>/base-images/ once read."""
    registry, repository, ref = image_reference(reference)
    cache_dir = home() / "base-images"
    if ref.startswith("sha256:"):
        key = hashlib.sha256(f"{registry}/{repository}@{ref}".encode()).hexdigest()[:24]
        cached = cache_dir / f"{key}.json"
        if cached.is_file():
            return json.loads(cached.read_text())
    else:
        cached = None

    token = _anonymous_token(registry, repository)
    body, _ = _get(f"https://{registry}/v2/{repository}/manifests/{ref}", MANIFEST_TYPES, token)
    found = json.loads(body)
    if "manifests" in found:
        digest = next(
            entry["digest"]
            for entry in found["manifests"]
            if (entry.get("platform", {}).get("os"), entry.get("platform", {}).get("architecture"))
            == ("linux", "amd64")
        )
        body, _ = _get(
            f"https://{registry}/v2/{repository}/manifests/{digest}", MANIFEST_TYPES, token
        )
        found = json.loads(body)
    blob, _ = _get(
        f"https://{registry}/v2/{repository}/blobs/{found['config']['digest']}", (), token
    )
    config = json.loads(blob).get("config") or {}
    if cached is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(config))
    return config


def dockerfile_config(dockerfile: Path, base: Callable[[str], dict] = base_config) -> dict:
    """The last stage's Env, User and WorkingDir of the image `docker build` makes from the
    Dockerfile with no build arguments (arx passes none), as a registry's image config lists
    them."""
    global_args: dict[str, str] = {}
    stages: dict[str, Stage] = {}
    stage: Stage | None = None

    for keyword, arguments in instructions(dockerfile.read_text()):
        if keyword not in TRACKED:
            continue
        if keyword == "FROM":
            parts = [part for part in arguments.split() if not part.startswith("--")]
            source = substitute(parts[0], global_args)
            name = parts[2].lower() if len(parts) >= 3 and parts[1].upper() == "AS" else None
            if source.lower() in stages:
                parent = stages[source.lower()]
                stage = Stage(list(parent.env), parent.user, parent.workdir)
            else:
                config = base(source)
                env = [tuple(line.split("=", 1)) for line in config.get("Env") or [] if "=" in line]
                stage = Stage(env, config.get("User") or "", config.get("WorkingDir") or "")
            if name:
                stages[name] = stage
            continue

        if keyword == "ARG":
            for word in words(arguments):
                arg, has_default, default = word.partition("=")
                if stage is None:
                    global_args[arg] = default if has_default else global_args.get(arg, "")
                elif has_default:
                    stage.args[arg] = substitute(default, stage.variables())
                elif arg in global_args:
                    stage.args[arg] = global_args[arg]
            continue

        if stage is None:
            raise ValueError(f"{dockerfile}: {keyword} before the first FROM")
        variables = stage.variables()
        if keyword == "ENV":
            for name, value in assignments(arguments, variables):
                stage.set_env(name, value)
        elif keyword == "USER":
            stage.user = substitute(arguments.strip(), variables)
        elif keyword == "WORKDIR":
            path = substitute(arguments.strip(), variables)
            stage.workdir = posixpath.normpath(posixpath.join(stage.workdir or "/", path))

    if stage is None:
        raise ValueError(f"{dockerfile} has no FROM")
    return stage.config()

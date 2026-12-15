"""The credential a run's agent signs in with: chosen on this machine, sent to the run.

A run gets one credential, one line, kept in its root-only secrets; the supervisor reads it at the
start of each session. What the line holds is up to the agent's adapter, whose `credential` script
reads it. The manifest's `credential` names where the line comes from:

    antigravity  an Antigravity sign-in: agy's own sign-in file, refresh token included, base64
    claude       the Claude token in CLAUDE_CODE_OAUTH_TOKEN (shell or --env-file)
    codex        a Codex sign-in: an auth.json with the refresh token left out, base64
    grok         a Grok sign-in: its auth.json, refresh token included, base64
    muse         a Muse sign-in: the API key the sign-in minted for its subscription
    none         nothing: the CLI signs in with an API key from --env-file

With an API key in --env-file (the manifest's `api_key_env`) and no account named, a run sends no
credential line: the CLI signs in with the key.

An account is the HOME a vendor CLI signed in under, kept in ~/.config/arx/accounts/<agent>/<name>
(`arx login`). A Codex account's refresh token stays on this machine: when its access token would
not outlast a run, arx first has Codex refresh it (the adapter's `refresh` script), then sends the
run the access token alone. A Grok run takes the whole sign-in, so Grok refreshes its own access
token on the box for as long as the run lasts, and so does an Antigravity run, whose access token
lasts an hour and which agy refreshes itself. Tokens are never printed: only labels and expiry.
"""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arx.agents import Agent
from arx.settings import home

# Refresh when an access token would expire within this long after the run's budget is spent.
REFRESH_MARGIN_SECONDS = 3600

# Never send a run a credential with less than this left.
MIN_VALIDITY_SECONDS = 900
ACCOUNT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
GROK_SCOPE_PREFIX = "https://auth.x.ai::"


class CredentialError(RuntimeError):
    """No usable credential: the message says what to do (sign in again, add an account)."""


@dataclass(frozen=True)
class Credential:
    label: str
    value: str

    # When the access token expires (epoch seconds); None for one that does not (a Claude token).
    expires_at: float | None = None


@dataclass(frozen=True)
class Login:
    """What an account's sign-in gives a run: the line to send, until when it is good, and
    whether the vendor's CLI can refresh it."""

    value: str

    # None when the vendor does not say (a Muse API key).
    expires_at: float | None
    refreshable: bool


def accounts_dir(agent: Agent) -> Path:
    return home() / "accounts" / agent.name


def account_names(agent: Agent) -> list[str]:
    directory = accounts_dir(agent)
    if not directory.is_dir():
        return []
    return sorted(path.name for path in directory.iterdir() if path.is_dir())


def account_home(agent: Agent, name: str) -> Path:
    if not ACCOUNT_NAME.match(name):
        raise CredentialError(f"account names are letters, digits, '.', '_' and '-': {name!r}")
    return accounts_dir(agent) / name


def choose_credential(
    agent: Agent,
    run_seconds: float,
    account: str | None = None,
    environment: dict[str, str] | None = None,
) -> Credential | None:
    """The run's one credential, or None when the CLI signs in with an API key. `account` names
    an `arx login` account; without it an agent with an API key in `environment` uses the key, and
    otherwise its only account. For Claude it is CLAUDE_CODE_OAUTH_TOKEN, which then leaves the
    agent's environment. `run_seconds` is how long it must last."""
    environment = environment if environment is not None else {}
    if agent.credential == "claude":
        token = environment.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
        return Credential("from-environment", token) if token else None
    if agent.credential == "none":
        return None

    has_key = any(environment.get(name) for name in agent.api_key_env)
    if account is None and has_key:
        return None
    name = account or only_account(agent)
    credential = account_credential(agent, name, run_seconds)
    print(f"{agent.title} account:")
    print(describe_account(credential, run_seconds))
    return credential


def only_account(agent: Agent) -> str:
    """The agent's one `arx login` account, when a run names none."""
    names = account_names(agent)
    if not names:
        keys = " or ".join(agent.api_key_env) or "an API key"
        raise CredentialError(
            f"no {agent.title} account; sign in with `arx login {agent.name} <name>`, "
            f"or give {keys} in --env-file"
        )
    if len(names) > 1:
        raise CredentialError(
            f"{agent.title} has several accounts ({', '.join(names)}); choose one with --account"
        )
    return names[0]


def account_credential(agent: Agent, name: str, run_seconds: float) -> Credential:
    """An account's access token for a run of `run_seconds`, refreshed first by the vendor's CLI
    when it would expire before the run ends."""
    account = account_home(agent, name)
    if not account.is_dir():
        raise CredentialError(
            f"no {agent.title} account {name!r}; sign in with `arx login {agent.name} {name}`"
        )

    read = LOGIN_READERS[agent.credential]
    login = read(account)
    if login.expires_at is None:
        return Credential(name, login.value)

    run_end = time.time() + run_seconds
    if login.expires_at < run_end + REFRESH_MARGIN_SECONDS and login.refreshable:
        refresh_account(agent, account)
        login = read(account)

    if login.expires_at is None or login.expires_at < time.time() + MIN_VALIDITY_SECONDS:
        raise CredentialError(
            f"the {agent.title} account {name!r} has expired; sign in again with "
            f"`arx login {agent.name} {name}`"
        )
    return Credential(name, login.value, login.expires_at)


def refresh_account(agent: Agent, account: Path) -> None:
    """Refresh the account's sign-in now with the adapter's `refresh` script."""
    from arx.agents.local import run_script  # docker and the local box only when refreshing

    print(f"refreshing the {agent.title} sign-in in {account.name}")
    result = run_script(agent, "refresh", account, capture=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
        raise CredentialError(
            f"{agent.title} could not refresh the account {account.name!r} ({detail[0][:200]}); "
            f"sign in again with `arx login {agent.name} {account.name}`"
        )


def describe_account(credential: Credential, run_seconds: float) -> str:
    """The account's label and how long its token lasts, with a note when that is shorter than
    the run."""
    if credential.expires_at is None:
        return f"  {credential.label}"
    hours = (credential.expires_at - time.time()) / 3600
    note = ""
    if credential.expires_at < time.time() + run_seconds:
        note = "  shorter than the run"
    return f"  {credential.label:<20} good for {hours:5.1f} h{note}"


def _encode(value: dict[str, Any]) -> str:
    return base64.b64encode(json.dumps(value, separators=(",", ":")).encode()).decode()


def _jwt_expiry(token: str) -> float:
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    return float(claims["exp"])


def codex_login(account: Path) -> Login:
    """A ChatGPT sign-in's auth.json, as Codex reads it, with the refresh token left out: a run can
    use it until the access token expires and can never refresh it."""
    path = account / ".codex" / "auth.json"
    if not path.is_file():
        raise CredentialError(f"{account} has no Codex sign-in ({path} is missing)")
    auth = json.loads(path.read_text())
    tokens = auth.get("tokens") or {}
    if not tokens.get("access_token"):
        raise CredentialError(f"{path} holds no ChatGPT sign-in")
    access_only = {
        "auth_mode": auth.get("auth_mode", "chatgpt"),
        "OPENAI_API_KEY": None,
        "tokens": {**tokens, "refresh_token": ""},
        "last_refresh": auth.get("last_refresh"),
    }
    return Login(
        value=_encode(access_only),
        expires_at=_jwt_expiry(tokens["access_token"]),
        refreshable=bool(tokens.get("refresh_token")),
    )


def grok_login(account: Path) -> Login:
    """A Grok sign-in (~/.grok/auth.json), whole: with its refresh token, Grok renews the access
    token itself whenever it expires, so the sign-in lasts a run of any length and arx sends it
    without an expiry."""
    path = account / ".grok" / "auth.json"
    if not path.is_file():
        raise CredentialError(f"{account} has no Grok sign-in ({path} is missing)")
    auth = json.loads(path.read_text())
    refresh_tokens = [
        entry.get("refresh_token")
        for scope, entry in auth.items()
        if scope.startswith(GROK_SCOPE_PREFIX) and isinstance(entry, dict)
    ]
    if not any(refresh_tokens):
        raise CredentialError(f"{path} holds no Grok sign-in")
    return Login(value=_encode(auth), expires_at=None, refreshable=False)


def muse_login(account: Path) -> Login:
    """A Muse sign-in (~/.config/muse/auth.json): the API key it minted for the account's
    subscription, which is all a session needs. The sign-in's own token, which can mint more keys,
    stays here. Muse records no expiry for either and has no refresh."""
    path = account / ".config" / "muse" / "auth.json"
    if not path.is_file():
        raise CredentialError(f"{account} has no Muse sign-in ({path} is missing)")
    auth = json.loads(path.read_text())
    providers = auth.get("providers") or {}
    meta = providers.get("meta") or {}
    if not meta.get("api_key"):
        raise CredentialError(f"{path} holds no Meta API key")
    return Login(value=meta["api_key"], expires_at=None, refreshable=False)


def antigravity_login(account: Path) -> Login:
    """An Antigravity sign-in (~/.gemini/antigravity-cli/antigravity-oauth-token), sent whole,
    refresh token included: agy refreshes its hour-long access token itself and writes the new one
    back (arx never refreshes it), so the line does not expire with the access token."""
    path = account / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    if not path.is_file():
        raise CredentialError(f"{account} has no Antigravity sign-in ({path} is missing)")
    raw = path.read_bytes()
    token = json.loads(raw).get("token") or {}
    if not token.get("refresh_token"):
        raise CredentialError(f"{path} holds no Google sign-in that agy can refresh")
    return Login(value=base64.b64encode(raw).decode(), expires_at=None, refreshable=False)


LOGIN_READERS: dict[str, Callable[[Path], Login]] = {
    "antigravity": antigravity_login,
    "codex": codex_login,
    "grok": grok_login,
    "muse": muse_login,
}

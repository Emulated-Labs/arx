"""The only way out of a run's network: an HTTP proxy that reaches allowed hosts and nothing else.

The agent's container sits on an internal Docker network with no route out; this proxy is on that
network and on the outside one. HTTPS goes through CONNECT, plain HTTP is forwarded. A host is
allowed when it equals an entry or matches a leading-wildcard entry ("*.modal.run"). Every
decision is logged, so a run leaves a record of every host it tried to reach.

    python proxy.py --port 3128 --allow api.anthropic.com --allow '*.modal.run'
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import sys

READ_LIMIT = 64 * 1024


def is_allowed(host: str, allowed: list[str]) -> bool:
    """Whether a host may be reached: equal to an entry, or under a "*." entry's domain (the
    bare domain included). Compared case-blind and without a trailing dot, as DNS names are."""
    host = host.lower().rstrip(".")
    for entry in allowed:
        entry = entry.lower()
        if entry.startswith("*.") and (host.endswith(entry[1:]) or host == entry[2:]):
            return True
        if host == entry:
            return True
    return False


def log(decision: str, host: str, port: int) -> None:
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{stamp} {decision} {host}:{port}", flush=True)


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(READ_LIMIT):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


async def read_head(reader: asyncio.StreamReader) -> list[bytes]:
    lines = []
    while True:
        line = await reader.readline()
        if line in (b"\r\n", b"\n", b""):
            return lines
        lines.append(line)


async def handle(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    allowed: list[str],
) -> None:
    """One client connection: read its request head, refuse a host that is not allowed, else
    open the upstream connection and relay bytes both ways until either side closes."""
    head = await read_head(client_reader)
    if not head:
        client_writer.close()
        return
    method, target, version = head[0].decode(errors="replace").split(" ", 2)

    if method == "CONNECT":
        host, _, port_text = target.rpartition(":")
        port = int(port_text or 443)
        path = None
    else:
        without_scheme = target.split("://", 1)[-1]
        host_port, _, rest = without_scheme.partition("/")
        host, _, port_text = host_port.partition(":")
        port = int(port_text or 80)
        path = "/" + rest

    if not is_allowed(host, allowed):
        log("deny", host, port)
        client_writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
        await client_writer.drain()
        client_writer.close()
        return

    try:
        upstream_reader, upstream_writer = await asyncio.open_connection(host, port)
    except OSError:
        log("unreachable", host, port)
        client_writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
        await client_writer.drain()
        client_writer.close()
        return
    log("allow", host, port)

    if path is None:
        client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await client_writer.drain()
    else:
        upstream_writer.write(f"{method} {path} {version}".encode())
        for line in head[1:]:
            if not line.lower().startswith(b"proxy-"):
                upstream_writer.write(line)
        upstream_writer.write(b"\r\n")
        await upstream_writer.drain()

    await asyncio.gather(
        pipe(client_reader, upstream_writer),
        pipe(upstream_reader, client_writer),
    )


async def serve(port: int, allowed: list[str]) -> None:
    server = await asyncio.start_server(
        lambda reader, writer: handle(reader, writer, allowed),
        host="0.0.0.0",
        port=port,
    )
    print(f"proxy on :{port}, allowing {', '.join(allowed) or 'nothing'}", flush=True)
    async with server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=3128)
    parser.add_argument("--allow", action="append", default=[])
    args = parser.parse_args()
    try:
        asyncio.run(serve(args.port, args.allow))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()

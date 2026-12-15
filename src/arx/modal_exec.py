"""One shell command in a Modal sandbox, as ssh runs one on a box: its stdin, stdout and stderr
are this process's, as bytes, and it exits with the command's exit code. ModalBox (modal_box.py)
runs every command through this, so the code that reads a box over ssh (status, logs, prompt,
pull) reads a sandbox unchanged.

    python -m arx.modal_exec [--stdin] <sandbox id> <command>

The command runs as root under bash, in the sandbox's own environment; it is not the agent's. Its
stdin is this process's only with --stdin (a caller that has input for it), and else empty, so a
command run from a terminal never waits on the terminal.
"""

from __future__ import annotations

import sys
import threading
from typing import BinaryIO

import modal

# What this process exits with when the sandbox could not be reached at all, as ssh exits 255.
UNREACHABLE_EXIT = 255
STDIN_CHUNK_BYTES = 1 << 20


def copy_stream(source: modal.io_streams.StreamReader, target: BinaryIO) -> None:
    for chunk in source:
        target.write(chunk)
        target.flush()


def feed_stdin(process: modal.container_process.ContainerProcess, forward: bool) -> None:
    """With `forward`, this process's stdin into the command's, to its end; then closed."""
    while forward and (chunk := sys.stdin.buffer.read(STDIN_CHUNK_BYTES)):
        process.stdin.write(chunk)
        process.stdin.drain()
    process.stdin.write_eof()
    process.stdin.drain()


def run(sandbox_id: str, command: str, forward_stdin: bool) -> int:
    sandbox = modal.Sandbox.from_id(sandbox_id)
    process = sandbox.exec("bash", "-c", command, text=False)
    copies = [
        threading.Thread(target=copy_stream, args=(process.stdout, sys.stdout.buffer)),
        threading.Thread(target=copy_stream, args=(process.stderr, sys.stderr.buffer)),
    ]
    for copy in copies:
        copy.start()
    feed_stdin(process, forward_stdin)
    code = process.wait()
    for copy in copies:
        copy.join()
    return code


def main(argv: list[str]) -> int:
    forward_stdin = argv[:1] == ["--stdin"]
    arguments = argv[1:] if forward_stdin else argv
    if len(arguments) != 2:
        print("usage: python -m arx.modal_exec [--stdin] <sandbox id> <command>", file=sys.stderr)
        return 2
    sandbox_id, command = arguments
    try:
        return run(sandbox_id, command, forward_stdin)
    except (modal.exception.NotFoundError, modal.exception.ClientClosed) as error:
        print(f"sandbox {sandbox_id}: {error}", file=sys.stderr)
        return UNREACHABLE_EXIT
    except modal.exception.Error as error:
        print(f"sandbox {sandbox_id}: {type(error).__name__}: {error}", file=sys.stderr)
        return UNREACHABLE_EXIT


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

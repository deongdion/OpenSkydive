"""The `openskydive` command: `client`, `server` or `protocol`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from enum import StrEnum


class Part(StrEnum):
    CLIENT = "client"
    SERVER = "server"
    PROTOCOL = "protocol"

    @property
    def summary(self) -> str:
        return _SUMMARIES[self]

    @property
    def run(self) -> Callable[[list[str]], None]:
        # Imported only when chosen: the client and the server load heavy libraries.
        match self:
            case Part.CLIENT:
                from .client.__main__ import main as client

                return client
            case Part.SERVER:
                from .server.__main__ import main as server

                return server
            case Part.PROTOCOL:
                return _print_protocol


_SUMMARIES = {
    Part.CLIENT: "let the model use this computer (opens a window)",
    Part.SERVER: "run the model for clients",
    Part.PROTOCOL: "print the JSON Schema of the messages the two exchange",
}


def _print_protocol(arguments: list[str]) -> None:
    argparse.ArgumentParser(prog="openskydive protocol", description=Part.PROTOCOL.summary).parse_args(
        arguments
    )
    from .protocol.messages import schemas

    print(json.dumps(schemas(), indent=2))


def main(arguments: list[str] | None = None) -> None:
    words = sys.argv[1:] if arguments is None else arguments
    parser = argparse.ArgumentParser(prog="openskydive", description=__doc__)
    commands = parser.add_subparsers(dest="part", metavar="{client,server,protocol}", required=True)
    for part in Part:
        commands.add_parser(part.value, help=part.summary, add_help=False)
    # Only the first word is parsed here; each part parses the rest itself.
    chosen = parser.parse_args(words[:1])
    Part(chosen.part).run(words[1:])


if __name__ == "__main__":
    main()

# Contributing

Thanks for helping. Bug reports, measurements on other machines and pull requests are all welcome.

## Set up

```sh
git clone https://github.com/deongdion/OpenSkydive
cd OpenSkydive
uv sync
```

## Before a pull request

```sh
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

- Add a test that fails without your change.
- Performance claims need a measurement. Put the script in `tests/bench/` and the numbers in the pull request.
- Tests that move the real mouse and keyboard (`OPENSKYDIVE_DESKTOP_TESTS=1`) take over the machine; run them only on one nobody is using.
- Keep code, comments and identifiers in English.

## Especially useful

- Runs on macOS: the macOS client has not been tested on real hardware yet.
- Task benchmarks with Claude models (`tests/bench/tasks.py`). They call a paid API.

## Security issues

Report them privately, as described in [SECURITY.md](SECURITY.md).

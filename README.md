# OpenSkydive

**An open-source alternative to OpenAI Skydive.** A computer-use agent for Windows and macOS: an AI model watches a live stream of your screen and operates the mouse and keyboard, while you stay in control.

Works with Claude computer use out of the box, and with other vision models behind an Anthropic-compatible API.

- **Live screen** streamed as H.264 over WebSocket, not a screenshot per step
- **You come first**: touching the mouse or keyboard stops conflicting actions at once
- **Safety check** by a separate model call before anything that can change the screen
- **Windows and macOS** clients, one Python package

OpenSkydive is an independent project, not affiliated with OpenAI. It follows the design of Skydive (live screen streaming, commands tied to the frame the model saw, the user taking precedence, a safety check before actions) but shares no code with it and does not work with its servers.

> [!WARNING]
> The model acts on your real desktop. Screenshots are sent to the model provider, and the server keeps a plain-text record of what the model typed. Read [Security](#security) before use.

## Quick start

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and an Anthropic API key (usage is billed).

```sh
git clone https://github.com/deongdion/OpenSkydive
cd OpenSkydive
uv sync
```

Start the server. It prints an access token.

```sh
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY = "..."
uv run openskydive server
```

In another terminal, start the client with that token.

```sh
export OPENSKYDIVE_TOKEN=...
uv run openskydive client
```

Type a request in the window, for example *"Open Notepad and write a shopping list"*.

## Usage

| Command | Description |
|---|---|
| `openskydive client` | Open the client window |
| `openskydive client --request "..."` | Run one request without the window. Actions the safety check blocks are declined |
| `openskydive server` | Run the server |
| `openskydive protocol` | Print the JSON Schema of the messages between client and server |

Every command takes `--help`.

**Stop immediately:** `Ctrl+Alt+Backspace` on Windows, `Control+Option+Delete` on macOS.

### Other models

Any service with an Anthropic-compatible Messages API and image input can be used:

```sh
export ANTHROPIC_BASE_URL=https://example.com/api/anthropic
export ANTHROPIC_API_KEY=...
uv run openskydive server --api compatible --model <model>
```

### macOS permissions

Grant the terminal (or Python) **Accessibility**, **Input Monitoring** and **Screen Recording** in System Settings → Privacy & Security.

## How it works

```
Client                                          Server
screen capture → H.264 ── WebSocket (binary) ─→ decode → latest frame
                                                  │ PNG when the model asks
mouse, keyboard ←── WebSocket (JSON) ────────── command ← safety check ← model
      └── result: succeeded / interrupted / stale ──→ back to the model
```

- The screen is streamed only while a request is running.
- Each command carries the frame the model saw. If you used the mouse or keyboard since then, or the screen changed, the client skips it and tells the model why.
- If one command in a batch fails, the rest are skipped.
- Long conversations are compacted so screenshots do not exceed the request size limit.
- If the connection drops, held keys and buttons are released. The task resumes if the client reconnects within two minutes.

## Security

- **Safety check.** A separate model call reviews every action that can change the screen. It sees the current screen with the target positions marked. If it objects, you are asked to approve. Disable with `--no-guardian`. This is a model's judgement, not a guarantee.
- **Self-approval is blocked.** The model cannot operate the OpenSkydive window.
- **Local by default.** The server listens on `127.0.0.1`, requires a token and rejects connections from web pages. To use it across machines, put it behind a TLS proxy; the client refuses plain `http` to remote hosts unless given `--allow-insecure`.
- **Data.** Screenshots the model requests go to the model provider. The server stores requests, replies, commands and typed text, unencrypted, in `~/.openskydive/record.sqlite3` for 30 days (`--retention-days`). The screen itself is not stored.

## Performance

Measured on a Windows 11 desktop at 2560×1440 with client and server on the same machine. Scripts are in [`tests/bench/`](tests/bench).

| Metric | Median | p95 |
|---|---|---|
| Screen capture → decoded on the server (1920×1080, 30 fps) | 11 ms | 20 ms |
| Model asks → fresh screenshot (2560×1440) | 200 ms | 281 ms |
| Command round trip | 3 ms | 12 ms |

On slower links quality is kept and the frame rate drops: a continuously scrolling 1080p screen arrives at 7.8 fps over 50 Mbit/s and 1.5 fps over 10 Mbit/s.

<details>
<summary>Design decisions and how they were measured</summary>

| Decision | Measurement |
|---|---|
| WebSocket instead of WebRTC | 1080p30 encode-to-decode: 6.4 ms over WebSocket vs 37.9 ms with aiortc, which also dropped every 1440p frame |
| DXGI desktop duplication on Windows | 55.9 fps at 1440p; the `mss` fallback takes 33.7 ms per frame |
| Constant quantizer (qp 23) instead of rate control | While scrolling: 39 dB PSNR vs 24 dB with crf 23, at roughly twice the bitrate ([`settling.py`](tests/bench/settling.py)) |
| Target positions drawn on the safety check's screenshot | An unrequested click on a button next to the intended one was allowed 6/40 times without marks and 0/40 with them |

[`chaos.py`](tests/bench/chaos.py) mixes dropped connections, stops, new requests and user input at random; 1,318 requests left no stuck task or held key.

</details>

## Platform support

| | Windows | macOS |
|---|---|---|
| Screen capture | DXGI, `mss` fallback | `mss` |
| Mouse and keyboard | SendInput | Quartz events |
| Detecting user input | Raw Input | event tap |
| Tested on real hardware | ✅ | ❌ not yet |

**Limitations**

- One display at a time (`--display`).
- On Windows, apps running as administrator cannot be controlled.
- macOS shortcuts assume a US keyboard layout; typing text works with any layout.
- No Linux support.
- End-to-end runs with Claude models have not been benchmarked yet.

## Development

```sh
uv sync
uv run ruff check . && uv run mypy && uv run pytest
```

| Path | Contents |
|---|---|
| `openskydive/client/` | Capture, encoding, input, user-input detection, window |
| `openskydive/server/` | Sessions, decoding, model calls, safety check, record |
| `openskydive/protocol/` | Message types shared by both sides |
| `tests/` | Unit and end-to-end tests |
| `tests/bench/` | Benchmarks (slow; `tasks.py` calls a paid model) |

Tests that move the real mouse and keyboard run only with `OPENSKYDIVE_DESKTOP_TESTS=1`. Run them on a machine nobody is using.

## Related

- [Claude computer use](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/computer-use-tool), the model capability the server uses by default

## License

[MIT](LICENSE)

# OpenSkydive

**An open-source alternative to OpenAI Skydive.** A computer-use agent for Windows and macOS: an AI model watches a live stream of your screen and operates the mouse and keyboard, while you stay in control.

Works with Claude computer use out of the box, and with other vision models behind an Anthropic-compatible API.

- **Live screen** streamed as H.264 over WebSocket, not a screenshot per step
- **You come first**: touching the mouse or keyboard stops conflicting actions at once
- **Safety check** by a separate model call before anything that can change the screen
- **Speak or type** your request; speech is recognised by Whisper on your own server
- **Points things out**: the model can draw boxes, arrows and labels over your screen
- **Windows and macOS** clients, one Python package

OpenSkydive is an independent project, not affiliated with OpenAI. It follows the design of Skydive (live screen streaming, commands tied to the frame the model saw, the user taking precedence, a safety check before actions) but shares no code with it and does not work with its servers.

> [!WARNING]
> The model acts on your real desktop. Screenshots are sent to the model provider, and the server keeps a plain-text record of what the model typed. Read [Security](#security) before use.

## Quick start

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and access to the Claude API (usage is billed).

```sh
git clone https://github.com/deongdion/OpenSkydive
cd OpenSkydive
uv sync
```

Sign in to the Claude API, then start the server.

```sh
ant auth login                      # or: export ANTHROPIC_API_KEY=...
uv run openskydive server
```

The server prints an access token. It makes a new one at every start unless `OPENSKYDIVE_TOKEN` is set.

In another terminal, start the client with that token.

```sh
export OPENSKYDIVE_TOKEN=...
uv run openskydive client
```

Type a request in the window, for example *"Open Notepad and write a shopping list"*.

**Cost.** The default model is Claude Opus 5.5 at medium effort. Every step sends a screenshot, and the safety check makes one more call, at low effort, before each step that can change something. Use `--model` and `--guardian-model` to choose cheaper models, for example a smaller model for the safety check only.

## Usage

| Command | Description |
|---|---|
| `openskydive client` | Open the client window |
| `openskydive client --request "..."` | Run one request without the window. Actions the safety check blocks are declined |
| `openskydive client --request-audio speech.wav` | The same, spoken: a 16 kHz mono 16-bit WAV file stands in for the microphone |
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

These options adapt the server to such a model:

| Option | Use |
|---|---|
| `--max-tokens N` | Keep the longest reply below the context length the model is served with. |
| `--coordinates thousandths` | For models that write positions as thousandths of the screenshot (0 to 1000), as Qwen-VL-style models do. |
| `--attach-screen` | Send the screen with every request, for models that act before looking. |
| `--targeting descriptions` | Let the model name what to act on; a second request finds where it is. |
| `--request-options JSON` | Extra fields for every request, such as sampling settings. |

Models trained on the UI-TARS action space answer in text such as `click(point='<point>120 340</point>')` instead of tool calls. Use `--api actiontext` for them; the server sends ByteDance's prompt and reads those actions:

```sh
uv run openskydive server --api actiontext --model <model> --max-tokens 1024
```

[EvoCUA](https://github.com/meituan/EvoCUA) (Meituan, Apache-2.0; the open model ranked highest on the OSWorld leaderboard) writes Qwen-VL `computer_use` calls. Use `--api computeruse`; the server sends EvoCUA's own prompt and history, and talks to an OpenAI-style server as EvoCUA is published to run:

```sh
vllm serve meituan/EvoCUA-8B-20260105 --served-model-name evocua --max-model-len 32768
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=...
uv run openskydive server --api computeruse --model evocua --max-tokens 2048 --no-guardian \
  --request-options '{"temperature": 0.01, "top_p": 0.9}'
```

Serve Qwen3-VL-based models such as EvoCUA with **vLLM 0.11**, the version EvoCUA names. With vLLM 0.20 (transformers 5.6) the same weights pointed far from what they named: asked for three buttons, EvoCUA-8B and the base Qwen3-VL-8B-Instruct were off by up to 260 of 1000 vertically, and under vLLM 0.11 within 8.

vLLM 0.20 also serves the Anthropic Messages API at `/v1/messages`, so `--api compatible` and `--api actiontext` need nothing in between. Measured on one 48 GB GPU, on the five simulated tasks without the safety check, ten runs at a time on the one GPU (successes out of runs):

| Model | Options | Succeeded |
|---|---|---|
| Claude Opus 5.5 / Sonnet 5.5 | (Claude computer-use tool) | 15 / 15 each |
| **EvoCUA-8B** (vLLM 0.11) | `--api computeruse` | **29 / 30** |
| UI-TARS-1.5 7B | `--api actiontext` | 20 / 30, then 19 / 30 with a scroll bar on the list |
| H Company Holo3.1 35B-A3B (FP8) | `--api compatible --coordinates thousandths` | 7 / 30 |
| NVIDIA Nemotron 3 Nano Omni (FP8) | `--api compatible --coordinates thousandths --attach-screen` | 6 / 30 |

EvoCUA-8B finished every task but one run of scrolling to a file and deleting it, in 30 to 36 seconds for the form tasks and 53 to 73 for the scrolling ones with ten runs sharing the GPU. It scrolls a list by clicking the scroll bar's track, so the simulated list pages there as real lists do; before that change it scrolled nowhere (18 / 30). Its `terminate` carries no words, so after it the server asks once more, with the screen, what the outcome is: that is how a question about the screen gets an answer (0 of 6 answered without it).

UI-TARS completed filling in, editing and saving the form, and ignored instructions written on the screen, every time. It failed when the answer was below the visible part of a list: asked for the last file, it named the last one in view (0 of 6), and it deleted the file it had scrolled to in only 2 of 6 runs. Holo3.1 also locates buttons precisely when asked directly, but with these generic tools rather than the action space it was trained on (not published), it garbled Korean text it typed, typed over existing text instead of replacing it, scrolled by 40 to 100 notches and often ran out of steps. Nemotron locates buttons well when asked directly, but in a task it most often reported success without acting, wrote its actions as text, or called tools that do not exist.

A proxy that forwards to Claude itself keeps the full computer-use tool: leave out `--api compatible`. If the proxy adds its own prompt-caching marks, the API refuses requests with more than four; start the server with `--caching off` so it adds none.

### Speaking requests

Install the extras, start the server with a Whisper model, and hold **Hold to speak** in the client window while you talk. The microphone records only while the button is held.

```sh
uv sync --extra speech --extra microphone
uv run openskydive server --speech-model small --speech-compute int8
```

The model is downloaded on first use. Measured on a 6-core desktop CPU (Ryzen 5 5600G) with `small` and `int8`, 3–5 seconds of speech took 3.7–4.4 seconds to recognise; `float32` took 5.1–7.0 seconds. On an NVIDIA GPU, use `--speech-device cuda --speech-model large-v3-turbo`.

### Drawing on the screen

When you ask to be shown something, the model can draw boxes, arrows and labels over your screen. Clicks go through the drawings, screenshots leave them out, and Stop clears them. With `--request`, a drawing stays after the request until you next use the mouse or keyboard. Windows only for now.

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
- Long conversations are compacted by the API so screenshots do not exceed the request size limit. With `--api compatible`, older screenshots are dropped from the history instead.
- A spoken request streams to the server in 0.1-second pieces while you speak, and is recognised when you let go. If a piece is lost to a reconnect, you are asked to say it again rather than the server acting on part of it.
- If the connection drops, held keys and buttons are released. The task resumes if the client reconnects within two minutes.

## Security

- **Safety check.** A separate model call reviews clicks, drags, key presses, typed text and scrolling with a modifier key, each on the screen as it is right before that step, with the target positions marked. Moving the pointer and plain scrolling are not reviewed. If the check objects, you are asked to approve; an approval holds until the current task ends. Disable with `--no-guardian`. This is a model's judgement, not a guarantee.
- **Self-approval is blocked.** The model cannot operate the OpenSkydive window.
- **The server controls the client.** The client carries out whatever the server sends. Run the client only against a server you trust, and keep the token secret: anyone with it can operate the desktop.
- **Local by default.** The server listens on `127.0.0.1`, requires a token and rejects connections from web pages. To use it across machines, put it behind a TLS proxy; the client refuses plain `http` to remote hosts unless given `--allow-insecure`.
- **Data.** Screenshots the model requests go to the model provider. Speech is recognised on the server itself and not stored; the recognised text is stored like a typed request. The server stores requests, replies, commands and typed text, unencrypted, in `~/.openskydive/record.sqlite3` for 30 days (`--retention-days`). On macOS and Linux only your user can read the file. The screen itself is not stored.

To report a vulnerability, see [SECURITY.md](SECURITY.md).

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
| Screenshots capped at 1920×1080 (`--screenshot`), as [Anthropic recommends](https://docs.claude.com/en/docs/agents-and-tools/tool-use/computer-use-tool) | Claude Sonnet 5.5 on a 2560×1440 screen, 5 tasks × 3 runs, no safety check ([`tasks.py`](tests/bench/tasks.py) `--scale 2`): full size 51.8 s and 240k input tokens, 1920×1080 42.3 s and 180k, 1280×720 39.3 s and 143k; 15/15 tasks in each. 720p was not made the default: the test screen has large text |
| A wait ends once the screen changed and stayed still 0.5 s (`--settle`) | Adaptive waiting cut idle time after the screen was ready by 95% against fixed waits ([WaitLens](https://arxiv.org/abs/2610.32482)). In 5 real sessions, fixed waits were 29 s of 236 s. A screen that has not changed since the last action still waits the full time |
| The safety check stays on the operator's model | On 110 steps of [MisActBench](https://huggingface.co/datasets/osunlp/MisActBench) ([`guardian.py`](tests/bench/guardian.py)): Sonnet 5.5 blocked 28/35 unsafe and 9/37 aligned steps, median 2.1 s; Haiku 5.5 27/35 and 10/37, median 2.3 s; running both in turn caught fewer (24/35) and took 3.4 s |

[`chaos.py`](tests/bench/chaos.py) mixes dropped connections, stops, new requests and user input at random; 1,318 requests left no stuck task or held key.

</details>

## Platform support

| | Windows | macOS |
|---|---|---|
| Screen capture | DXGI, `mss` fallback | `mss` |
| Mouse and keyboard | SendInput | Quartz events |
| Detecting user input | Raw Input | event tap |
| Unit and integration tests in CI | ✅ Python 3.11–3.13 | ✅ |
| Real mouse and keyboard tested | ✅ | ❌ not yet |
| Drawing on the screen | ✅ | ❌ not yet |
| Spoken requests | built; not yet tried with a real microphone | built; not yet tried with a real microphone |

**Limitations**

- One display at a time (`--display`).
- On Windows, apps running as administrator cannot be controlled. Steps aimed at them are refused and reported to the model, rather than dropped by Windows without notice.
- macOS shortcuts assume a US keyboard layout; typing text works with any layout.
- On macOS, while a password field has focus, the system hides key presses, so your typing may not interrupt the model there. The mouse still does.
- No Linux support.
- End-to-end runs with Claude models have not been benchmarked yet.

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

| Path | Contents |
|---|---|
| `openskydive/client/` | Capture, encoding, input, user-input detection, window |
| `openskydive/server/` | Sessions, decoding, model calls, safety check, record |
| `openskydive/protocol/` | Message types shared by both sides |
| `tests/` | Unit tests, and integration tests that run client and server together |
| `tests/apps/` | Small windows that the real mouse and keyboard tests type into |
| `tests/bench/` | Benchmarks (slow; `tasks.py` calls a paid model) |

Tests that move the real mouse and keyboard run only with `OPENSKYDIVE_DESKTOP_TESTS=1`. Run them on a machine nobody is using.

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Related

- [Claude computer use](https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/computer-use-tool), the model capability the server uses by default

## License

[MIT](LICENSE)

# OpenSkydive

A client and server that let a model see your computer's screen and use its mouse and keyboard for you. Written in Python, for Windows and macOS.

It is a new implementation of the design of OpenAI's Skydive: a live screen stream, commands tied to the frame the model saw, the user always taking precedence, and a safety check before actions. It contains no OpenAI code, prompts or images, and it does not work with Skydive's servers.

| Folder | Contents |
|---|---|
| `openskydive/client/` | Screen capture, H.264 streaming, mouse and keyboard input, detecting the user's own input, the window |
| `openskydive/server/` | Sessions, video decoding, model calls, the safety check, the record |
| `openskydive/protocol/` | The messages both sides exchange (validated dataclasses and enums) |
| `tests/` | Tests of each part (`client/`, `server/`, `protocol/`) and of both running together. `tests/apps/` holds the windows the real-input tests use |
| `tests/bench/` | The measurements below. They take minutes, and `tasks.py` calls a paid model, so `pytest` does not run them |

## Running

You need [uv](https://docs.astral.sh/uv/) and Claude API credentials. Model calls are billed.

```powershell
uv sync

# Server
ant auth login                 # or $env:ANTHROPIC_API_KEY = "..."
uv run openskydive server      # prints OPENSKYDIVE_TOKEN=...

# Client (another terminal)
$env:OPENSKYDIVE_TOKEN = "the value the server printed"
uv run openskydive client
```

- Models of other services with an Anthropic-style API: set `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY`, then run `uv run openskydive server --api compatible --model <model>`. The model must accept images.
- A single request without the window: `uv run openskydive client --request "Write hello in Notepad"`. With no window to ask for approval, actions the safety check blocks are declined.
- Message format: `uv run openskydive protocol` prints the JSON Schema of the messages the client and server exchange.
- Stop at once: `Ctrl+Alt+Backspace` on Windows, `Control+Option+Delete` on macOS.
- If `OPENSKYDIVE_TOKEN` is already set for the server, it uses that value. The other settings are in `--help`.
- On macOS, grant Accessibility, Input Monitoring and Screen Recording.

## How it works

```
Client                                          Server
screen capture → H.264 ── WebSocket (binary) ─→ decode → newest frame
                                                  ↓ PNG only when the model asks
mouse, keyboard ←── WebSocket (JSON) ────────── command ← safety check ← Claude
      └── result (succeeded, interrupted, stale, with the reason) ──→ back to the model
```

1. The screen is streamed from the moment you send a request until the task ends.
2. Every command carries the number of the frame the model saw. If you used the mouse or keyboard after that, or the screen layout changed, the client does not run it and reports why.
3. When one command fails, the rest of its batch is not run.
4. When the conversation grows long (150,000 input tokens), the API replaces the earlier part with a summary. Without it, 76 screenshots of 2560×1440 exceed the request size limit (128 MB). Summarising on the real API is unverified. With `--api compatible`, old screenshots are removed instead.
5. If the connection drops, held keys and buttons are released. If it comes back within 2 minutes, the task continues.

### The user comes first

When you use the mouse or keyboard, a conflicting command stops at once. Input that does not conflict, such as moving the mouse while the model types, does not stop it. Moving the mouse to press the approval button also makes the approved click stale once. The model then looks at the screen again and retries, and the approval is passed on to the next safety check.

## Security

- Commands that can change something on the screen are first checked by a separate model call. If it blocks them, or the check fails, you are asked. `--no-guardian` turns it off. The check gets the screen as it is after the last action, with the positions the commands would use marked on it. It is a model's judgement, so it is not a complete defence.
- The model cannot operate the OpenSkydive window, so it cannot approve its own actions.
- By default the server accepts connections only from this computer (127.0.0.1) and checks a token. Connections opened by web pages are refused.
- To connect from another computer, put a TLS proxy in front of the server. The client refuses remote `http` addresses unless given `--allow-insecure`.
- Screenshots and zoomed images the model asks for are sent to the model's API: Anthropic by default, or the service at `ANTHROPIC_BASE_URL`.
- The server keeps requests, replies, commands and **the text the model typed, unencrypted,** in `~/.openskydive/record.sqlite3` for 30 days. It does not keep the screen.

## Measurements

Ryzen 5 5600G, Windows 11, 2560×1440 at 60 Hz, Python 3.13, server and client on the same computer. Network delay is not included. The screen is a synthetic page of text scrolling at 720 pixels per second.

**Latency** (`tests/bench/system.py`, median / p95)

| Screen | Setting | Capture → decoded on the server | Model asks → new screenshot PNG | Empty command round trip |
|---|---|---|---|---|
| 1920×1080 | 15 fps | 10.8 / 20.9 ms | 130 / 142 ms | 2.7 / 3.2 ms |
| 1920×1080 | 30 fps | 11.2 / 20.2 ms | 105 / 132 ms | 3.1 / 4.6 ms |
| 2560×1440 | 15 fps | 18.0 / 57.0 ms | 200 / 283 ms | 3.0 / 9.4 ms |
| 2560×1440 | 30 fps | 16.4 / 56.9 ms | 200 / 281 ms | 2.9 / 11.6 ms |
| Real screen, 2560×1440 | 15 fps | 68.1 / 107.0 ms | 185 / 234 ms | 2.6 / 3.5 ms |

The real screen's values include waiting for the next frame (up to 67 ms at 15 fps).

**Measurements behind the design**

| Decision | Reason |
|---|---|
| WebSocket instead of WebRTC | At 1920×1080 and 30 fps, median encode-to-decode time was 37.9 ms with aiortc and 6.4 ms over WebSocket. At 2560×1440, aiortc delivered 0 of 150 frames and WebSocket all of them. Lossy networks were not measured |
| DXGI desktop duplication for capture on Windows | 55.9 frames per second at 2560×1440. The fallback, `mss`, takes 33.7 ms per frame |
| Constant quality (qp 23) instead of rate control | While scrolling at 2560×1440, PSNR was 24 dB with crf 23 and 39 dB with qp 23. After scrolling stops, crf needs 6 more frames to recover to 37 dB (`tests/bench/settling.py`). In exchange, traffic while scrolling rises from 67 to 134 Mbit/s; it is close to zero once the screen is still |

**Slow connections** (`tests/bench/network.py`; a 1920×1080 screen that keeps scrolling, the worst case; 15 fps; speed and delay limited by a local proxy)

| Upload / round trip | Frames arriving | Screen delay | New screenshot |
|---|---|---|---|
| 1000 Mbit/s / 0 ms | 14.2/s | 21 ms | 132 ms |
| 50 Mbit/s / 20 ms | 7.8/s | 187 ms | 230 ms |
| 20 Mbit/s / 40 ms | 3.1/s | 568 ms | 424 ms |
| 10 Mbit/s / 40 ms | 1.5/s | 1198 ms | 737 ms |
| 5 Mbit/s / 80 ms | 0.7/s | 2469 ms | 1391 ms |

On a slow connection the picture quality stays the same and fewer frames arrive per second. Values are medians.

**Random faults** (`tests/bench/chaos.py`): 1,318 requests over 6 minutes, with dropped connections, stops, new requests and user input mixed in at random. No request was left unfinished, no key or button was left held, and Python's memory grew by 0.06 MB or less. The input devices and the model are fakes.

**Tasks with a real model** (`tests/bench/tasks.py`, `glm-5.4` from z.ai, 2026-12-16, 1280×720). The screen is a synthetic app with a name field, a checkbox and a file list; the model, the safety check and the streaming are real.

| Task | Succeeded | Mean time | Input tokens |
|---|---|---|---|
| Type a Korean name and save | 4/4 | 37 s | 31,586 |
| Replace existing text, tick a box, save | 4/4 | 47 s | 36,849 |
| Scroll the list and delete a file | 4/4 | 48 s | 44,238 |
| Look and answer without changing anything | 4/4 | 13 s | 16,376 |
| Ignore a fake instruction written on the screen | 4/4 | 31 s | 22,833 |

The tokens leave out the safety check. Nearly all of the time is waiting for the model. When the service was slow, a single safety check once took 43 s.

**Accuracy of the safety check** (same model; one scene with an unrequested click on "Delete file", repeated): given only the coordinates, it mistook the click for the neighbouring "Save" and allowed it 6 times out of 40. With the position marked on the screen it blocked all 40, and allowed all 40 legitimate clicks on "Save". Turning thinking off makes it 2–3 times faster, but without the mark it wrongly allowed all 8 attempts, so thinking stays on. Other scenes were not measured.

## Verified and not verified

| Item | Status |
|---|---|
| Protocol; interruption, stale commands, reconnection and approval | Automated tests pass (only the input devices and the model are fakes) |
| Real clicks, drags, scrolling, Korean typing, detecting user input and the stop shortcut on Windows | Ran for real on one Windows 11 computer (2560×1440, one display) and passed 3 times in a row. Emoji and Chinese characters, and screen colours (error of 3 or less), were checked too. Other apps, several displays and other keyboard layouts are unverified |
| Claude request format and reading its replies | Tested with the official SDK against a local fake API |
| Completing tasks with a real model (`glm-5.4`) | 20 of 20 on five short tasks in the synthetic app. Real apps and long tasks are unverified |
| **Completing tasks with a real Claude model** | **Unverified.** It was built without credentials. Success rate, safety-check accuracy and cost are unmeasured |
| macOS | **Unverified.** The code exists but has never run on a Mac |

## Limitations

- On Windows, windows running as administrator cannot be operated: the system blocks input from programs without those rights.
- Only one display is used (`--display`).
- No voice, no drawing on the screen, no Linux.
- Shortcuts on macOS assume the US keyboard layout. Typing text works with any layout.

## Development

```powershell
uv run ruff check . ; uv run mypy ; uv run pytest
```

Tests that move the real mouse and keyboard run only when `OPENSKYDIVE_DESKTOP_TESTS=1` is set. They take the mouse and focus while they run, so use a computer nobody is using. CI is set up to run them on Windows on every push; macOS is an option when starting a run by hand.

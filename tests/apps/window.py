"""A window for the model to operate, in a process of its own. Prints one JSON event per line."""

from __future__ import annotations

import json
import sys
import tkinter as tk

if sys.platform == "win32":
    import ctypes

    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

IDLE, CLICKED = "#2040c0", "#20a040"


def report(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}), flush=True)


root = tk.Tk()
root.geometry("600x400+60+60")
root.attributes("-topmost", True)
text = tk.Text(root, height=8, font=("TkDefaultFont", 12))
text.pack(fill="x")
pad = tk.Canvas(root, background=IDLE, highlightthickness=0)
pad.pack(fill="both", expand=True)


def clicked(event: tk.Event[tk.Canvas]) -> None:
    pad.configure(background=CLICKED)
    report("press", x=event.x, y=event.y)


pad.bind("<ButtonPress-1>", clicked)
pad.bind("<ButtonRelease-1>", lambda e: report("release", x=e.x, y=e.y))
pad.bind("<Double-Button-1>", lambda e: report("double", x=e.x, y=e.y))
pad.bind("<ButtonPress-3>", lambda e: report("context", x=e.x, y=e.y))
pad.bind("<B1-Motion>", lambda e: report("drag", x=e.x, y=e.y))
pad.bind("<MouseWheel>", lambda e: report("wheel", delta=e.delta))
text.bind("<KeyRelease>", lambda e: report("text", value=text.get("1.0", "end-1c")))


def place() -> None:
    boxes = {
        name: [w.winfo_rootx(), w.winfo_rooty(), w.winfo_width(), w.winfo_height()]
        for name, w in (("text", text), ("pad", pad))
    }
    report("ready", **boxes)


root.update()
root.after(500, place)
root.after(120_000, root.destroy)
root.mainloop()

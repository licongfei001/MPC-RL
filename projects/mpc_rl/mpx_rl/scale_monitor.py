"""Live Tk scale/weight charts in a separate process, without JAX or Isaac."""

from collections import deque
import math
import multiprocessing as mp
from queue import Empty, Full

import numpy as np

from .weights import ACTION_DIM, ACTION_NAMES

GROUPS = tuple((ACTION_NAMES[start].rsplit(".", 1)[0], start) for start in range(0, ACTION_DIM, 3))
COLORS = ("#fb7185", "#34d399", "#60a5fa")


class ScaleMonitor:
    """Nonblocking telemetry; closing the chart never stops the controller."""

    def __init__(self, nominal, bounds, control_dt, window=10., refresh_hz=10.):
        self.nominal = np.asarray(nominal, dtype=float)
        if self.nominal.shape != (ACTION_DIM,) or not np.isfinite(self.nominal).all():
            raise ValueError(f"The scale monitor needs {ACTION_DIM} finite nominal weights")
        context = mp.get_context("spawn")
        self.queue = context.Queue(maxsize=256)
        # A user may close the plot while data is queued; never wait on its pipe at exit.
        self.queue.cancel_join_thread()
        self.stop = context.Event()
        self.finished = context.Event()
        receive, send = context.Pipe(duplex=False)
        self.process = context.Process(target=_run_monitor, name="mpx-scale-monitor",
            args=(self.queue, self.stop, self.finished, send, self.nominal.tolist(), bounds,
                  control_dt, window, refresh_hz))
        self.process.start()
        send.close()
        try:
            if not receive.poll(10):
                raise RuntimeError("The scale chart window did not start within 10 seconds")
            status, error = receive.recv()
            if status != "ready":
                raise RuntimeError(f"Cannot open the scale chart: {error}")
        except BaseException:
            self.close()
            raise
        finally:
            receive.close()
        self.dropped = 0

    def publish(self, episode, sim_time, scales, command):
        if not self.process.is_alive():
            return
        try:
            self.queue.put_nowait((int(episode), float(sim_time), np.asarray(scales).tolist(), list(command)))
        except Full:
            # The JSONL trace remains the authoritative full-resolution recording.
            self.dropped += 1

    def finish(self, keep_open=True):
        self.finished.set()
        try:
            if keep_open and self.process.is_alive():
                print("[MPX] Scale chart keeps the final curves; close it to exit.", flush=True)
                self.process.join()
        finally:
            self.close()

    def close(self):
        self.stop.set()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        self.queue.close()


def _run_monitor(queue, stop, finished, ready, nominal, bounds, control_dt, window, refresh_hz):
    try:
        app = ScaleWindow(queue, stop, finished, nominal, bounds, control_dt, window, refresh_hz)
    except BaseException as exc:
        ready.send(("error", str(exc)))
        ready.close()
        return
    ready.send(("ready", None))
    ready.close()
    app.root.mainloop()


class ScaleWindow:
    def __init__(self, queue, stop, finished, nominal, bounds, control_dt, window, refresh_hz):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.queue, self.stop, self.finished = queue, stop, finished
        self.nominal = np.asarray(nominal)
        self.bounds, self.window = bounds, window
        self.interval = max(20, round(1000 / refresh_hz))
        self.samples = deque(maxlen=max(4, math.ceil(window / control_dt) + 2))
        self.episode = None
        self.command = [0., 0., 0.]
        self.root = tk.Tk()
        self.root.title("MPX · Policy weight scales")
        self.root.geometry("1360x790")
        self.root.minsize(1000, 600)
        self.root.configure(background="#111827")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#111827")
        style.configure("TLabel", background="#111827", foreground="#e5e7eb", font=("DejaVu Sans", 10))
        style.configure("Title.TLabel", font=("DejaVu Sans", 20, "bold"))
        style.configure("TCheckbutton", background="#111827", foreground="#d1d5db")
        style.map("TCheckbutton", background=[("active", "#1f2937")])
        style.configure("TRadiobutton", background="#111827", foreground="#d1d5db")
        style.map("TRadiobutton", background=[("active", "#1f2937")])
        bar = ttk.Frame(self.root, padding=(16, 12, 16, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text="Policy → MPC weights", style="Title.TLabel").pack(side="left", padx=(0, 24))
        self.mode = tk.StringVar(value="scale")
        ttk.Radiobutton(bar, text="Scale", value="scale", variable=self.mode, command=self.redraw).pack(side="left")
        ttk.Radiobutton(bar, text="Actual weight", value="weight", variable=self.mode, command=self.redraw).pack(side="left", padx=(8, 20))
        self.auto_y = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Auto Y", variable=self.auto_y, command=self.redraw).pack(side="left")
        self.paused = False
        self.frozen = None
        self.pause_button = ttk.Button(bar, text="Pause display", command=self.toggle_pause)
        self.pause_button.pack(side="right")
        ttk.Label(bar, text=f"{window:g} s window · {refresh_hz:g} Hz display").pack(side="right", padx=16)
        self.status = tk.StringVar(value="Waiting for policy output…")
        ttk.Label(self.root, textvariable=self.status, padding=(16, 0, 16, 8)).pack(fill="x")
        charts = ttk.Frame(self.root)
        charts.pack(fill="both", expand=True)
        scroll = tk.Canvas(charts, background="#111827", highlightthickness=0)
        scrollbar = ttk.Scrollbar(charts, orient="vertical", command=scroll.yview)
        scrollbar.pack(side="right", fill="y")
        scroll.pack(side="left", fill="both", expand=True)
        scroll.configure(yscrollcommand=scrollbar.set)
        grid = ttk.Frame(scroll, padding=(10, 0, 10, 0))
        grid_id = scroll.create_window((0, 0), window=grid, anchor="nw")
        grid.bind("<Configure>", lambda event: scroll.configure(scrollregion=scroll.bbox("all")))
        scroll.bind("<Configure>", lambda event: scroll.itemconfigure(grid_id, width=event.width))
        for col in range(4):
            grid.columnconfigure(col, weight=1)
        self.panels = []
        for number, (title, start) in enumerate(GROUPS):
            panel = ttk.Frame(grid, padding=5)
            panel.grid(row=number // 4, column=number % 4, sticky="nsew")
            ttk.Label(panel, text=title, font=("DejaVu Sans", 20, "bold")).pack(anchor="w", pady=(0, 4))
            legend = ttk.Frame(panel)
            legend.pack(fill="x")
            visible, values = [], []
            for axis in range(3):
                enabled = tk.BooleanVar(value=True)
                axis_name = ACTION_NAMES[start + axis].rsplit(".", 1)[1]
                label = tk.StringVar(value=f"{axis_name}: —")
                color = COLORS[axis] if self.nominal[start + axis] else "#9ca3af"
                name = f"Channel{number}_{axis}.TCheckbutton"
                style.configure(name, background="#111827", foreground=color, font=("DejaVu Sans", 10))
                ttk.Checkbutton(legend, textvariable=label, variable=enabled,
                                style=name, command=self.redraw).pack(side="left", expand=True)
                visible.append(enabled)
                values.append(label)
            canvas = tk.Canvas(panel, background="#0b1220", highlightthickness=0, height=235)
            canvas.pack(fill="both", expand=True, pady=(5, 0))
            canvas.bind("<Configure>", lambda event: self.redraw())
            self.panels.append((canvas, start, visible, values))
        ttk.Label(self.root, text="Dashed: nominal baseline  ·  Grey channels: W₀ = 0 (scale has no effect)  ·  "
                  "Pause/close affects only this display", padding=(16, 8, 16, 12)).pack(fill="x")
        self.root.after(self.interval, self.poll)

    def toggle_pause(self):
        self.paused = not self.paused
        self.frozen = (list(self.samples), self.episode, list(self.command)) if self.paused else None
        self.pause_button.configure(text="Resume display" if self.paused else "Pause display")
        self.redraw()

    def poll(self):
        if self.stop.is_set():
            self.root.destroy()
            return
        changed = False
        while True:
            try:
                episode, sim_time, scales, command = self.queue.get_nowait()
            except Empty:
                break
            if episode != self.episode:
                self.samples.clear()
                self.episode = episode
            self.samples.append((sim_time, scales))
            self.command = command
            changed = True
        if (not self.paused and changed) or self.finished.is_set():
            self.redraw()
        self.root.after(self.interval, self.poll)

    def redraw(self):
        samples, episode, command = self.frozen if self.paused else (self.samples, self.episode, self.command)
        if not samples or not hasattr(self, "panels"):
            return
        times = np.array([sample[0] for sample in samples])
        scales = np.array([sample[1] for sample in samples])
        xmax = max(self.window, times[-1])
        xmin = xmax - self.window
        selected = times >= xmin
        times, scales = times[selected], scales[selected]
        values = scales if self.mode.get() == "scale" else scales * self.nominal
        baseline = np.ones(ACTION_DIM) if self.mode.get() == "scale" else self.nominal
        state = "Finished" if self.finished.is_set() else "Running"
        if self.paused:
            state += " · display paused"
        self.status.set(f"{state}  |  Episode {episode + 1}  |  simulation t = {times[-1]:.2f} s  |  "
                        f"command vx {command[0]:+.2f}, vy {command[1]:+.2f}, yaw {command[2]:+.2f}")
        for canvas, start, visible, labels in self.panels:
            width, height = canvas.winfo_width(), canvas.winfo_height()
            if width < 100 or height < 80:
                continue
            canvas.delete("all")
            left, top, right, bottom = 58, 16, width - 12, height - 32
            enabled = [axis for axis in range(3) if visible[axis].get()]
            for axis, label in enumerate(labels):
                value = values[-1, start + axis]
                formatted = f"{value:.3g}" if abs(value) >= 100 else f"{value:.3f}"
                axis_name = ACTION_NAMES[start + axis].rsplit(".", 1)[1]
                label.set(f"{axis_name}: {formatted}" + (" ×0" if not self.nominal[start + axis] else ""))
            if self.auto_y.get() and enabled:
                channels = np.array(enabled) + start
                data = np.concatenate((values[:, channels].ravel(), baseline[channels]))
                ymin, ymax = float(data.min()), float(data.max())
                padding = max((ymax - ymin) * .12, max(abs(ymin), abs(ymax)) * .025, .05 if self.mode.get() == "scale" else 1e-6)
                ymin, ymax = ymin - padding, ymax + padding
            elif self.mode.get() == "scale":
                ymin, ymax = self.bounds
            else:
                channels = np.array(enabled or [0, 1, 2]) + start
                ymin = float((self.nominal[channels] * self.bounds[0]).min())
                ymax = float((self.nominal[channels] * self.bounds[1]).max())
                ymax = max(ymax, ymin + 1e-6)
            x = left + (times - xmin) / self.window * (right - left)
            def y(value):
                return bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
            for fraction in np.linspace(0, 1, 4):
                yy = bottom - fraction * (bottom - top)
                tick = ymin + fraction * (ymax - ymin)
                canvas.create_line(left, yy, right, yy, fill="#1f2937")
                canvas.create_text(left - 7, yy, text=f"{tick:.3g}", anchor="e", fill="#94a3b8", font=("DejaVu Sans", 20))
                xx = left + fraction * (right - left)
                canvas.create_text(xx, bottom + 13, text=f"{xmin + fraction * self.window:.1f}", fill="#94a3b8", font=("DejaVu Sans", 20))
            canvas.create_text(right, height - 3, text="simulation s", anchor="se", fill="#64748b", font=("DejaVu Sans", 7))
            for axis in enabled:
                channel = start + axis
                color = COLORS[axis] if self.nominal[channel] else "#9ca3af"
                if ymin <= baseline[channel] <= ymax:
                    canvas.create_line(left, y(baseline[channel]), right, y(baseline[channel]), fill=color, dash=(3, 5), width=1)
                coords = np.column_stack((x, np.clip(y(values[:, channel]), top, bottom))).ravel().tolist()
                if len(coords) >= 4:
                    canvas.create_line(*coords, fill=color, width=2)
                canvas.create_oval(x[-1] - 2, y(values[-1, channel]) - 2,
                                   x[-1] + 2, y(values[-1, channel]) + 2, fill=color, outline="")

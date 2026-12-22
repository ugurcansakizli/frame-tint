"""Runs ftoverlay (the in-headset panel), restarts it if it crashes, and hands pictures to it through shared memory."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from typing import Any, Callable

from .ipc import CAP_GPU_COMPOSE, CAP_GPU_RAW, EXIT_ASKED, OVERLAY_REC_SIZE, OverlayRecord, ProcessManager, parse_overlay_record


class OverlayLink:
    """One ftoverlay process at a time, plus the threads that talk to it.

    The composer asks for free_slot(), fills that shared-memory slot and post()s the header. If it is faster than
    SteamVR, a picture not sent yet is replaced by the newer one.
    """

    SLOTS = 3
    MAX_QUICK_FAILURES = 5

    def __init__(
        self,
        cmd: list[str],
        env: dict[str, str],
        cwd: str,
        procs: ProcessManager,
        on_record: Callable[[OverlayRecord], None],
        on_stop: Callable[[str], None],
        cores: set[int] | None = None,
    ) -> None:
        self._cmd, self._env, self._cwd = cmd, env, cwd
        self._procs = procs
        self._on_record, self._on_stop = on_record, on_stop
        self._cores = cores
        self._cv = threading.Condition()
        self._proc: subprocess.Popen | None = None
        self._msg: bytes | None = None
        self._pending = -1  # slot of the picture waiting to be sent
        self._sent = self._acks = 0
        self._in_use: dict[int, int] = {}  # slot -> number of the picture that ftoverlay reads from it
        self.caps = 0

    @staticmethod
    def available(cmd: tuple[str, ...]) -> bool:
        return bool(cmd) and bool(os.path.exists(cmd[0]) or shutil.which(cmd[0]))

    @property
    def connected(self) -> bool:
        return self._proc is not None

    @property
    def gpu(self) -> bool:
        return self.connected and bool(self.caps & CAP_GPU_COMPOSE)

    @property
    def gpu_raw(self) -> bool:
        return self.gpu and bool(self.caps & CAP_GPU_RAW)

    def start(self) -> None:
        threading.Thread(target=self._supervise, daemon=True, name="overlay_supervisor").start()

    def free_slot(self) -> int:
        """A slot nobody reads from, or -1 if there is none (skip this picture)."""
        with self._cv:
            for k in range(self.SLOTS):
                if k != self._pending and self._in_use.get(k, 0) <= self._acks:
                    return k
        return -1

    def post(self, msg: bytes, slot: int = -1) -> None:
        with self._cv:
            if self._proc is not None:
                self._msg, self._pending = msg, slot
                self._cv.notify_all()

    # --- threads

    def _supervise(self) -> None:
        if self._cores:
            try:
                os.sched_setaffinity(0, self._cores)  # inherited by ftoverlay and by the two threads below
            except OSError:
                pass
        failures = 0
        while not self._procs.stop_event.is_set():
            started = time.monotonic()
            try:
                proc = subprocess.Popen(
                    self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self._cwd, env=self._env
                )
            except OSError as exc:
                print(f"could not start in-headset panel: {exc}; browser preview only", flush=True)
                return
            self._procs.register(proc)
            with self._cv:
                self._proc, self._msg, self._pending = proc, None, -1
                self._sent = self._acks = 0
                self._in_use = {}
                self.caps = 0
            reader = threading.Thread(target=self._read, args=(proc,), daemon=True, name="overlay_reader")
            sender = threading.Thread(target=self._send, args=(proc,), daemon=True, name="panel_sender")
            reader.start()
            sender.start()
            code = proc.wait()
            reader.join(timeout=2.0)  # it may still hold a Quit message
            with self._cv:
                self._proc = None
                self._cv.notify_all()
            sender.join(timeout=2.0)
            if not reader.is_alive():
                proc.stdout.close()
            if self._procs.stop_event.is_set():
                return
            if code == EXIT_ASKED:
                self._on_stop("SteamVR closed or asked Frame Tint to stop")
                return
            failures = 1 if time.monotonic() - started > 60.0 else failures + 1
            if failures > self.MAX_QUICK_FAILURES:
                self._on_stop(f"the in-headset panel keeps stopping (exit code {code})")
                return
            delay = min(2.0 ** (failures - 1), 15.0)
            print(f"in-headset panel stopped (exit code {code}); starting it again in {delay:.0f} s", flush=True)
            self._procs.stop_event.wait(delay)

    def _read(self, proc: subprocess.Popen) -> None:
        while True:
            raw = proc.stdout.read(OVERLAY_REC_SIZE)
            if len(raw) < OVERLAY_REC_SIZE:
                return
            rec = parse_overlay_record(raw)
            if rec is None:
                continue
            if rec.kind == "ack":
                with self._cv:
                    self._acks += 1
                    self._cv.notify_all()
            elif rec.kind == "caps":
                self.caps = rec.caps
            self._on_record(rec)

    def _send(self, proc: subprocess.Popen) -> None:
        def current() -> bool:
            return self._proc is proc and not self._procs.stop_event.is_set()

        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._msg is not None or not current(), timeout=0.5)
                if not current():
                    break
                if self._msg is None:
                    continue
                msg, slot = self._msg, self._pending
                self._msg, self._pending = None, -1
                self._sent += 1
                number = self._sent
                if slot >= 0:
                    self._in_use[slot] = number
            try:
                proc.stdin.write(msg)
                proc.stdin.flush()
            except OSError:
                break
            with self._cv:
                self._cv.wait_for(lambda: self._acks >= number or not current(), timeout=0.5)
        try:
            proc.stdin.close()
        except OSError:
            pass

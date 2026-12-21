"""Bound optional decoder retries and sample device load off the audio path."""

import os
import subprocess
import threading
import time
from pathlib import Path


class DecodeTemperatures(tuple):
    """One window's schedule. faster-whisper iterates it once per decode group.

    Always allow each group's first pass, even after the shared deadline. Only
    additional attempts can be skipped. An active GPU call cannot be interrupted.
    """

    def __new__(cls, seconds, catch_up):
        return super().__new__(cls, (0.0,) if catch_up else (0.0, 0.2, 0.4))

    def __init__(self, seconds, catch_up):
        self.deadline = time.monotonic() + seconds
        self.groups = 0
        self.retries = 0
        self.skipped = 0

    def __iter__(self):
        self.groups += 1
        for index, temperature in enumerate(super().__iter__()):
            if index:
                if time.monotonic() >= self.deadline:
                    self.skipped += 1
                    return
                self.retries += 1
            yield temperature


def _read_gpu():
    """Return aggregate device usage only, never process names or identifiers."""
    executable = Path(os.environ['SystemRoot']) / 'System32' / 'nvidia-smi.exe'
    result = subprocess.run(
        [str(executable), '--query-gpu=utilization.gpu,memory.used,memory.total',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=2, check=True,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    devices = []
    for line in result.stdout.splitlines():
        percent, used, total = map(int, line.split(','))
        devices.append(dict(utilization_pct=percent, used_mib=used, total_mib=total))
    return devices


class GpuSampler:
    """Only used with diagnostic logging. A missing driver must not block STT."""

    def __init__(self):
        self._stop = threading.Event()
        self._sample = None
        self._thread = threading.Thread(target=self._run, name='gpu-sampler', daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                devices = _read_gpu()
            except (KeyError, OSError, ValueError, subprocess.SubprocessError):
                return
            self._sample = time.monotonic(), devices
            self._stop.wait(5)

    def snapshot(self):
        sample = self._sample
        if sample is None:
            return None
        timestamp, devices = sample
        age = time.monotonic() - timestamp
        return dict(age_ms=round(age * 1000), devices=devices) if age < 10 else None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.5)

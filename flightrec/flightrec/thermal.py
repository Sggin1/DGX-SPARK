# File: thermal.py
# Location: flightrec/thermal.py
# Purpose: Always-on thermal flight recorder — survive a sudden power loss with the last seconds of temperatures on disk.
# Dependencies: stdlib + sysfs; nvidia-ml-py (pynvml) for the GPU (optional: without it only sysfs is logged)

"""Thermal recorder for the GB10 boxes.

Born from a hard reset and a thermal power drop on a GB10 box (the GPU read about 93 C under heavy
video-generation load, then the box lost power with no warning). A log that sits in the page cache or in /tmp is gone
after exactly that kind of event, so this one:

  * writes under a PERSISTENT directory (``--dir``, default ``/var/lib/flightrec``), one file per day;
  * flushes every line and fsyncs every few seconds, and at once on any event;
  * keeps ``thermal_now.json`` (atomic replace) for a dashboard to read: current values, session and hour
    high/low, the headroom to each sensor's own limit, and the clocks-event-reason state (where gating happens);
  * notices an unclean end of the previous run (a marker file) and says so in the event log.

Files in ``--dir``:  thermal-YYYYMMDD.jsonl (one sample per interval),  events.jsonl (level changes, throttle
reasons, thermal violations, start / stop / prev_unclean_end),  thermal_now.json,  running.marker.

Limits are the machine's own where it has them: NVML slowdown threshold for the GPU, the ACPI ``critical`` trip
for the zones, hwmon ``max`` / ``crit`` for the NVMe and the ConnectX-7 ASICs. ``--caution`` and ``--hot`` are
headroom (C below a sensor's limit) and are PROVISIONAL starting values: tune them from the logged data.

The clocks-event-reason bitmask is known to fire spuriously on GB10 (see sample_gpu.py), so the bitmask, the
cumulative violation counters and the clock/power are all logged side by side; believe none of them alone.

Run: ``python -m flightrec.thermal`` (needs write access to ``--dir``), ``--once`` prints one reading and exits.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import socket
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any

try:
    import pynvml
except ImportError:  # sysfs sensors are still logged without NVML
    pynvml = None

DEFAULT_DIR = "/var/lib/flightrec"
CAUTION_HEADROOM = 12.0
HOT_HEADROOM = 4.0
FSYNC_EVERY = 5.0
RISE_WINDOW = 60.0
LEVEL_RANK = {"ok": 0, "caution": 1, "hot": 2}
# NVML clocks-event-reason bits. Bit 1 (gpu idle) and, on GB10, bit 4 (sw power cap, measured flapping every second
# at idle on 2026-12-09) toggle constantly: they stay in every sample but only the THERMAL bits raise an event.
REASON_BITS = {
    1: "gpu_idle",
    2: "app_clocks",
    4: "sw_power_cap",
    8: "hw_slowdown",
    16: "sync_boost",
    32: "sw_thermal",
    64: "hw_thermal",
    128: "hw_power_brake",
    256: "display_clock",
}
THERMAL_BITS = 8 | 32 | 64 | 128
IGNORED_BITS = 1
POLICIES = {"power": 0, "thermal": 1, "board": 3}


# ---------------------------------------------------------------- pure helpers


def zone_name(raw: str) -> str:
    """ACPI thermal-zone name from its firmware path: ``\\_TZ_.TGPU`` -> ``TGPU``."""
    return raw.strip().split(".")[-1].strip("\\ ") or raw.strip()


def level(
    temp: float | None,
    limit: float | None,
    caution: float = CAUTION_HEADROOM,
    hot: float = HOT_HEADROOM,
) -> str:
    """ok / caution / hot from the headroom (limit - temp); a sensor with no limit is always ok."""
    if temp is None or limit is None:
        return "ok"
    room = limit - temp
    if room <= hot:
        return "hot"
    return "caution" if room <= caution else "ok"


def reason_names(bits: int | None) -> list[str]:
    """Names of the set clocks-event-reason bits (idle excluded), lowest bit first."""
    if bits is None:
        return []
    return [name for bit, name in REASON_BITS.items() if bits & bit and not bit & IGNORED_BITS]


def worst(levels: list[str]) -> str:
    """The most severe of a list of levels ('ok' for an empty list)."""
    return max(levels, key=LEVEL_RANK.__getitem__, default="ok")


class Rise:
    """Degrees per minute over the last ``RISE_WINDOW`` seconds for one signal."""

    def __init__(self) -> None:
        self.points: deque[tuple[float, float]] = deque()

    def add(self, now: float, temp: float) -> None:
        """Record a reading and drop those older than the window."""
        self.points.append((now, temp))
        while self.points and now - self.points[0][0] > RISE_WINDOW:
            self.points.popleft()

    def per_minute(self) -> float | None:
        """Slope in C per minute across the window (None until it spans at least 10 s)."""
        if len(self.points) < 2 or self.points[-1][0] - self.points[0][0] < 10:
            return None
        (t0, c0), (t1, c1) = self.points[0], self.points[-1]
        return round((c1 - c0) / (t1 - t0) * 60.0, 2)


# ---------------------------------------------------------------- sysfs readers


def _read(path: str) -> str | None:
    """Text of a small sysfs file, None when it is missing or unreadable."""
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def _milli(path: str) -> float | None:
    """A sysfs milli-degree file as degrees C."""
    raw = _read(path)
    return round(int(raw) / 1000.0, 1) if raw and raw.lstrip("-").isdigit() else None


def _zone_limit(zone: str) -> float | None:
    """The ACPI ``critical`` trip of a thermal zone, in C."""
    for kind in glob.glob(f"{zone}/trip_point_*_type"):
        if _read(kind) == "critical":
            return _milli(kind[: -len("_type")] + "_temp")
    return None


def discover_sensors() -> list[dict[str, Any]]:
    """Every sysfs temperature worth logging: {name, kind, path, limit}. Read once at start."""
    found = []
    for zone in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        name = zone_name(_read(f"{zone}/device/path") or os.path.basename(zone))
        found.append(
            {
                "name": f"acpi.{name}",
                "kind": "acpi",
                "path": f"{zone}/temp",
                "limit": _zone_limit(zone),
            }
        )
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        found.extend(_hwmon_sensors(hw))
    return found


def _hwmon_sensors(hw: str) -> list[dict[str, Any]]:
    """The sensors of one hwmon chip we log (NVMe composite, ConnectX-7 ASIC, WiFi)."""
    chip = _read(f"{hw}/name") or ""
    path = f"{hw}/temp1_input"
    if chip == "nvme":
        limit = _milli(f"{hw}/temp1_max") or _milli(f"{hw}/temp1_crit")
        return [{"name": "nvme", "kind": "nvme", "path": path, "limit": limit}]
    if chip == "mlx5":
        addr = os.path.basename(os.path.realpath(f"{hw}/device"))
        return [
            {
                "name": f"cx7.{addr}",
                "kind": "cx7",
                "path": path,
                "limit": _milli(f"{hw}/temp1_crit"),
            }
        ]
    if chip.startswith("mt79"):
        return [{"name": "wifi", "kind": "wifi", "path": path, "limit": None}]
    return []


def cpu_mhz() -> list[int]:
    """[min, max] current CPU clock over all cores, MHz ([] when cpufreq is absent)."""
    freqs = []
    for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        raw = _read(path)
        if raw and raw.isdigit():
            freqs.append(int(raw) // 1000)
    return [min(freqs), max(freqs)] if freqs else []


# ---------------------------------------------------------------- GPU (NVML)


def open_gpu() -> Any:
    """NVML handle for GPU 0, None when NVML is missing or fails."""
    if pynvml is None:
        return None
    try:
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetHandleByIndex(0)
    except pynvml.NVMLError:
        return None


def _nv(call: Any, *args: Any) -> Any:
    """One NVML call; None on any NVML error (a reading that is not supported must not stop the loop)."""
    try:
        return call(*args)
    except pynvml.NVMLError:
        return None


def _violation_ms(handle: Any, policy: int) -> float | None:
    """Cumulative time the GPU spent held back by a policy, in ms."""
    found = _nv(pynvml.nvmlDeviceGetViolationStatus, handle, policy)
    return round(found.violationTime / 1e6, 1) if found is not None else None


def gpu_limits(handle: Any) -> dict[str, int | None]:
    """The driver's own temperature thresholds (slowdown / shutdown / gpu_max), in C."""
    names = {
        "slowdown": "NVML_TEMPERATURE_THRESHOLD_SLOWDOWN",
        "shutdown": "NVML_TEMPERATURE_THRESHOLD_SHUTDOWN",
        "gpu_max": "NVML_TEMPERATURE_THRESHOLD_GPU_MAX",
    }
    return {
        key: _nv(pynvml.nvmlDeviceGetTemperatureThreshold, handle, getattr(pynvml, attr))
        for key, attr in names.items()
    }


def gpu_sample(handle: Any) -> dict[str, Any]:
    """One GPU reading: temp, driver margin, SM clock, power, util, reason bits, violation counters (ms)."""
    power = _nv(pynvml.nvmlDeviceGetPowerUsage, handle)
    util = _nv(pynvml.nvmlDeviceGetUtilizationRates, handle)
    return {
        "c": _nv(pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU),
        "margin": _nv(pynvml.nvmlDeviceGetMarginTemperature, handle),
        "sm": _nv(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM),
        "w": round(power / 1000.0, 1) if power is not None else None,
        "util": util.gpu if util is not None else None,
        "bits": _nv(pynvml.nvmlDeviceGetCurrentClocksEventReasons, handle),
        "viol": {key: _violation_ms(handle, policy) for key, policy in POLICIES.items()},
    }


# ---------------------------------------------------------------- tracking: highs, lows, events


class Tracker:
    """Keeps highs/lows, rise rate and the previous state, and turns changes into events."""

    def __init__(self, limits: dict[str, float | None], caution: float, hot: float) -> None:
        self.limits, self.caution, self.hot = limits, caution, hot
        self.levels: dict[str, str] = {}
        self.session: dict[str, dict[str, Any]] = {}
        self.hour: dict[str, dict[str, Any]] = {}
        self.hour_key = ""
        self.rise = {"gpu": Rise()}
        self.bits: int | None = None
        self.viol: dict[str, float | None] = {}
        self.last_event: dict[str, Any] | None = None

    def _extremes(self, temps: dict[str, float], now: float) -> None:
        """Update session and current-hour high/low per sensor."""
        key = datetime.fromtimestamp(now).strftime("%Y%m%d%H")
        if key != self.hour_key:
            self.hour_key, self.hour = key, {}
        for name, temp in temps.items():
            for book in (self.session, self.hour):
                row = book.setdefault(name, {"hi": temp, "hi_t": now, "lo": temp})
                if temp >= row["hi"]:
                    row["hi"], row["hi_t"] = temp, now
                row["lo"] = min(row["lo"], temp)

    def _level_events(self, temps: dict[str, float], now: float) -> list[dict[str, Any]]:
        """An event for every sensor whose level changed since the last sample."""
        events = []
        for name, temp in temps.items():
            now_level = level(temp, self.limits.get(name), self.caution, self.hot)
            before = self.levels.get(name, "ok")
            if now_level != before:
                events.append(
                    {
                        "t": now,
                        "ev": "level",
                        "sensor": name,
                        "from": before,
                        "to": now_level,
                        "c": temp,
                        "limit": self.limits.get(name),
                    }
                )
            self.levels[name] = now_level
        return events

    def _gpu_events(self, gpu: dict[str, Any] | None, now: float) -> list[dict[str, Any]]:
        """Events for a change in a THERMAL throttle reason or growth of the thermal / board violation counters."""
        if not gpu:
            return []
        events = []
        bits = gpu["bits"]
        if bits is not None and self.bits is not None and (bits ^ self.bits) & THERMAL_BITS:
            events.append(
                {
                    "t": now,
                    "ev": "reasons",
                    "from": reason_names(self.bits),
                    "to": reason_names(bits),
                    "c": gpu["c"],
                    "sm": gpu["sm"],
                    "w": gpu["w"],
                }
            )
        self.bits = bits if bits is not None else self.bits
        for key in ("thermal", "board"):
            new, old = gpu["viol"].get(key), self.viol.get(key)
            if new is not None and old is not None and new > old:
                events.append(
                    {
                        "t": now,
                        "ev": "violation",
                        "policy": key,
                        "add_ms": round(new - old, 1),
                        "c": gpu["c"],
                        "sm": gpu["sm"],
                    }
                )
            self.viol[key] = new
        return events

    def update(
        self, temps: dict[str, float], gpu: dict[str, Any] | None, now: float
    ) -> list[dict[str, Any]]:
        """Fold one sample in; return the events it caused."""
        self._extremes(temps, now)
        if "gpu" in temps:
            self.rise["gpu"].add(now, temps["gpu"])
        events = self._level_events(temps, now) + self._gpu_events(gpu, now)
        if events:
            self.last_event = events[-1]
        return events

    def snapshot(
        self, temps: dict[str, float], gpu: dict[str, Any] | None, now: float, since: float
    ) -> dict[str, Any]:
        """The thermal_now.json document."""
        rows = [self._row(name, temp) for name, temp in temps.items()]
        top = min((r for r in rows if r["room"] is not None), key=lambda r: r["room"], default=None)
        return {
            "v": 1,
            "t": now,
            "since": since,
            "host": socket.gethostname(),
            "level": worst([r["level"] for r in rows]),
            "hottest": top,
            "sensors": rows,
            "gpu": self._gpu_view(gpu),
            "rise_gpu_c_per_min": self.rise["gpu"].per_minute(),
            "last_event": self.last_event,
        }

    def _row(self, name: str, temp: float) -> dict[str, Any]:
        """One sensor's current value, limit, headroom, level and session / hour extremes."""
        limit = self.limits.get(name)
        ses, hr = self.session.get(name, {}), self.hour.get(name, {})
        return {
            "name": name,
            "c": temp,
            "limit": limit,
            "room": round(limit - temp, 1) if limit is not None else None,
            "level": level(temp, limit, self.caution, self.hot),
            "hi": ses.get("hi"),
            "hi_t": ses.get("hi_t"),
            "lo": ses.get("lo"),
            "hour_hi": hr.get("hi"),
            "hour_lo": hr.get("lo"),
        }

    @staticmethod
    def _gpu_view(gpu: dict[str, Any] | None) -> dict[str, Any] | None:
        """GPU part of the snapshot: readings plus the named reasons and whether any is a thermal one."""
        if not gpu:
            return None
        bits = gpu["bits"]
        return {
            **{k: gpu[k] for k in ("c", "margin", "sm", "w", "util", "viol")},
            "reasons": reason_names(bits),
            "thermal_gating": bool(bits is not None and bits & THERMAL_BITS),
        }


# ---------------------------------------------------------------- on-disk journal


class Journal:
    """Persistent writer: daily sample file, event file, atomic now-file, unclean-end marker."""

    def __init__(self, path: str, keep_days: int) -> None:
        self.path, self.keep_days = path, keep_days
        self.day = ""
        self.fh: Any = None
        self.efh: Any = None
        self.last_sync = 0.0
        os.makedirs(path, exist_ok=True)

    def _file(self, name: str) -> str:
        return os.path.join(self.path, name)

    def _open_day(self, now: float) -> None:
        """Open (or roll over to) today's sample file and prune files older than keep_days."""
        day = datetime.fromtimestamp(now).strftime("%Y%m%d")
        if day == self.day:
            return
        if self.fh:
            self.fh.close()
        self.day, self.fh = day, open(self._file(f"thermal-{day}.jsonl"), "a")
        for old in sorted(glob.glob(self._file("thermal-*.jsonl")))[: -self.keep_days]:
            os.remove(old)

    def sample(self, rec: dict[str, Any], now: float) -> None:
        """Append one sample line, flush it, and fsync if the interval has passed."""
        self._open_day(now)
        self.fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.fh.flush()
        if now - self.last_sync >= FSYNC_EVERY:
            os.fsync(self.fh.fileno())
            self.last_sync = now
            self._marker(now)

    def event(self, rec: dict[str, Any]) -> None:
        """Append an event line and fsync it (and the sample file) at once."""
        if self.efh is None:
            self.efh = open(self._file("events.jsonl"), "a")
        self.efh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.efh.flush()
        os.fsync(self.efh.fileno())
        if self.fh:
            os.fsync(self.fh.fileno())

    def now_file(self, doc: dict[str, Any]) -> None:
        """Replace thermal_now.json atomically (a reader never sees half a file)."""
        tmp = self._file(".thermal_now.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        os.replace(tmp, self._file("thermal_now.json"))

    def _marker(self, now: float) -> None:
        """Rewrite the running marker with the time of the last synced sample."""
        with open(self._file("running.marker"), "w") as fh:
            fh.write(json.dumps({"t": now, "pid": os.getpid()}))

    def previous_unclean(self) -> dict[str, Any] | None:
        """The marker left by a previous run that did not stop cleanly, else None."""
        raw = _read(self._file("running.marker"))
        try:
            return json.loads(raw) if raw else None
        except ValueError:
            return {"t": None, "note": "marker unreadable"}

    def close(self) -> None:
        """Clean stop: remove the marker and close the files."""
        try:
            os.remove(self._file("running.marker"))
        except OSError:
            pass
        for fh in (self.fh, self.efh):
            if fh:
                fh.close()


# ---------------------------------------------------------------- the loop


def take(
    sensors: list[dict[str, Any]], handle: Any
) -> tuple[dict[str, float], dict[str, Any] | None, dict[str, Any]]:
    """One reading: ({sensor: C}, gpu dict or None, the compact sample record without time)."""
    temps = {s["name"]: t for s in sensors if (t := _milli(s["path"])) is not None}
    gpu = gpu_sample(handle) if handle is not None else None
    if gpu and gpu["c"] is not None:
        temps["gpu"] = float(gpu["c"])
    rec = {"s": temps, "cpu": cpu_mhz(), "l1": os.getloadavg()[0]}
    if gpu:
        rec["g"] = gpu
    return temps, gpu, rec


def start_event(
    sensors: list[dict[str, Any]],
    handle: Any,
    args: argparse.Namespace,
    unclean: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Events written at start: an unclean-end notice for the previous run (if any) and the start record."""
    now = time.time()
    events = []
    if unclean is not None:
        events.append(
            {
                "t": now,
                "ev": "prev_unclean_end",
                "last_sample_t": unclean.get("t"),
                "note": unclean.get("note"),
            }
        )
    events.append(
        {
            "t": now,
            "ev": "start",
            "host": socket.gethostname(),
            "kernel": os.uname().release,
            "interval": args.interval,
            "caution": args.caution,
            "hot": args.hot,
            "gpu_limits": gpu_limits(handle) if handle is not None else None,
            "sensors": [{k: s[k] for k in ("name", "limit")} for s in sensors],
        }
    )
    return events


def limits_of(sensors: list[dict[str, Any]], handle: Any) -> dict[str, float | None]:
    """{sensor name: limit} including the GPU's driver slowdown threshold."""
    limits: dict[str, float | None] = {s["name"]: s["limit"] for s in sensors}
    if handle is not None:
        limits["gpu"] = gpu_limits(handle)["slowdown"]
    return limits


def run(args: argparse.Namespace) -> None:
    """Sample until SIGTERM / SIGINT, journaling as above."""
    sensors, handle = discover_sensors(), open_gpu()
    track = Tracker(limits_of(sensors, handle), args.caution, args.hot)
    journal = Journal(args.dir, args.keep_days)
    for ev in start_event(sensors, handle, args, journal.previous_unclean()):
        journal.event(ev)
    stop, since = threading.Event(), time.time()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        began = time.monotonic()
        step(journal, track, sensors, handle, since)
        stop.wait(max(0.0, args.interval - (time.monotonic() - began)))
    journal.event({"t": time.time(), "ev": "stop"})
    journal.close()


def step(
    journal: Journal, track: Tracker, sensors: list[dict[str, Any]], handle: Any, since: float
) -> None:
    """One sampling step: read, track, write the sample, any events, and the now-file."""
    now = time.time()
    temps, gpu, rec = take(sensors, handle)
    rec["t"] = round(now, 2)
    for ev in track.update(temps, gpu, now):
        journal.event(ev)
    journal.sample(rec, now)
    journal.now_file(track.snapshot(temps, gpu, now, since))


def once(args: argparse.Namespace) -> None:
    """Print one reading (and its snapshot) as JSON; writes nothing."""
    sensors, handle = discover_sensors(), open_gpu()
    track = Tracker(limits_of(sensors, handle), args.caution, args.hot)
    now = time.time()
    temps, gpu, rec = take(sensors, handle)
    track.update(temps, gpu, now)
    print(json.dumps({"sample": rec, "now": track.snapshot(temps, gpu, now, now)}, indent=1))


def main() -> None:
    """CLI entry."""
    ap = argparse.ArgumentParser(
        description="flightrec thermal recorder (persistent, power-loss tolerant)"
    )
    ap.add_argument(
        "--dir", default=DEFAULT_DIR, help="persistent log directory (default %(default)s)"
    )
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    ap.add_argument("--keep-days", type=int, default=14, help="daily sample files to keep")
    ap.add_argument(
        "--caution",
        type=float,
        default=CAUTION_HEADROOM,
        help="caution when within this many C of a limit",
    )
    ap.add_argument(
        "--hot", type=float, default=HOT_HEADROOM, help="hot when within this many C of a limit"
    )
    ap.add_argument("--once", action="store_true", help="print one reading and exit")
    args = ap.parse_args()
    once(args) if args.once else run(args)


if __name__ == "__main__":
    main()

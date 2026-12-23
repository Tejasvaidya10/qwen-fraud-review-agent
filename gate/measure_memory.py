"""Record the peak memory of the model server on the Mac while cases run.

    python gate/measure_memory.py SERVER_PROCESS_ID --out memory.json

Adds up the physical footprint of the server and its child processes, the number
that Activity Monitor calls "Memory", once a second. Stop it with Ctrl-C. It also
stops when the server does. 1 MB is 1,000,000 bytes. macOS only.
"""

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path


class _Usage(ctypes.Structure):
    """rusage_info_v0 from <sys/resource.h>."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
        "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime")]


def footprint(pid):
    """Physical footprint in bytes, or None if the process has ended."""
    usage = _Usage()
    failed = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 0, ctypes.byref(usage))
    return None if failed else usage.phys_footprint


def family(pid, table):
    """The process and everything it started. `table` is the output of ps -axo pid=,ppid=."""
    children = {}
    for line in table.splitlines():
        child, parent = map(int, line.split())
        children.setdefault(parent, []).append(child)
    found, waiting = [], [pid]
    while waiting:
        current = waiting.pop()
        found.append(current)
        waiting += children.get(current, [])
    return found


def processes():
    return subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True, check=True).stdout


def watch(pid, interval, read=footprint, list_processes=processes, sleep=time.sleep):
    """Sample until the server ends or Ctrl-C. Returns the peak in bytes and the number of samples."""
    peak = samples = 0
    try:
        while read(pid) is not None:
            total = sum(read(p) or 0 for p in family(pid, list_processes()))
            peak, samples = max(peak, total), samples + 1
            sleep(interval)
    except KeyboardInterrupt:
        pass
    return peak, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pid", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    args = parser.parse_args()
    if sys.platform != "darwin":
        sys.exit("This only works on macOS.")
    peak, samples = watch(args.pid, args.interval)
    if not samples:
        sys.exit(f"Could not read process {args.pid}. Check the process ID.")
    result = {"peak_memory_mb": round(peak / 1e6, 1), "samples": samples, "interval_s": args.interval}
    args.out.write_text(json.dumps(result) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

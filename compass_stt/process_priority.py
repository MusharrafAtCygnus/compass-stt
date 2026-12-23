"""Keep the training process on the CPU's fast cores (Windows).

On hybrid Intel CPUs (performance + efficiency cores), Windows 11 may treat a
process that is not in the foreground (for example when the screen is locked) as
background work: it applies "efficiency mode" (EcoQoS power throttling) and
schedules its threads on the efficiency cores. A training step contains several
points where the CPU waits for the GPU and then queues the next kernels, so a
slower core leaves the GPU idle and halves throughput, in phases that come and go
as the scheduler moves the thread.

``prefer_fast_cores`` opts the current process out of power throttling and can
raise its priority class; both are reversible, per-process and need no admin
rights. On other platforms the functions do nothing.
"""

from __future__ import annotations

import ctypes
import sys

PROCESS_POWER_THROTTLING_INFORMATION_CLASS = 4  # ProcessPowerThrottling
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
PRIORITY_CLASSES = {"normal": 0x20, "above_normal": 0x8000, "high": 0x80}


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def _kernel32():
    if sys.platform != "win32":
        return None
    return ctypes.WinDLL("kernel32", use_last_error=True)


def disable_power_throttling() -> bool:
    """Opt this process out of EcoQoS / efficiency mode. Returns True on success."""
    k32 = _kernel32()
    if k32 is None:
        return False
    state = _PowerThrottlingState(PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                  PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0)  # control speed, state = off
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    ok = k32.SetProcessInformation(ctypes.c_void_p(k32.GetCurrentProcess()),
                                   PROCESS_POWER_THROTTLING_INFORMATION_CLASS,
                                   ctypes.byref(state), ctypes.sizeof(state))
    return bool(ok)


def set_priority(level: str) -> bool:
    """Set this process's priority class: ``normal``, ``above_normal`` or ``high``."""
    k32 = _kernel32()
    if k32 is None:
        return False
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    return bool(k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), PRIORITY_CLASSES[level]))


def prefer_fast_cores(priority: str = "high") -> dict:
    """Disable power throttling and set the priority class (no-op off Windows)."""
    return {"power_throttling_off": disable_power_throttling(),
            "priority": priority if set_priority(priority) else None}


def worker_init(_worker_id: int = 0) -> None:
    """DataLoader ``worker_init_fn``: no throttling, but normal priority (workers inherit the parent's)."""
    disable_power_throttling()
    set_priority("normal")

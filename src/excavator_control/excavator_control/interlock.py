"""One "may the machine drive forward?" signal, and what its silence means.

motor_node holds one of these per monitor (proximity, limestone). ROS-free so
the fail-safe rules can be tested without servos.
"""


class Interlock:
    """Permits forward motion only while a monitor keeps saying it is safe.

    Silence is treated as unsafe rather than ignored. If the monitor crashes
    or the camera is unplugged its topic simply stops, and an interlock that
    quietly switches itself off when it breaks is worse than none -- by then
    you are relying on it. For the same reason it starts out blocked.
    """

    def __init__(self, name, required=True, timeout=1.0):
        self.name = name
        self.required = bool(required)
        self.timeout = timeout
        self.ok = False
        self._heard_at = None

    def hear(self, ok, now):
        """Record a message from the monitor. Returns True if the answer changed."""
        changed = self._heard_at is None or bool(ok) != self.ok
        self.ok, self._heard_at = bool(ok), now
        return changed

    def blocked(self, now):
        """Why forward motion is blocked, or None if this interlock permits it."""
        if not self.required:
            return None
        if self._heard_at is None:
            return f"no {self.name} signal yet"
        age = now - self._heard_at
        if age > self.timeout:
            return f"no {self.name} signal for {age:.1f} s"
        return None if self.ok else f"{self.name} says stop"

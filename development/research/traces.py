"""Two deliberately supplied kinds of short history, not learned storage."""

from collections import deque


class Traces:
    """Keep recent frames and the ends of each single-sensor event stream.

    For every sensor j and value v, remember the first and latest frames
    in which j was v. No role, winning action or pay-off enters a write.
    """

    def __init__(self, width, window):
        self.width = width
        self.window = deque(maxlen=window)
        self.first = {}
        self.last = {}

    def see(self, bits):
        if len(bits) != self.width or any(b not in (0, 1) for b in bits):
            raise ValueError("Expected a binary frame")
        frame = tuple(bits)
        self.window.appendleft(frame)
        for event in enumerate(frame):
            self.first.setdefault(event, frame)
            self.last[event] = frame

    def read(self, now, *, window=True, events=True):
        """Return named bits for humans. Only the bit values go into a decision tree."""
        if len(now) != self.width:
            raise ValueError("Wrong number of sensors")
        result = {f"x{j}": b for j, b in enumerate(now)}
        zero = (0,) * self.width
        if window:
            for i in range(self.window.maxlen):
                frame = self.window[i] if i < len(self.window) else zero
                for j, b in enumerate(frame):
                    result[f"lag{i + 1}:x{j}"] = b
        if events:
            for j in range(self.width):
                for v in (0, 1):
                    condition = f"x{j}={v}"
                    result[f"seen({condition})"] = int((j, v) in self.first)
                    for age, table in (("first", self.first), ("last", self.last)):
                        frame = table.get((j, v), zero)
                        for k, b in enumerate(frame):
                            if k != j:
                                result[f"{age}({condition}):x{k}"] = b
        return result

# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""In-process observation ledger. Scope is supplied by the trusted episode runner."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Scope:
    instance: str
    split: str
    scene: str
    trajectory: str

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in vars(self).values()):
            raise ValueError("incomplete scope")


@dataclass(frozen=True)
class Observation:
    time: int
    received: int
    pixels: bytes
    visible: bool
    visit: int

    def __post_init__(self):
        if (type(self.pixels) is not bytes or len(self.pixels) != 4096 or
                type(self.visible) is not bool or self.received < self.time):
            raise ValueError("invalid camera record")


@dataclass(frozen=True)
class Forecast:
    generated: int
    target: int
    version: str
    evidence: tuple
    prediction: bytes


class Ledger:
    def __init__(self):
        self._camera = {}
        self._predictions = {}

    def append(self, scope, row):
        if type(scope) is not Scope:
            raise TypeError("invalid scope")
        if type(row) is Forecast:
            if row.generated >= row.target or not row.version or any(t > row.generated for t in row.evidence):
                raise ValueError("forecast provenance")
            self._predictions.setdefault(scope, []).append(row)
            return
        if type(row) is not Observation:
            raise TypeError("untyped source")
        log = self._camera.setdefault(scope, {})
        if row.time in log:
            raise ValueError("observation already recorded")
        log[row.time] = row

    def clear(self, scope):
        self._camera.pop(scope, None)
        self._predictions.pop(scope, None)

    def recall(self, scope, now, mode="content"):
        """Known blank at now triggers lookup. The preceding frame is the visual query."""
        log = self._camera.get(scope, {})
        q, last = log.get(now-1), log.get(now)
        if (not q or not last or last.visible or not q.visible or q.visit != last.visit or
                max(q.received, last.received) > now):
            return None
        candidates = []
        for t, b in log.items():
            a = log.get(t-1)
            if (t < q.time and a and a.visible and b.visible and a.visit == b.visit
                    and max(a.received, b.received) <= now):
                candidates.append((a, b))
        if not candidates or mode == "empty":
            return None
        if mode == "latest":
            return max(candidates, key=lambda pair: pair[1].time)
        if mode not in ("content", "far"):
            raise ValueError(mode)
        # Derived key uses only the recorded end image. Latest wins distance ties.
        sign = 1 if mode == "content" else -1
        def rank(pair):
            b = pair[1]
            return sign*sum((x-y)**2 for x, y in zip(q.pixels, b.pixels)), -b.time
        return min(candidates, key=rank)

    def recall_window(self, scope, now, length, mode="content", max_age=None, sequence_frames=2):
        """Recall one consecutive visible visit window ending before current input."""
        if length not in (2, 4, 6):
            raise ValueError("unsupported window length")
        if mode not in ("content", "latest", "sequence", "empty"):
            raise ValueError(mode)
        if max_age is not None and (isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < 0):
            raise ValueError("invalid max_age")
        if sequence_frames < 1:
            raise ValueError("invalid sequence_frames")
        log = self._camera.get(scope, {})
        q, last = log.get(now - 1), log.get(now)
        if (not q or not last or last.visible or not q.visible or q.visit != last.visit or
                max(q.received, last.received) > now or mode == "empty"):
            return None
        candidates = []
        for t, b in log.items():
            if not b.visible or b.visit == q.visit or t >= q.time:
                continue
            window = tuple(log.get(x) for x in range(t - length + 1, t + 1))
            if any(x is None or not x.visible or x.visit != b.visit for x in window):
                continue
            if any(x.received > now or x.time >= q.time for x in window):
                continue
            if max_age is not None and now - window[0].time > max_age:
                continue
            candidates.append(window)
        if not candidates:
            return None
        if mode == "latest":
            return max(candidates, key=lambda w: w[-1].time)
        if mode == "content":
            query = (q,)
        else:
            visible = [q]
            t = q.time - 1
            while len(visible) < sequence_frames:
                prev = log.get(t)
                if (prev is None or not prev.visible or prev.visit != q.visit or
                        prev.received > now or prev.time >= q.time):
                    break
                visible.insert(0, prev)
                t -= 1
            query = tuple(visible)
        def score(window):
            suffix = window[-len(query):]
            return sum((x-y)**2 for a, b in zip(query, suffix, strict=True)
                       for x, y in zip(a.pixels, b.pixels))
        return min(candidates, key=lambda w: (score(w), -w[-1].time))

    def recall_visible_before_gap(self, scope, now, gap, length, max_age=None):
        """Return the last consecutive visible window before a known missing run."""
        if length not in (2, 4, 6):
            raise ValueError("unsupported window length")
        if isinstance(gap, bool) or not isinstance(gap, int) or gap < 1:
            raise ValueError("invalid gap")
        if max_age is not None and (isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < 0):
            raise ValueError("invalid max_age")
        log = self._camera.get(scope, {})
        tail = tuple(log.get(t) for t in range(now-gap+1, now+1))
        if len(tail) != gap or any(o is None or o.visible or o.received > now for o in tail):
            return None
        end = now - gap
        last = log.get(end)
        if last is None or not last.visible or last.received > now:
            return None
        if any(o.visit != last.visit for o in tail):
            return None
        window = tuple(log.get(t) for t in range(end-length+1, end+1))
        if any(o is None or not o.visible or o.visit != last.visit or o.received > now for o in window):
            return None
        if max_age is not None and now - window[0].time > max_age:
            return None
        return window

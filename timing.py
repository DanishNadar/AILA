from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class Span:
    name: str
    start_ms: int = field(default_factory=now_ms)
    end_ms: Optional[int] = None

    def stop(self) -> int:
        self.end_ms = now_ms()
        return self.duration_ms()

    def duration_ms(self) -> int:
        if self.end_ms is None:
            return now_ms() - self.start_ms
        return self.end_ms - self.start_ms


class Perf:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.spans: Dict[str, Span] = {}
        self.events: List[dict] = []

    def log(self, message: str, **data) -> None:
        payload = " ".join(f"{k}={v}" for k, v in data.items())
        line = f"[AILA][{self.req_id}] {message}"
        if payload:
            line += " | " + payload
        print(line, flush=True)
        self.events.append({"t_ms": now_ms(), "message": message, "data": data})

    def start(self, name: str) -> None:
        self.spans[name] = Span(name=name)
        self.log(f"START {name}")

    def stop(self, name: str) -> int:
        if name not in self.spans:
            self.spans[name] = Span(name=name)
        ms = self.spans[name].stop()
        self.log(f"STOP {name}", ms=ms)
        return ms

    def mark(self, name: str, **data) -> None:
        self.log(f"MARK {name}", **data)

    def as_dict(self) -> Dict[str, int]:
        return {k: s.duration_ms() for k, s in self.spans.items()}

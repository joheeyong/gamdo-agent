"""요청 횟수 제한 (인메모리·단일 프로세스).

분석 한 건은 Claude 호출 한 번과 수백 MB짜리 픽셀 처리다. 제한이 없으면 주소를
아는 누구든 반복 호출만으로 LLM 사용량과 서버 메모리를 바닥낼 수 있다.

- 슬라이딩 윈도: 키마다 최근 요청 시각을 들고, 창 안의 개수가 상한에 닿으면 거절한다.
- 한 번의 검사에 여러 (키, 규칙) 묶음을 넘길 수 있다. 모두 통과해야 기록한다 —
  한 묶음이라도 막히면 아무것도 기록하지 않는다 (거절된 요청이 다른 창을 깎지 않게).
- 작업 저장소(jobs.py)와 같은 전제다: 프로세스 하나. 서버를 여러 대로 늘리면
  저장소를 공유 캐시(Redis 등)로 바꿔야 한다. 재시작하면 기록은 사라진다.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

log = logging.getLogger("gamdo-agent.ratelimit")

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}

# 들고 있는 키 수의 상한. IP를 바꿔 가며 두드리면 키가 끝없이 늘어난다.
# 넘으면 만료된 키를 치우고, 그래도 넘으면 가장 오래 조용했던 키부터 버린다.
_MAX_KEYS = 20_000


def _now() -> float:
    """시계. 테스트가 창이 지나가는 것을 확인하려고 바꿔 끼운다."""
    return time.monotonic()


@dataclass(frozen=True)
class Rule:
    """window_sec 초 동안 limit번까지."""

    limit: int
    window_sec: float


def parse_rules(spec: str) -> tuple[Rule, ...]:
    """"60/3600,300/86400" → (Rule(60, 3600), Rule(300, 86400)).

    형식이 틀리면 ValueError. 빈 문자열은 규칙 없음(제한 없음)이다.
    """
    rules: list[Rule] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        limit_s, sep, window_s = part.partition("/")
        if not sep:
            raise ValueError(f"rate rule must be '<count>/<seconds>': {part!r}")
        limit, window = int(limit_s), float(window_s)
        if limit < 0 or not math.isfinite(window) or window <= 0:
            raise ValueError(f"rate rule out of range: {part!r}")
        rules.append(Rule(limit, window))
    return tuple(rules)


def rules_from_env(name: str, default: str) -> tuple[Rule, ...]:
    """env에서 규칙을 읽는다. 값이 틀리면 기본값을 쓰고 경고를 남긴다 —
    오타 하나로 제한이 통째로 풀리면 안 된다."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return parse_rules(default)
    try:
        return parse_rules(raw)
    except ValueError as exc:
        log.warning("%s 값이 올바르지 않아 기본값(%s)을 쓴다: %s", name, default, exc)
        return parse_rules(default)


def enabled() -> bool:
    """GAMDO_RATE_LIMIT이 0/false/no/off면 끈다. 기본은 켜짐."""
    return os.getenv("GAMDO_RATE_LIMIT", "").strip().lower() not in _FALSY


class RateLimiter:
    def __init__(self, max_keys: int = _MAX_KEYS):
        self._max_keys = max_keys
        self._lock = threading.Lock()
        # (key, window_sec) → 그 창에 기록된 요청 시각 (오래된 것이 왼쪽)
        self._hits: dict[tuple[str, float], deque[float]] = {}

    # ── 내부 (락을 잡은 상태에서만 호출) ──

    def _trim(self, hits: deque[float], window: float, now: float) -> None:
        cutoff = now - window
        while hits and hits[0] <= cutoff:
            hits.popleft()

    def _evict(self, now: float) -> None:
        if len(self._hits) <= self._max_keys:
            return
        for slot in [s for s, h in self._hits.items() if not h or h[-1] <= now - s[1]]:
            del self._hits[slot]
        overflow = len(self._hits) - self._max_keys
        if overflow > 0:
            oldest = sorted(self._hits, key=lambda s: self._hits[s][-1])[:overflow]
            for slot in oldest:
                del self._hits[slot]

    # ── 공개 API ──

    def check(self, checks: list[tuple[str, tuple[Rule, ...]]]) -> float | None:
        """모든 (키, 규칙들)이 통과하면 한 번씩 기록하고 None을 돌려준다.

        하나라도 막히면 아무것도 기록하지 않고, 다시 시도할 수 있을 때까지 남은
        초(가장 긴 것)를 돌려준다. limit이 0인 규칙은 항상 막는다.
        """
        with self._lock:
            now = _now()
            retry_after = 0.0
            for key, rules in checks:
                for rule in rules:
                    hits = self._hits.get((key, rule.window_sec))
                    if hits is not None:
                        self._trim(hits, rule.window_sec, now)
                    count = len(hits) if hits else 0
                    if count >= rule.limit:
                        # 가장 오래된 기록이 창을 벗어나면 자리가 난다
                        wait = (hits[0] + rule.window_sec - now) if hits else rule.window_sec
                        retry_after = max(retry_after, wait)
            if retry_after > 0:
                return retry_after

            for key, rules in checks:
                for rule in rules:
                    self._hits.setdefault((key, rule.window_sec), deque()).append(now)
            self._evict(now)
            return None

    def reset(self) -> None:
        """기록을 모두 지운다 (테스트용)."""
        with self._lock:
            self._hits.clear()

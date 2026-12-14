"""메모리에 오래 남던 것들의 상한·정리 확인."""
import time

import numpy as np
from PIL import Image

import jobs
import param_engine


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_finished_job_is_swept_without_further_requests():
    """요청이 더 오지 않아도 보관 시간이 지나면 결과가 지워진다."""
    store = jobs.JobStore(max_workers=1, ttl_seconds=0.2)
    try:
        snap = store.submit("k", "u", lambda on_stage: {"image_base64": "x" * 1000})
        assert _wait(lambda: store._jobs[snap.job_id].finished_at is not None)
        # get/submit/find 를 부르지 않고 내부 상태만 본다 (부르면 그때 정리된다)
        assert _wait(lambda: not store._jobs, timeout=5.0)
        assert not store._by_key
        assert store._sweep_timer is None  # 남은 작업이 없으면 다시 예약하지 않는다
    finally:
        store.shutdown()


def test_sweep_keeps_fresh_jobs_and_reschedules(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(jobs, "_now", lambda: clock["t"])
    store = jobs.JobStore(max_workers=1, ttl_seconds=600)
    try:
        snap = store.submit("k", "u", lambda on_stage: {"ok": True})
        assert _wait(lambda: store._jobs[snap.job_id].finished_at is not None)
        assert store.sweep() == 1          # 아직 보관 시간 안
        assert store._sweep_timer is not None
        clock["t"] += 601
        assert store.sweep() == 0
        assert store._sweep_timer is None
    finally:
        store.shutdown()


def test_only_one_sweep_timer_for_many_jobs():
    store = jobs.JobStore(max_workers=2, ttl_seconds=600)
    try:
        for i in range(8):
            store.submit(f"k{i}", "u", lambda on_stage: {"ok": True})
        assert _wait(lambda: all(j.finished_at is not None for j in store._jobs.values()))
        first = store._sweep_timer
        assert first is not None
        store.submit("k9", "u", lambda on_stage: {"ok": True})
        assert _wait(lambda: all(j.finished_at is not None for j in store._jobs.values()))
        assert store._sweep_timer is first
    finally:
        store.shutdown()
    assert store._sweep_timer is None


def test_reference_cache_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(param_engine, "_REF_CACHE_MAX", 5)
    monkeypatch.setattr(param_engine, "_ref_cache", {})
    paths = []
    for i in range(12):
        p = tmp_path / f"ref_{i}.jpg"
        Image.fromarray(np.full((32, 32, 3), 20 * i, dtype=np.uint8)).save(p)
        paths.append(str(p))
        assert param_engine.measure_reference_target([str(p)]) is not None
    assert len(param_engine._ref_cache) == 5
    # 가장 최근 것은 남아 있어 다시 재지 않는다
    last = param_engine.measure_reference_target([paths[-1]])
    assert last is param_engine.measure_reference_target([paths[-1]])

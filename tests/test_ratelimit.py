"""요청 횟수 제한 (ratelimit.py)과 게스트 세션.

- 슬라이딩 윈도: 상한·창 경과·여러 규칙 묶음의 원자성·키 수 상한
- env 규칙 해석 (오타는 제한 해제가 아니라 기본값으로)
- 게스트 세션: 발급, 인증 강제 모드 통과, 사용자 데이터 엔드포인트 거절
- 서버 적용: 사용자는 uid, 게스트는 IP 기준 · 전체 하루 상한 · 서비스 토큰 면제
  · 같은 작업 재요청은 세지 않음 · 429 본문과 Retry-After
"""

import pytest
from fastapi.testclient import TestClient

import auth
import jobs
import ratelimit
import server
from ratelimit import RateLimiter, Rule

SECRET = "s" * 48


# ── RateLimiter ──


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(ratelimit, "_now", lambda: now[0])
    return now


def test_allows_up_to_limit_then_blocks(clock):
    rl = RateLimiter()
    rules = (Rule(3, 60),)
    assert [rl.check([("k", rules)]) for _ in range(3)] == [None, None, None]
    assert rl.check([("k", rules)]) == pytest.approx(60)


def test_retry_after_is_time_until_oldest_leaves(clock):
    rl = RateLimiter()
    rules = (Rule(2, 60),)
    rl.check([("k", rules)])
    clock[0] += 20
    rl.check([("k", rules)])
    clock[0] += 10
    # 가장 오래된 기록(1000초)이 1060초에 창을 벗어난다 — 지금은 1030초
    assert rl.check([("k", rules)]) == pytest.approx(30)


def test_window_slides(clock):
    rl = RateLimiter()
    rules = (Rule(2, 60),)
    rl.check([("k", rules)])
    rl.check([("k", rules)])
    assert rl.check([("k", rules)]) is not None
    clock[0] += 60
    assert rl.check([("k", rules)]) is None


def test_keys_are_independent(clock):
    rl = RateLimiter()
    rules = (Rule(1, 60),)
    assert rl.check([("a", rules)]) is None
    assert rl.check([("b", rules)]) is None
    assert rl.check([("a", rules)]) is not None


def test_all_rules_of_a_key_must_pass(clock):
    rl = RateLimiter()
    rules = (Rule(2, 60), Rule(3, 3600))
    assert rl.check([("k", rules)]) is None
    assert rl.check([("k", rules)]) is None
    clock[0] += 60  # 분 창은 비었지만 시간 창에는 2건이 남아 있다
    assert rl.check([("k", rules)]) is None
    clock[0] += 60
    wait = rl.check([("k", rules)])
    assert wait is not None and wait > 3000  # 시간 창이 막는다


def test_blocked_request_records_nothing(clock):
    """한 묶음이 막히면 다른 묶음도 깎이지 않는다 — 거절된 요청이 전체 상한을 먹지 않게."""
    rl = RateLimiter()
    mine, shared = (Rule(1, 60),), (Rule(2, 60),)
    assert rl.check([("me", mine), ("global", shared)]) is None
    for _ in range(5):
        assert rl.check([("me", mine), ("global", shared)]) is not None
    # 전체 상한에는 첫 요청 한 건만 기록돼 있어야 한다
    assert rl.check([("other", mine), ("global", shared)]) is None
    assert rl.check([("third", mine), ("global", shared)]) is not None


def test_zero_limit_always_blocks(clock):
    rl = RateLimiter()
    assert rl.check([("k", (Rule(0, 60),))]) == pytest.approx(60)


def test_no_rules_means_unlimited(clock):
    rl = RateLimiter()
    assert all(rl.check([("k", ())]) is None for _ in range(100))


def test_key_count_is_bounded(clock):
    rl = RateLimiter(max_keys=10)
    rules = (Rule(5, 60),)
    for i in range(50):
        clock[0] += 1
        rl.check([(f"ip:{i}", rules)])
    assert len(rl._hits) <= 10
    # 최근 키의 기록은 남아 있다
    assert len(rl._hits[("ip:49", 60)]) == 1


def test_expired_keys_are_dropped_before_live_ones(clock):
    rl = RateLimiter(max_keys=3)
    rules = (Rule(5, 60),)
    rl.check([("old1", rules)])
    rl.check([("old2", rules)])
    clock[0] += 120  # 위 둘은 창을 벗어났다
    rl.check([("live1", rules)])
    rl.check([("live2", rules)])
    assert {k for k, _ in rl._hits} == {"live1", "live2"}


def test_parse_rules():
    assert ratelimit.parse_rules("60/3600, 300/86400") == (Rule(60, 3600), Rule(300, 86400))
    assert ratelimit.parse_rules("") == ()


@pytest.mark.parametrize("bad", ["60", "x/60", "60/x", "-1/60", "60/0", "60/-5", "60/inf"])
def test_parse_rules_rejects_garbage(bad):
    with pytest.raises(ValueError):
        ratelimit.parse_rules(bad)


def test_bad_env_falls_back_to_default(monkeypatch):
    """오타 하나로 제한이 풀리면 안 된다."""
    monkeypatch.setenv("GAMDO_RATE_X", "sixty per hour")
    assert ratelimit.rules_from_env("GAMDO_RATE_X", "5/60") == (Rule(5, 60),)
    monkeypatch.setenv("GAMDO_RATE_X", "7/10")
    assert ratelimit.rules_from_env("GAMDO_RATE_X", "5/60") == (Rule(7, 10),)
    monkeypatch.setenv("GAMDO_RATE_X", "  ")
    assert ratelimit.rules_from_env("GAMDO_RATE_X", "5/60") == (Rule(5, 60),)


@pytest.mark.parametrize("value,expected", [
    ("", True), ("1", True), ("on", True), ("0", False), ("false", False), ("OFF", False),
])
def test_enabled_flag(monkeypatch, value, expected):
    monkeypatch.setenv("GAMDO_RATE_LIMIT", value)
    assert ratelimit.enabled() is expected


# ── 서버 ──


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("GAMDO_SESSION_SECRET", SECRET)
    monkeypatch.setenv("GAMDO_AUTH_REQUIRED", "1")
    monkeypatch.delenv("GAMDO_RATE_LIMIT", raising=False)
    for env, _default in server._RATE_DEFAULTS.values():
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(server, "APP_TOKEN", "")
    monkeypatch.setattr(server, "analyze_user", lambda **kw: {"ok": True})
    monkeypatch.setattr(server, "transform_photo", lambda **kw: {"ok": True})
    monkeypatch.setattr(server, "get_reference_image_paths", lambda _uid: [])
    store = jobs.JobStore(max_workers=2, max_queued=50)
    monkeypatch.setattr(server, "_job_store", store)
    yield
    store.shutdown(wait=True)


@pytest.fixture
def client():
    return TestClient(server.app)


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _user(uid: str = "111") -> dict:
    return _bearer(auth.issue_session(uid)[0])


def _guest(client) -> dict:
    r = client.post("/api/session/guest")
    assert r.status_code == 200, r.text
    return _bearer(r.json()["data"]["session_token"])


def _assert_error(resp, status: int, code: str):
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert body["success"] is False
    assert body["error_code"] == code
    assert isinstance(body["error"], str) and body["error"]


# 깨진 사진이라 분석은 success:false로 끝나지만(HTTP 200) 인증·횟수 제한은 그 전에 걸린다
_ANALYZE = {"image_base64": "x"}


# ── 게스트 세션 ──


def test_guest_session_is_issued(client):
    r = client.post("/api/session/guest")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data["guest"] is True
    assert data["user_id"].startswith(auth.GUEST_UID_PREFIX)
    assert auth.verify_session(data["session_token"]) == data["user_id"]
    assert isinstance(data["session_expires_at"], int)


def test_guest_uids_are_unique(client):
    a = client.post("/api/session/guest").json()["data"]["user_id"]
    b = client.post("/api/session/guest").json()["data"]["user_id"]
    assert a != b


def test_guest_session_needs_secret(client, monkeypatch):
    monkeypatch.delenv("GAMDO_SESSION_SECRET")
    _assert_error(client.post("/api/session/guest"), 503, "session_not_configured")


def test_guest_can_analyze_when_auth_required(client):
    h = _guest(client)
    _assert_error(client.post("/api/analyze-and-transform", json=_ANALYZE), 401, "session_invalid")
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=h).status_code == 200
    assert client.post("/api/apply-transform", json=_ANALYZE, headers=h).status_code == 200
    r = client.post("/api/jobs/analyze-and-transform", json=_ANALYZE, headers=h)
    assert r.status_code == 202
    # 게스트가 만든 작업은 그 게스트 세션으로만 조회된다
    job_id = r.json()["job_id"]
    assert client.get(f"/api/jobs/{job_id}", headers=h).status_code == 200
    _assert_error(client.get(f"/api/jobs/{job_id}", headers=_guest(client)), 404, "job_not_found")
    _assert_error(client.get(f"/api/jobs/{job_id}", headers=_user()), 404, "job_not_found")


def test_guest_cannot_touch_user_data(client, monkeypatch):
    h = _guest(client)
    calls = []
    monkeypatch.setattr(server, "analyze_user", lambda **kw: calls.append(kw) or {})
    monkeypatch.setattr(server, "delete_user_data", lambda uid: calls.append(uid) or True)

    # 남의 user_id를 넣은 분석·대표 사진 조회
    _assert_error(
        client.post("/api/analyze-and-transform", json={**_ANALYZE, "user_id": "222"}, headers=h),
        403, "forbidden_user",
    )
    _assert_error(client.get("/api/reference-images/222", headers=h), 403, "forbidden_user")
    # 피드 스타일 분석은 user_id가 비어 있어도 게스트에게는 닫혀 있다
    _assert_error(client.post("/api/analyze-user", json={}, headers=h), 403, "forbidden_user")
    _assert_error(
        client.post("/api/analyze-user", json={"user_id": "222"}, headers=h), 403, "forbidden_user"
    )
    # 사용자 세션이 필요한 엔드포인트
    _assert_error(client.post("/api/firebase-token", headers=h), 401, "session_invalid")
    _assert_error(client.delete("/api/me/data", headers=h), 401, "session_invalid")
    assert calls == []


def test_guest_uid_never_gets_firebase_token(monkeypatch):
    monkeypatch.setattr(auth, "_firebase_app_or_none", lambda: object())
    assert auth.create_firebase_token("guest:abc") is None


def test_instagram_session_is_never_issued_for_guest_looking_uid():
    assert server._try_issue_session("guest:123") == (None, None)
    token, exp = server._try_issue_session("123")
    assert auth.verify_session(token) == "123" and exp


# ── 횟수 제한: 형식 ──


def test_rate_limited_response_shape(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_GUEST_SESSION", "2/3600")
    assert client.post("/api/session/guest").status_code == 200
    assert client.post("/api/session/guest").status_code == 200
    r = client.post("/api/session/guest")
    _assert_error(r, 429, "rate_limited")
    body = r.json()
    assert 1 <= body["retry_after"] <= 3600
    assert r.headers["retry-after"] == str(body["retry_after"])
    assert "시간" in body["error"] or "분" in body["error"]


@pytest.mark.parametrize("seconds,expected", [
    (5, "잠시 후"), (59, "잠시 후"), (60, "1분 후"), (61, "2분 후"),
    (3599, "60분 후"), (3600, "1시간 후"), (3601, "2시간 후"), (86400, "24시간 후"),
])
def test_rate_limit_message(seconds, expected):
    assert expected in server._rate_limit_message(seconds)


def test_default_limits_are_valid():
    for name in server._RATE_DEFAULTS:
        assert server._rules(name), name


# ── 횟수 제한: 누구 몫으로 세는가 ──


def test_user_is_counted_by_uid(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "2/3600")
    a, b = _user("111"), _user("222")
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=a).status_code == 200
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=a).status_code == 200
    _assert_error(
        client.post("/api/analyze-and-transform", json=_ANALYZE, headers=a), 429, "rate_limited"
    )
    # 다른 사용자는 같은 IP여도 자기 몫이 따로 있다
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=b).status_code == 200
    # 세션을 새로 받아도 같은 uid면 같은 몫이다
    _assert_error(
        client.post("/api/analyze-and-transform", json=_ANALYZE, headers=_user("111")),
        429, "rate_limited",
    )


def test_guest_is_counted_by_ip_not_by_session(client, monkeypatch):
    """게스트 세션은 누구나 새로 받는다 — uid로 세면 세션만 바꿔 제한을 벗어난다."""
    monkeypatch.setenv("GAMDO_RATE_AI_GUEST", "2/3600")
    assert client.post(
        "/api/analyze-and-transform", json=_ANALYZE, headers=_guest(client)).status_code == 200
    assert client.post(
        "/api/analyze-and-transform", json=_ANALYZE, headers=_guest(client)).status_code == 200
    _assert_error(
        client.post("/api/analyze-and-transform", json=_ANALYZE, headers=_guest(client)),
        429, "rate_limited",
    )
    # 로그인한 사용자는 게스트 몫과 섞이지 않는다
    assert client.post(
        "/api/analyze-and-transform", json=_ANALYZE, headers=_user()).status_code == 200


def test_ai_endpoints_share_one_budget(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "3/3600")
    monkeypatch.setattr(server, "refine_transform",
                        lambda *a, **kw: {"changes": {}, "comment": "", "unsupported": None})
    h = _user()
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=h).status_code == 200
    assert client.post("/api/analyze-user", json={}, headers=h).status_code == 200
    assert client.post(
        "/api/refine-transform",
        json={"image_base64": "x", "params": {}, "request": "밝게"}, headers=h,
    ).status_code == 200
    _assert_error(
        client.post("/api/jobs/analyze-and-transform", json=_ANALYZE, headers=h),
        429, "rate_limited",
    )


def test_render_has_its_own_budget(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    monkeypatch.setenv("GAMDO_RATE_RENDER_USER", "2/60")
    h = _user()
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=h).status_code == 200
    assert client.post("/api/apply-transform", json=_ANALYZE, headers=h).status_code == 200
    assert client.post("/api/apply-transform", json=_ANALYZE, headers=h).status_code == 200
    _assert_error(
        client.post("/api/apply-transform", json=_ANALYZE, headers=h), 429, "rate_limited"
    )


def test_global_daily_cap(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_GLOBAL", "3/86400")
    for uid in ("1", "2", "3"):
        assert client.post(
            "/api/analyze-and-transform", json=_ANALYZE, headers=_user(uid)).status_code == 200
    _assert_error(
        client.post("/api/analyze-and-transform", json=_ANALYZE, headers=_user("4")),
        429, "rate_limited",
    )


def test_blocked_user_does_not_eat_global_budget(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    monkeypatch.setenv("GAMDO_RATE_AI_GLOBAL", "2/86400")
    a = _user("1")
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=a).status_code == 200
    for _ in range(5):
        _assert_error(
            client.post("/api/analyze-and-transform", json=_ANALYZE, headers=a),
            429, "rate_limited",
        )
    assert client.post(
        "/api/analyze-and-transform", json=_ANALYZE, headers=_user("2")).status_code == 200


def test_service_token_is_exempt(client, monkeypatch):
    monkeypatch.setattr(server, "APP_TOKEN", "apptok")
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    monkeypatch.setenv("GAMDO_RATE_AI_GUEST", "1/3600")
    monkeypatch.setenv("GAMDO_RATE_AI_GLOBAL", "1/86400")
    for _ in range(4):
        assert client.post(
            "/api/analyze-and-transform", json=_ANALYZE, headers=_bearer("apptok")
        ).status_code == 200


def test_unauthenticated_requests_are_rejected_before_counting(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_GUEST", "1/3600")
    for _ in range(5):
        _assert_error(
            client.post("/api/analyze-and-transform", json=_ANALYZE), 401, "session_invalid"
        )
    # 401로 끝난 요청은 몫을 쓰지 않았다
    assert client.post(
        "/api/analyze-and-transform", json=_ANALYZE, headers=_guest(client)).status_code == 200


def test_forbidden_requests_are_not_counted(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    h = _user("111")
    for _ in range(3):
        _assert_error(
            client.post("/api/analyze-and-transform", json={**_ANALYZE, "user_id": "222"},
                        headers=h),
            403, "forbidden_user",
        )
    assert client.post("/api/analyze-and-transform", json=_ANALYZE, headers=h).status_code == 200


def test_resubmitting_same_job_is_not_counted(client, monkeypatch):
    """앱은 백그라운드 복귀·재시도 때 같은 요청을 다시 보낸다. Claude를 다시 부르지
    않는 요청까지 세면 정상 사용자가 제한에 걸린다."""
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    h = _user()
    first = client.post("/api/jobs/analyze-and-transform", json=_ANALYZE, headers=h)
    assert first.status_code == 202
    job_id = first.json()["job_id"]
    # 같은 요청: 진행 중이면 같은 작업. 실패로 끝났다면 새 작업이라 제한에 걸린다.
    again = client.post("/api/jobs/analyze-and-transform", json=_ANALYZE, headers=h)
    if again.status_code == 202:
        assert again.json()["job_id"] == job_id
    else:
        _assert_error(again, 429, "rate_limited")
    # 다른 사진은 새 작업이다
    _assert_error(
        client.post("/api/jobs/analyze-and-transform", json={"image_base64": "y"}, headers=h),
        429, "rate_limited",
    )


def test_resubmit_of_finished_job_is_free(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    monkeypatch.setattr(
        server, "_run_analyze_and_transform",
        lambda req, on_stage=None: server.AnalyzeAndTransformResponse(success=True, analysis={}),
    )
    h = _user()
    first = client.post("/api/jobs/analyze-and-transform", json=_ANALYZE, headers=h)
    job_id = first.json()["job_id"]
    server._job_store.shutdown(wait=True)  # 작업이 끝날 때까지 기다린다
    assert client.get(f"/api/jobs/{job_id}", headers=h).json()["status"] == "done"
    for _ in range(3):
        again = client.post("/api/jobs/analyze-and-transform", json=_ANALYZE, headers=h)
        assert again.status_code == 202 and again.json()["job_id"] == job_id


def test_polling_and_health_are_not_limited(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    h = _user()
    job_id = client.post(
        "/api/jobs/analyze-and-transform", json=_ANALYZE, headers=h).json()["job_id"]
    for _ in range(50):
        assert client.get(f"/api/jobs/{job_id}", headers=h).status_code == 200
        assert client.get("/health").status_code == 200


def test_session_endpoints_are_limited_by_ip(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_SESSION", "2/600")
    monkeypatch.setattr(server, "INSTAGRAM_CLIENT_ID", "")
    body = {"code": "c", "redirect_uri": "u"}
    assert client.post("/api/instagram/exchange-token", json=body).status_code == 200
    # 세션 재발급과 토큰 교환은 같은 몫을 쓴다 (둘 다 Instagram 호출을 유발)
    _assert_error(
        client.post("/api/session", json={"access_token": ""}), 401, "instagram_token_invalid"
    )
    _assert_error(client.post("/api/instagram/exchange-token", json=body), 429, "rate_limited")
    _assert_error(client.post("/api/session", json={"access_token": "t"}), 429, "rate_limited")


def test_instagram_proxy_is_limited(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_INSTAGRAM", "1/600")

    def boom(*a, **kw):
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(server.httpx, "Client", boom)
    assert client.post("/api/instagram/media", json={"access_token": "t"}).status_code == 200
    _assert_error(
        client.post("/api/instagram/stories", json={"access_token": "t"}), 429, "rate_limited"
    )


def test_light_endpoints_are_limited(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_LIGHT", "2/60")
    h = _user("111")
    assert client.get("/api/reference-images/111", headers=h).status_code == 200
    assert client.get("/api/reference-images/111", headers=h).status_code == 200
    _assert_error(client.get("/api/reference-images/111", headers=h), 429, "rate_limited")


def test_can_be_switched_off(client, monkeypatch):
    monkeypatch.setenv("GAMDO_RATE_AI_USER", "1/3600")
    monkeypatch.setenv("GAMDO_RATE_LIMIT", "0")
    h = _user()
    for _ in range(5):
        assert client.post(
            "/api/analyze-and-transform", json=_ANALYZE, headers=h).status_code == 200


def test_transition_mode_counts_sessionless_requests_by_ip(client, monkeypatch):
    """인증 강제를 끈 서버에서도 세션 없는 요청은 IP 몫으로 센다."""
    monkeypatch.delenv("GAMDO_AUTH_REQUIRED")
    monkeypatch.setenv("GAMDO_RATE_AI_GUEST", "1/3600")
    assert client.post("/api/analyze-and-transform", json=_ANALYZE).status_code == 200
    _assert_error(client.post("/api/analyze-and-transform", json=_ANALYZE), 429, "rate_limited")

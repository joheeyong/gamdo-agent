"""테스트 공통 설정."""

import pytest


@pytest.fixture(autouse=True)
def _known_server_state(monkeypatch):
    """테스트가 이 기기의 운영 설정과 앞선 테스트의 흔적에 좌우되지 않게 한다.

    - server.py는 import될 때 `.env`를 읽는다. 운영 서버를 겸하는 기기에서는 거기에
      GAMDO_AUTH_REQUIRED=1이나 횟수 제한 값이 들어 있어, 그대로 두면 "세션 없이도
      통과"를 전제로 한 테스트가 401을 받는다. 기본 상태(인증 강제 꺼짐·횟수 제한
      기본값)로 맞추고, 필요한 테스트가 직접 켠다.
    - 요청 횟수 기록은 서버 모듈에 하나뿐이다. 테스트끼리 섞이면 순서에 따라
      엉뚱한 테스트가 429를 받는다 — 테스트마다 비우고 시작한다.
    """
    import server

    monkeypatch.delenv("GAMDO_AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("GAMDO_RATE_LIMIT", raising=False)
    for env, _default in server._RATE_DEFAULTS.values():
        monkeypatch.delenv(env, raising=False)

    server._rate_limiter.reset()
    yield
    server._rate_limiter.reset()

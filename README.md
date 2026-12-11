# GAMDO Agent Server

감도(GAMDO) 앱의 AI 사진 코칭 백엔드입니다. FastAPI 서버이며, 스타일 분석·사진 분석은
서버 머신에 로그인된 **`claude` CLI(`claude -p`)** 로 실행합니다. Anthropic API 키
(`ANTHROPIC_API_KEY`)는 쓰지 않습니다 — 남아 있으면 CLI의 로그인 경로를 가로채지 않도록
자식 프로세스 환경에서 지웁니다. 보정 파라미터 계산과 픽셀 처리는 서버에서 직접 합니다
(OpenCV·MediaPipe).

## 실행

```bash
# 의존성 설치 (uv 권장)
uv sync --extra test              # Firebase 커스텀 토큰까지 쓰려면 --extra firebase 추가
# 또는: pip install -e '.[test]'   /   pip install -e '.[firebase]'

# claude CLI 로그인 (서버를 돌릴 계정으로 한 번)
claude                            # 대화형으로 실행해 /login. 헤드리스라면 `claude setup-token` → CLAUDE_CODE_OAUTH_TOKEN

# 환경변수
cp .env.example .env              # 아래 표 참고

# 서버 실행
python server.py                  # → http://localhost:8000 , 문서: /docs (GAMDO_ENABLE_DOCS=1일 때)

# 테스트
.venv/bin/pytest -q
```

## macOS에서 상시 실행 (launchd)

개발 Mac 한 대를 서버로 쓸 때의 설정이다. 서버·ngrok 터널·잠자기 방지를 launchd에
등록하면 로그인할 때 자동으로 켜지고, 오류로 꺼져도 launchd가 몇 초 안에 다시 띄운다.

```bash
# 전제: .venv 설치, .env에 CLAUDE_CODE_OAUTH_TOKEN, ngrok 로그인(ngrok config add-authtoken)
NGROK_URL=https://<고정 도메인>.ngrok-free.dev deploy/macos/install.sh
deploy/macos/install.sh --dry-run          # 등록하지 않고 만들어질 파일만 확인

launchctl kickstart -k gui/$(id -u)/com.gamdo.server   # 서버 코드 변경 반영
deploy/macos/uninstall.sh                               # 셋 다 끄고 등록 해제
```

| 등록 이름 | 하는 일 | 로그 |
| --- | --- | --- |
| `com.gamdo.server` | `uvicorn server:app` (8000번, 자동 리로드 없음) | `server.log` |
| `com.gamdo.ngrok` | 앱의 기본 서버 주소(고정 ngrok 도메인) → 8000번 | `~/Library/Logs/gamdo/ngrok.log` |
| `com.gamdo.caffeinate` | `caffeinate -ims` — 서버가 다시 켜지는 사이에도 잠들지 않게 | - |
| `com.gamdo.claudecheck` | `ops/claude_check.py` — 로그인할 때와 매일 09:00에 Claude CLI 인증·사진 전달 점검 | `~/Library/Logs/gamdo/claude_check.log` |

- 템플릿은 `deploy/macos/*.plist.template`이고, `install.sh`가 이 저장소 경로·ngrok·claude 위치로 채운다.
  launchd는 로그인 셸의 PATH를 모르므로 claude CLI가 있는 폴더를 PATH로 넘긴다.
- 노트북 덮개를 닫으면 잠자기 방지와 상관없이 잠든다. 재부팅 뒤에는 로그인해야 켜진다.
- `/health`는 서버만 본다. Claude 로그인·토큰 상태는 정기 점검이 본다:
  - 서버와 같은 환경으로 `claude -p`에 짧은 요청(haiku)을 보내 응답을 확인한다.
  - 인증이 통과하면 분석과 같은 경로·모델로 단색 이미지 한 장을 보내 색을 맞히는지 본다
    (CLI 업데이트로 이미지 전달이 깨지면 `kind: "vision"`).
  - 인증 실패(401·로그인 안 됨)·사진 전달 실패·응답 없음·토큰 만료 30일 전이면 macOS 알림을 띄운다.
  - 결과는 `~/Library/Logs/gamdo/claude_check.json`, 밖에서는 `GET /health/claude`
    (`ok`·`kind`·`checked_at`·`token_days_left`만, 오류 원문은 싣지 않음).
  - 수동 실행: `.venv/bin/python ops/claude_check.py` (`--no-notify`로 알림 없이).
- `CLAUDE_CODE_OAUTH_TOKEN`은 `claude setup-token`으로 만든 1년짜리다. `.env`에
  `CLAUDE_CODE_OAUTH_TOKEN_ISSUED=YYYY-MM-DD`(발급일)를 두면 만료가 가까울 때 알린다.
  교체: 새 토큰을 `.env`에 넣고 발급일을 바꾼 뒤 `launchctl kickstart -k gui/$(id -u)/com.gamdo.server`.

## 환경변수

| 이름 | 기본값 | 설명 |
| --- | --- | --- |
| `GAMDO_SESSION_SECRET` | (없음) | 세션 토큰 HMAC 서명 키. **32자 이상 랜덤.** 없거나 짧으면 세션 발급이 꺼진다 (`/api/session` 503, exchange-token의 세션 필드 null). 바꾸면 발급된 세션이 모두 무효가 된다. |
| `GAMDO_AUTH_REQUIRED` | 꺼짐 | `1`/`true`/`yes`면 세션 없는 요청을 401 `session_invalid`로 막는다. 꺼져 있으면 과도기 규칙(아래). Instagram을 연결하지 않은 사용자는 게스트 세션(`/api/session/guest`)으로 통과한다. |
| `GAMDO_RATE_LIMIT` | 켜짐 | `0`/`false`/`no`/`off`면 요청 횟수 제한을 끈다. 세부 한도는 아래 '요청 횟수 제한'. |
| `APP_TOKEN` | (없음) | 서비스 토큰. `Authorization: Bearer <APP_TOKEN>`이면 항상 통과하고 uid 제한도 없다. 과도기에 설정돼 있으면 세션도 APP_TOKEN도 없는 요청은 401. |
| `FIREBASE_SERVICE_ACCOUNT` | (없음) | Firebase 서비스 계정 JSON 파일 경로. `firebase` extra 설치 필요. 없으면 `/api/firebase-token`은 503 `firebase_not_configured`. |
| `INSTAGRAM_CLIENT_ID` / `INSTAGRAM_CLIENT_SECRET` | (없음) | Instagram 로그인 OAuth 앱 자격증명 (code → token 교환). |
| `GAMDO_MAX_BODY_MB` | `50` | 요청 본문 상한(MB). 넘으면 413. |
| `GAMDO_CLAUDE_MODEL` | `claude-opus-5-5` | 사진 분석에 쓰는 Claude 모델 ID. 별칭 대신 버전을 고정한다. |
| `GAMDO_MAX_CONCURRENT` | `3` | 이미지 처리 동시 실행 수 (메모리 보호). |
| `GAMDO_MAX_JOBS` | `4` | 비동기 분석 작업(`/api/jobs/...`) 워커 스레드 수. 픽셀 처리는 여전히 `GAMDO_MAX_CONCURRENT`로 묶인다. |
| `GAMDO_MAX_QUEUED_JOBS` | `20` | 대기 중인 작업 상한. 넘으면 새 작업은 503 `busy`. |
| `CLAUDE_CODE_OAUTH_TOKEN` | (선택) | 헤드리스 서버에서 `claude` CLI 로그인 대신 쓰는 토큰. |
| `PORT` | `8000` | `python server.py` 실행 포트. |
| `GAMDO_ENABLE_DOCS` | 꺼짐 | `1`/`true`/`yes`면 API 문서(`/docs`, `/redoc`, `/openapi.json`)를 연다. 문서는 인증 없이 열리므로 운영에서는 끈다. |

## 인증

앱은 모든 요청에 `Authorization: Bearer <session_token>`을 보낸다.

- **세션 토큰**: `v1.<base64url(payload)>.<base64url(HMAC-SHA256(secret, "v1."+payload_b64))>`,
  payload `{"uid": "<instagram user_id>", "iat": <unix초>, "exp": <unix초>}`, 유효기간 30일.
- **인증 면제**: `/health`, `/health/claude`, `/api/instagram/callback`, `/api/instagram/exchange-token`,
  `/api/instagram/deauthorize`, `/api/instagram/data-deletion` (뒤의 둘은 Meta 서명 검증),
  `/api/session`, `/api/session/guest`, `/api/instagram/media`, `/api/instagram/stories`
  (뒤의 둘은 요청의 IG access_token 자체가 자격증명).
- **게스트 세션** — Instagram을 연결하지 않은 사용자("나중에 하기")가 쓴다.
  `POST /api/session/guest`가 uid `guest:<무작위>`인 세션을 준다 (형식·유효기간은 사용자 세션과 같다).
  - 되는 것: 사진 분석(`analyze-and-transform`, `jobs/...`), `apply-transform`, `refine-transform`.
    `user_id`는 비워서 보낸다 — 값이 있으면 403 `forbidden_user`.
  - 안 되는 것: `analyze-user`·`reference-images/{user_id}` (403 `forbidden_user`),
    `firebase-token`·`DELETE /api/me/data` (401 `session_invalid`). 게스트에게는 서버에 둔 데이터가 없다.
  - 게스트 세션은 누구나 받을 수 있으므로 신원 증명이 아니다. 남용은 요청 횟수 제한(IP 기준)으로 막는다.
- **그 외 엔드포인트**
  - 유효한 세션 → uid 확보. 요청의 `user_id`(본문 또는 경로)가 비어 있지 않고 uid와 다르면
    403 `forbidden_user` (`analyze-user`, `analyze-and-transform`, `reference-images/{user_id}`).
  - `APP_TOKEN`과 일치 → 서비스 토큰, 항상 통과.
  - 세션 없음/무효: `GAMDO_AUTH_REQUIRED`가 켜져 있으면 401 `session_invalid`.
    꺼져 있으면(과도기) 예전 동작 — `APP_TOKEN`이 있으면 401, 없으면 통과(경고 로그).
    단, 대표 사진은 과도기에도 본인 세션으로만 다룬다 (아래).
- `/api/firebase-token`은 과도기에도 세션이 필수다 (uid가 있어야 토큰을 만든다).
- **대표 사진 보호** — 과도기에도 남의 `user_id`로 대표 사진을 읽거나 바꾸지 못한다.
  서비스 토큰(`APP_TOKEN`)은 예외로 통과한다.
  - `GET /api/reference-images/{user_id}`, `user_id`가 있는 `POST /api/analyze-user`:
    세션이 없으면 401 `session_invalid` (모델도 부르지 않는다).
  - `POST /api/analyze-and-transform`, `POST /api/jobs/analyze-and-transform`:
    세션이 없으면 `user_id`를 비우고 진행한다 — 분석은 되지만 대표 사진 맞춤은 빠진다.
- 인증 관련 에러 본문: `{"success": false, "error": "<메시지>", "error_code": "<코드>"}`
  (`session_invalid`, `forbidden_user`, `instagram_token_invalid`, `instagram_unavailable`,
  `session_not_configured`, `firebase_not_configured`, `rate_limited`).

### 요청 횟수 제한

분석 한 건은 Claude 호출 한 번과 수백 MB짜리 픽셀 처리다. 한도를 넘으면 429
`{"success": false, "error": "<사용자에게 보여 줄 문장>", "error_code": "rate_limited", "retry_after": <초>}`와
`Retry-After` 헤더로 답한다. 인증·인가에서 거절된 요청(401·403)은 세지 않는다.

- **누구 몫으로 세는가** — Instagram 세션은 uid, 게스트 세션과 세션 없는 요청(과도기)은 IP.
  게스트 uid로 세면 세션을 새로 받는 것만으로 한도를 벗어나기 때문이다.
  서비스 토큰(`APP_TOKEN`)은 세지 않는다.
- **IP** — uvicorn이 넣어 준 접속 주소다. uvicorn은 `127.0.0.1`(같은 기기의 ngrok)이 붙인
  `X-Forwarded-For`만 믿는다. 다른 프록시 뒤에 둘 때는 `--forwarded-allow-ips`를 맞춰야
  모든 요청이 프록시의 IP 한 몫으로 묶이지 않는다.
- **같은 작업 재요청은 세지 않는다** — `jobs/analyze-and-transform`에 같은 요청을 다시 보내
  기존 작업을 돌려받는 경우(앱의 백그라운드 복귀·재시도). 작업 조회(`GET /api/jobs/{id}`)와
  `/health`도 세지 않는다.
- 기록은 메모리에 있다 (프로세스 하나 전제, 재시작하면 초기화). 서버를 여러 대로 늘리면
  공유 저장소로 바꿔야 한다.

한도는 `"횟수/초"`를 쉼표로 이어 쓴다. 값이 틀리면 기본값을 쓰고 경고를 남긴다.

| 환경변수 | 기본값 | 대상 |
| --- | --- | --- |
| `GAMDO_RATE_AI_USER` | `60/3600,300/86400` | Claude를 부르는 요청(분석 시작·다듬기·피드 스타일 분석) — 사용자 1명 |
| `GAMDO_RATE_AI_GUEST` | `20/3600,60/86400` | 위와 같음 — 게스트·세션 없는 요청, IP 1개 |
| `GAMDO_RATE_AI_GLOBAL` | `2000/86400` | 위와 같음 — 서버 전체 (계정·IP를 나눠도 넘지 못하는 상한) |
| `GAMDO_RATE_RENDER_USER` | `90/60` | `apply-transform` — 사용자 1명 |
| `GAMDO_RATE_RENDER_GUEST` | `45/60` | `apply-transform` — 게스트, IP 1개 |
| `GAMDO_RATE_SESSION` | `20/600` | `/api/session`, `/api/instagram/exchange-token` — IP 1개 |
| `GAMDO_RATE_GUEST_SESSION` | `10/3600,30/86400` | `/api/session/guest` — IP 1개 |
| `GAMDO_RATE_INSTAGRAM` | `60/600` | `/api/instagram/media`, `/api/instagram/stories` — IP 1개 |
| `GAMDO_RATE_LIGHT` | `120/60` | `reference-images`, `firebase-token`, `DELETE /api/me/data` — 사용자 1명 |

### 배포 순서

1. 서버에 `GAMDO_SESSION_SECRET`을 넣고 배포한다 (`GAMDO_AUTH_REQUIRED`는 끈 채로).
   세션을 보내지 않는 기존 앱 빌드도 사진 분석·보정은 그대로 된다. 다만 위의 대표 사진
   보호 때문에 스타일 분석(`user_id` 포함)과 대표 사진 조회는 401을 받고, 분석에서
   대표 사진 맞춤이 빠진다.
2. 세션을 보내는 새 앱을 배포하고, 사용자 대부분이 업데이트할 때까지 기다린다.
   새 앱은 Instagram을 연결하지 않았으면 게스트 세션을 받아 보낸다.
3. `GAMDO_AUTH_REQUIRED=1`을 설정하고 서버를 재시작한다. 이때부터 옛 앱 빌드는 401을 받는다
   (세션을 보내지 않는 빌드 전부, 그리고 게스트 세션을 모르는 빌드의 미연결 사용자).
   옛 앱에 `APP_TOKEN`이 들어 있었다면 그 값은 여전히 서비스 토큰으로 통과하므로,
   함께 바꾸거나 비운다.
4. (선택) Firebase: 서비스 계정 JSON을 서버에 두고 `FIREBASE_SERVICE_ACCOUNT`를 설정,
   `firebase` extra를 설치한 뒤, 앱 저장소의 `database.rules.json`을
   `firebase deploy --only database`로 배포한다.

## API

모든 응답은 `{"success": bool, ..., "error": str | null}` 형식이다. 처리 중 오류는 대부분
HTTP 200 + `success: false`로, 인증 오류는 위의 HTTP 상태 코드로 온다. 자세한 스키마는 `/docs` (`GAMDO_ENABLE_DOCS=1`일 때).

| 메서드 | 경로 | 인증 | 설명 |
| --- | --- | --- | --- |
| GET | `/health` | 면제 | 상태 확인 |
| GET | `/health/claude` | 면제 | 마지막 Claude CLI 점검 결과 (`ok`·`kind`·`checked_at`·`token_days_left`) |
| POST | `/api/analyze-user` | 필요 (`user_id`가 있으면 세션 필수) | 게시글/피드/스토리 → 스타일 프로필. `user_id`가 있으면 대표 사진 3장을 저장 |
| POST | `/api/analyze-and-transform` | 필요 | 사진 분석 + 보정 이미지 생성. `user_id`의 대표 사진을 목표값으로 사용 (세션 없으면 `user_id` 무시). 동기, 구버전 앱용 |
| POST | `/api/jobs/analyze-and-transform` | 필요 | 위와 같은 작업을 백그라운드로 시작 → `job_id` (202) |
| GET | `/api/jobs/{job_id}` | 필요 | 작업 상태·결과 조회 (폴링) |
| POST | `/api/apply-transform` | 필요 | 슬라이더 값으로 보정 (미리보기/저장) |
| POST | `/api/refine-transform` | 필요 | 결과 사진과 사용자 요청(말)으로 보정 값 고치기 — 값만 돌려주고 그리기는 apply-transform |
| GET | `/api/reference-images/{user_id}` | 사용자 세션 필수 (게스트 불가) | 대표 사진 base64 목록 (본인 것만) |
| GET | `/api/instagram/callback` | 면제 | OAuth 콜백 → `gamdo://oauth/instagram` 리디렉션 |
| POST | `/api/instagram/exchange-token` | 면제 | code → long-lived 토큰 교환. 세션도 함께 발급 |
| POST | `/api/instagram/media` | 면제 | Instagram 미디어 목록 프록시 |
| POST | `/api/instagram/stories` | 면제 | Instagram 스토리 목록 프록시 |
| POST | `/api/session` | 면제 | IG long-lived 토큰 → 감도 세션 재발급 |
| POST | `/api/session/guest` | 면제 | Instagram 미연결 사용자의 게스트 세션 발급. 응답 `data`: `{session_token, session_expires_at, user_id: "guest:...", guest: true}` |
| POST | `/api/firebase-token` | 사용자 세션 필수 (게스트 불가) | Firebase 커스텀 토큰 (uid = Instagram user_id) |
| DELETE | `/api/me/data` | 사용자 세션 필수 (게스트 불가) | 앱의 'Instagram 연결 해제' — 세션 사용자의 서버 데이터(대표 사진) 삭제 |
| POST | `/api/instagram/deauthorize` | Meta 서명 | Meta 연결 해제 콜백 (`signed_request`) → 해당 사용자 데이터 삭제 |
| POST | `/api/instagram/data-deletion` | Meta 서명 | Meta 데이터 삭제 콜백 → 삭제 후 `{url, confirmation_code}` |

### POST `/api/instagram/exchange-token`

```json
// 요청
{ "code": "<authorization code>", "redirect_uri": "https://.../api/instagram/callback" }
// 응답
{
  "success": true,
  "data": {
    "access_token": "<long-lived token>",
    "user_id": "17841400000000000",
    "session_token": "v1.xxx.yyy",       // 세션 미설정 서버면 null
    "session_expires_at": 1767225600     // unix초, 세션 미설정 서버면 null
  }
}
```

### POST `/api/session`

서버가 `https://graph.instagram.com/me?fields=user_id,username`을 토큰(Authorization 헤더)으로
불러 검증하고, 응답의 `user_id`(없으면 `id`)로 세션을 발급한다.

```json
// 요청
{ "access_token": "<instagram long-lived token>" }
// 응답
{ "success": true, "data": { "session_token": "v1...", "session_expires_at": 1767225600, "user_id": "..." } }
```

- IG 토큰 무효/만료 → 401 `instagram_token_invalid` (앱은 로그아웃 처리)
- Instagram 장애·응답 이상 → 502 `instagram_unavailable` (앱은 로그아웃하지 않는다)
- 세션 비밀키 미설정 → 503 `session_not_configured`

### 사용자 데이터 삭제 (Meta 앱 심사)

서버가 사용자별로 오래 두는 것은 대표 사진 폴더(`reference_images/<user_id>`)뿐이다
(분석 캐시·작업 기록은 메모리에서 30분 안에 사라진다). 세 경로 모두 이 폴더를 지운다.

- 앱: `DELETE /api/me/data` (세션). 앱은 이어서 Firebase `users/<uid>`도 지운다.
- Meta 콜백: 본문 `signed_request`(form)를 `INSTAGRAM_CLIENT_SECRET`으로 HMAC-SHA256 검증한다.
  서명이 틀리면 400이고 아무것도 지우지 않는다. 데이터 삭제 콜백은
  `GAMDO_DELETION_STATUS_URL`(기본 `https://gamdo-app-2026.web.app/data-deletion.html`)에
  확인 코드를 붙여 돌려준다.
- Meta 앱 설정에 등록할 값: 연결 해제 콜백 `<서버>/api/instagram/deauthorize`,
  데이터 삭제 요청 `<서버>/api/instagram/data-deletion`.

### POST `/api/firebase-token`

```json
// 응답
{ "success": true, "data": { "firebase_token": "<custom token>" } }
```

서비스 계정·패키지 미설정 → 503 `firebase_not_configured` (앱은 Firebase Auth 없이 진행).

### POST `/api/analyze-user`

```json
// 요청
{
  "posts":   [{ "text": "오늘 카페에서", "image_url": "https://scontent...cdninstagram.com/...", "timestamp": "2025-01-01" }],
  "feeds":   [{ "image_base64": "..." }],
  "stories": [],
  "user_id": "17841400000000000"
}
// 응답
{ "success": true, "data": { "styleProfile": { ... }, "summary": "...", "referenceImages": ["ref_0.jpg", ...] } }
```

### POST `/api/analyze-and-transform`

```json
// 요청
{ "image_base64": "...", "style_profile": { ... }, "user_id": "...", "media_type": "image/jpeg", "reshape_enabled": false }
// 응답
{ "success": true, "analysis": { ... }, "image_base64": "...", "params": { ... }, "params_comment": "..." }
```

같은 사진·프로필·사용자·대표 사진 조합의 분석 결과는 30분간 캐시된다 (대표 사진이 바뀌면
캐시를 쓰지 않는다).

### 비동기 분석 작업 — `POST /api/jobs/analyze-and-transform`, `GET /api/jobs/{job_id}`

분석은 30~70초 걸린다. 앱이 백그라운드로 가서 연결이 끊겨도 서버가 계속 처리하도록
작업으로 맡기고 폴링한다.

```json
// POST /api/jobs/analyze-and-transform — 요청 본문은 동기 엔드포인트와 같다. 응답 HTTP 202
{ "success": true, "job_id": "<32 hex>", "status": "queued" }
// 대기열이 가득 차면 HTTP 503
{ "success": false, "error_code": "busy", "error": "..." }

// GET /api/jobs/{job_id} — 응답 200
{
  "success": true, "job_id": "...",
  "status": "queued | running | done | error",
  "stage": "queued | analyzing | rendering | done | error",
  "elapsed_sec": 12.3,
  "result": { ... },   // status == done일 때만 — 동기 응답과 같은 모양 (아니면 null)
  "error": "..."       // status == error일 때만 — 사람용 메시지 (아니면 null)
}
// 없거나 만료됐거나 다른 사용자의 작업이면 HTTP 404
{ "success": false, "error_code": "job_not_found", "error": "..." }
```

- 인증·인가는 동기 엔드포인트와 같다 (`user_id`가 세션 uid와 다르면 403, 세션이 없으면
  `user_id`를 비우고 진행). 세션으로 만든
  작업은 같은 uid의 세션으로만 조회된다 (다르면 404 — 존재 여부를 드러내지 않는다).
- 같은 요청(사진·프로필·user_id·media_type·reshape_enabled + 세션 uid)이 대기·진행 중이거나
  성공 후 보관 중이면 새 작업을 만들지 않고 그 `job_id`를 돌려준다. 실패한 작업은 합치지 않는다.
- 분석이 실패하면(동기 응답의 `success: false`) `status: "error"`. 메시지에는 내부 정보를 싣지 않고
  원인은 서버 로그에 남긴다.
- 인메모리 저장이다. 완료/실패 후 30분 보관, 전체 200개를 넘으면 오래된 완료 작업부터 지운다.
  서버가 재시작되면(reload 포함) 작업이 사라진다 → 앱은 404를 받으면 다시 시작한다.

# coding-harness

OpenCode 없이 동작하는 로컬 **Agent Runtime** (headless CLI).
OpenAI-compatible Chat/Tool-Calling API(OpenRouter 등) 위에서 동작하며,
단일 에이전트부터 Planner→Implementer→Reviewer 파이프라인, 병렬 lane 격리,
범용 채팅까지 지원한다. 표준 라이브러리만 사용 — 의존성 설치 불필요.

핵심 계층:

```
Features   : Coding / Review / Chat          (AgentSpec + Pipeline)
Runtime    : AgentLoop · Tools · Sandbox     (도메인 무관)
Run        : runs/index.jsonl 라이프사이클    (모든 실행의 공통 단위)
Provider   : OpenAI-compatible + Model Router
```

## 빠른 시작

```powershell
$env:OPENROUTER_API_KEY = "sk-or-..."

# 기본 실행 (--agent coding 이 기본 스펙)
python agent.py `
  --workdir D:\game `
  --model stealth/ox-alpha `
  --task-file task.md

# 일반 대화 (도구 없음 — runtime 범용성 검증 슬라이스)
"파이썬 데코레이터 설명해줘`nexit" | python agent.py --workdir . --model stealth/ox-alpha --mode chat

# 병렬 lane: worktree 격리 + 성공 시 자동 커밋
python agent.py --workdir D:\game --model stealth/ox-alpha `
  --task-file task-a.md `
  --worktree task-a --on-complete commit

# 파이프라인: 역할별 모델 분리 + fallback 체인
python agent.py --workdir . --mode pipeline `
  --model stealth/ox-alpha `
  --implementer-model z-ai/glm-5.2:free `
  --reviewer-model nvidia/nemotron-3-ultra-550b-a55b:free `
  --fallback-models "minimax/minimax-m3:free" `
  --task-file task.md
```

## 아키텍처

```
agent.py              CLI 엔트리포인트 (run 디렉터리 생성, 전체 조립, Run 기록)
harness/
  agents.py           AgentSpec 레지스트리 (coding/planner/reviewer/chat 빌트인)
                      - system_prompt / allowed_tools / completion_policy /
                        context_policy / model_policy
                      - 코딩 전용 프롬프트·게이트가 여기서 정의됨 (core는 도메인 중립)
  chat.py             대화 vertical slice (--mode chat 백엔드)
  runs.py             Run 레지스트리: index.jsonl append-only 라이프사이클 +
                      파일 락(병렬 lane 안전) + fold 조회 + list/show CLI
  providers.py        Provider 추상화 + OpenAI-compatible 클라이언트
                      (429/5xx 지수 백오프 + jitter, Retry-After 준수)
  router.py           모델 fallback 라우터 — 한 모델이 죽으면 다음 모델로 이어감
  sandbox.py          경로 샌드박스 + multi-repo workspace (rw/ro 권한)
  policy.py           run_command 권한 정책 (deny / approval-required / allow)
  profile.py          프로젝트 프로필(.project-agent.toml) + 테스트 게이트
  tools.py            도구 레지스트리 (파일/검색/패치/셸/git, 출력 크기 제한)
  loop.py             agent loop (max turns, timeout, compaction, checkpoint/resume)
  pipeline.py         Planner → Implementer → Reviewer (역할별 모델/도구 스코프)
  worktree.py         git worktree 격리 + 자동 커밋/머지 (python -m harness.worktree)
selftest.py           오프라인 종합 셀프테스트 33개 시나리오 (네트워크 불필요)
```

## V2 기능

### Git Worktree 격리 ★
`--worktree <name>`: 저장소 형제 위치에 `<repo>-worktrees/<name>` 워크트리를 만들고
브랜치 `agent/<name>`에서 작업. 여러 lane이 같은 repo를 동시에 수정해도 충돌 없음.
`--on-complete commit` 성공 시 자동 커밋(`__pycache__` 등은 제외),
`--merge-after-success`면 메인 체크아웃으로 `--no-ff` 머지까지 수행.
수동 관리: `python -m harness.worktree add|list|remove|merge <repo> <name>`

### Checkpoint / Resume ★
모든 턴마다 `runs/<run-id>/checkpoint.json`에 messages·usage·변경 파일·테스트 출력·
elapsed 등을 원자적으로 기록. API 장애/타임아웃/Ctrl+C 후:

```powershell
python agent.py ... --resume runs\<run-id>\checkpoint.json
```

### Context 압축 ★
누적 컨텍스트가 `--compact-chars`(기본 240k ≈ 60k token)를 넘으면 오래된 턴을
모델 요약(GOAL/FILES/DECISIONS/FAILURES/TEST/NEXT)으로 치환하고 최근
`--keep-messages`개만 유지. 안전한 대화 경계에서만 절단(tool 고아 방지).
요약 실패 시 건너뛰고 계속 진행.

### Model Router / Fallback ★
`--model A --fallback-models "B,C"`: A가 재시도 소진 후 죽으면 B, C 순서로 이어서
같은 대화를 계속한다. provider 하나가 죽어도 lane 전체가 죽지 않음.

### Planner → Implementer → Reviewer
`--mode pipeline`. 각 역할은 독립 모델(`--planner-model` 등, 미지정 시 `--model`)과
도구 스코프(planner=read-only, implementer=전체, reviewer=read+test)로 실행.
Reviewer는 diff·테스트를 직접 확인하고 `VERDICT: LGTM|CHANGES_REQUIRED`를 남기며,
CHANGES_REQUIRED면 이슈 목록을 Implementer에게 되돌려 `--review-rounds`회 반복.

### Multi-repo workspace
```toml
# workspace.toml
[repos.core]
path = 'D:\work\datanova\core'
access = "ro"
[repos.lens]
path = 'D:\work\datanova\services\lens'
access = "rw"
```
`--workspace workspace.toml` 등록 후 도구에서 `repo="core"`로 읽기 접근.
ro 저장소에 대한 쓰기는 샌드박스가 거부한다(레포 복사/context 낭비 없음).

### Command permission policy
셸 명령을 패턴 분류해 세 등급으로 처리:
- **deny**: format/diskpart/shutdown/registry/service·user 조작, workdir 밖 경로 대상 파괴 명령
- **approval-required**: `git reset --hard`, push/rebase/clean, 패키지 install, 원격 스크립트 실행, workdir 내 파괴 명령
- **allow**: 나머지 (pytest, godot --headless, mvn test …)

승인 모드: `--policy interactive`(콘솔 y/N, 기본값)/`yolo`/`deny`.
거부·미승인 시 모델에게 ERROR를 피드백해 다른 접근을 유도.

### Project profile
워크디렉터의 `.project-agent.toml`:
```toml
test_commands = ["godot --headless --path . -s res://tests/all.gd"]
rules_files = ["AGENTS.md", "GAME_DESIGN.md"]
env = { GODOT_BIN = "godot" }
enforce_tests = true   # task_complete 시 test_commands 통과 강제
```
규칙 파일은 시스템 프롬프트에 주입되고, 테스트 게이트는 완료 선언을 가로채
실패 출력을 모델에 되돌려 "통과 전 완료"를 원천 차단한다. (`--no-test-gate` 해제)

### Structured run artifacts & registry
`runs/<run-id>/`에 `checkpoint.json`, `events.jsonl`(turn/tool/compaction 이벤트,
latency, tokens), `transcript.json`, `final.json` 기록.

모든 실행(코딩·파이프라인·chat)은 공통 단위 **Run**으로 `runs/index.jsonl`에
append-only 라이프사이클 레코드를 남긴다 (started → finished, 파일 락으로
병렬 lane 동시 append 안전, 30초 stale lock 자동 파손). 조회:

```powershell
python -m harness.runs list
python -m harness.runs list --status RUNNING --type coding_agent
python -m harness.runs show 20260826-154247-26740
```

나중에 Web UI는 이 fold 결과를 시각화하기만 하면 된다.

## 도구 (모델에 노출)

read_file · list_files · search_files · write_file · edit_file(exact-string patch) ·
run_command · git_status · git_diff · task_complete — 일부는 `repo=` 파라미터로
workspace 저장소 대상 지정 가능. 모든 출력은 `--max-output-chars`로 잘려 재전달되며,
도구 실패는 루프를 죽이지 않고 ERROR 문자열로 피드백된다.

## 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--max-turns` | 40 | 최대 모델 턴 (초과 exit 2) |
| `--timeout` | 1800 | 전체 wall-clock 예산 초 (exit 3) |
| `--retries` | 6 | 429/5xx 재시도 예산 |
| `--variant low/high/max` | - | reasoning.effort 힌트 |
| `--policy` | auto | interactive(콘솔)/yolo/deny |
| `--compact-chars` / `--keep-messages` | 240000 / 12 | compaction 임계/보존량 |
| `--no-checkpoint` / `--resume` | - | 체크포인트 제어 |

종료 코드: `0` 성공 / `1` 설정 오류 / `2` max turns / `3` timeout / `4` 미완료·provider 오류 / `130` 중단

## 안전/한계

- 파일 도구는 workdir(+등록 repo)로 하드 제한되지만, **run_command는 OS 격리가 아니라**
  cwd 고정 + 패턴 정책이다. 신뢰할 수 없는 태스크는 컨테이너/VM에서 실행할 것.
- `.git/` 직접 읽기·쓰기 차단. 커밋/머지는 harness가 finalize 단계에서만 수행.
- policy는 best-effort 패턴 매칭이며 우회 가능성이 있다(예: 간접 실행).

### Web UI (Session 중심, stdlib 전용)

CLI를 대체하지 않는 얇은 운영 GUI. 의존성 추가 없음.

```powershell
python server.py --port 8765 --allow-root D:\game --allow-root D:\work
# 출력된 URL(랜덤 토큰 포함)을 브라우저로 열기
```

**Session = Run.** 왼쪽 sidebar(RUNNING / CHAT / DONE / FAILED 그룹)에서 세션을
고르면 오른쪽에 다음이 열린다:

- Header: title · status · agent · model · tokens · elapsed
- Tabs:
  - **Conversation** — transcript 기반 USER/AGENT/TOOL/RESULT 블록 렌더링
    (실행 중 3초 폴링 갱신)
  - **Diff** — git diff (워킹트리가 clean하면 마지막 커밋 표시), read-only
  - **Tests** — 마지막 검증 출력 + 변경 파일 목록
  - **Events** — events.jsonl 구조화 로그
- 하단 프롬프트 입력: **실행 중인 세션에 추가 지시 전송** — 런타임의 inbox
  (`runs/<id>/inbox.jsonl`)에 큐잉되고, 에이전트는 턴 경계에서 잠금 걸고
  원자적으로 소비해 대화에 `[USER INSTRUCTION]`으로 주입한다 (유실 없음)
- Controls: Stop(graceful→force) / Resume(checkpoint) / Retry(fresh) /
  Copy result

Home(⌂)에는 Active/Completed/Failed 카운트와 모델별 토큰 사용률,
최근 세션 목록. `+ New Session` 폼은 CLI 플래그를 그대로 생성하는 유일한
경로다(UI에 실행 로직 없음).

보안: 127.0.0.1 바인드 + 랜덤 토큰 + **Host 루프백 검증**(DNS rebinding 방어)
+ CORS 차단 + allow-root/model/policy/mode 서버 측 검증. 웹 API에는 임의
셸 실행 endpoint가 없으며 서버의 직접 exec는 고정된 read-only `git diff` 하나뿐이다.
모든 tool 실행은 Agent Runtime 프로세스 내부에서만 발생한다.

API:

```
GET  /api/sessions            목록(fold)      POST /api/sessions            생성(spawn)
GET  /api/sessions/<id>       상세            POST /api/sessions/<id>/message  실행 중 지시 큐잉
GET  .../events?since=N       증분 이벤트      POST .../stop                 graceful stop
GET  .../transcript           대화 원본        POST .../resume               체크포인트 재개 (+ retry)
GET  .../diff | /tests        diff·테스트
```

구현 노트: 세션 추적을 위해 agent.py는 `--run-id`를, 런타임은 inbox 소비기를
지원한다. 그 외 런타임 변경은 없음 — UI는 여전히 argv 생성기 + 상태 리더다.

## AgentSpec

에이전트 = 설정 프로필. 코어 런타임은 도메인을 모르고, 스펙만 갈아끼운다:

```python
from harness.agents import AgentSpec, TaskCompletePolicy, register_spec

register_spec(AgentSpec(
    name="gamedev",
    system_prompt="You automate Godot projects...",
    allowed_tools=("read_file", "list_files", "search_files",
                   "write_file", "edit_file", "run_command"),
    completion=TaskCompletePolicy(test_commands=["godot --headless -s res://tests/all.gd"]),
))
```

빌트인: `coding`(전체 도구+테스트게이트) · `implementer`(pipeline용 동일) ·
`planner`(읽기 전용) · `reviewer`(읽기+테스트, 판정) · `chat`(도구 없음).
`--agent <name>` / `--mode pipeline|single|chat`으로 선택.

## 검증 상태 (2026-08-26, V3)

- `python selftest.py` — **43/43 통과** (V2 전 항목 + AgentSpec/완료정책/
  chat 슬라이스/index 동시성·stale-lock/fold/Runs CLI)
- 라이브(OpenRouter `stealth/ox-alpha`):
  - V2: single+worktree 4턴/23초 · pipeline LGTM 13턴/119초
  - V3: chat "pong" 1턴/1.6초 · single(spec 경로) 4턴/35초 · `runs list/show` 확인

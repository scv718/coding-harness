# coding-harness

OpenCode 없이 동작하는 로컬 **Agent Runtime** (headless CLI).
OpenAI-compatible Chat/Tool-Calling API(OpenRouter 등) 위에서 동작하며,
단일 에이전트부터 Planner→Implementer→Reviewer 파이프라인, 병렬 lane 격리,
범용 채팅까지 지원한다. 표준 라이브러리만 사용 — 의존성 설치 불필요.

요구 사항: Python 3.10 이상과 git. Windows와 Linux에서 확인했다(macOS는 미확인).
(3.10에서 `.project-agent.toml`·`workspace.toml`을 쓰려면 `pip install tomli`)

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

# 사내·로컬 모델: OpenAI 호환 주소면 무엇이든 (vLLM, LiteLLM, 게이트웨이)
python agent.py --workdir . --provider custom `
  --base-url http://localhost:8000/v1 `
  --model qwen2.5-coder:14b `
  --task-file task.md

# Ollama: 고유 경로(/api/chat)로 붙고 컨텍스트 길이를 요청마다 넘긴다
python agent.py --workdir . --provider ollama `
  --base-url http://localhost:11434 `
  --model gemma3:12b --num-ctx 16384 `
  --task-file task.md
```

`--provider custom`은 `--base-url`(또는 `CUSTOM_BASE_URL`)이 필수이고, 키는
선택이다(`--api-key` 또는 `CUSTOM_API_KEY`; 없으면 Authorization 헤더를 보내지
않는다). 시스템 프록시가 잡힌 PC에서 사내 주소로 붙을 때는 `NO_PROXY`에 그
호스트를 넣는다. 모델은 tool calling을 지원해야 한다.

로컬 모델은 컨텍스트가 작다. `--num-ctx`로 모델의 컨텍스트 길이(토큰)를 알려 주면
압축 시점과 도구 출력 크기를 그 창에 맞춘다(아래 "컨텍스트 길이" 절). Ollama는
OpenAI 호환 경로(`/v1`)에서는 요청별로 컨텍스트 길이를 정할 수 없으므로,
`--provider ollama`를 쓰거나 서버 쪽 설정으로 늘려 둔다.

## 아키텍처

```
agent.py              CLI 엔트리포인트 (run 디렉터리 생성, 전체 조립, Run 기록)
harness/
  agents.py           AgentSpec 레지스트리 (coding/planner/reviewer/writer/chat 빌트인)
                      - system_prompt / allowed_tools / completion_policy /
                        context_policy / model_policy
                      - 코딩 전용 프롬프트·게이트가 여기서 정의됨 (core는 도메인 중립)
  chat.py             대화 vertical slice (--mode chat 백엔드)
  runs.py             Run 레지스트리: index.jsonl append-only 라이프사이클 +
                      파일 락(병렬 lane 안전) + fold 조회 + list/show CLI
  providers.py        Provider 추상화 + OpenAI-compatible 클라이언트
                      (429/5xx 지수 백오프 + jitter, Retry-After 준수)
                      + Ollama 고유 경로(/api/chat) 클라이언트
  context.py          컨텍스트 길이 계산 (토큰 추정, 압축 기준, 초과 경고)
  textcalls.py        답변 글에 적힌 도구 호출 읽기
  router.py           모델 fallback 라우터 — 한 모델이 죽으면 다음 모델로 이어감
  sandbox.py          경로 샌드박스 + multi-repo workspace (rw/ro 권한)
  policy.py           run_command 권한 정책 (deny / approval-required / allow)
  profile.py          프로젝트 프로필(.project-agent.toml) + 테스트 게이트
  tools.py            도구 레지스트리 (파일/검색/패치/셸/git, 출력 크기 제한)
  loop.py             agent loop (max turns, timeout, compaction, checkpoint/resume)
  pipeline.py         Planner → Implementer → Reviewer (역할별 모델/도구 스코프)
  worktree.py         git worktree 격리 + 자동 커밋/머지 (python -m harness.worktree)
server.py / ui.html   로컬 Web UI (아래 Web UI 절)
selftest.py           오프라인 종합 셀프테스트 (네트워크 불필요)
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

도구 실행 도중에 끊긴 체크포인트는 결과 없는 tool call이 남는데, 재개할 때
"중단됨" 결과를 채워 넣어 API가 거부하지 않게 한다.

### Context 압축 ★
누적 컨텍스트가 `--compact-chars`(기본 240k ≈ 60k token)를 넘으면 오래된 턴을
모델 요약(GOAL/FILES/DECISIONS/FAILURES/TEST/NEXT)으로 치환하고 최근
`--keep-messages`개만 유지. 안전한 대화 경계에서만 절단(tool 고아 방지).
요약 실패 시 건너뛰고 계속 진행.

### Model Router / Fallback ★
`--model A --fallback-models "B,C"`: A가 재시도 소진 후 죽으면 B, C 순서로 이어서
같은 대화를 계속한다. provider 하나가 죽어도 lane 전체가 죽지 않음.
실패한 모델은 5분 동안 순서의 맨 뒤로 밀려, 죽은 주 모델을 턴마다 다시
기다리지 않는다.

### Planner → Implementer → Reviewer
`--mode pipeline`. 각 역할은 독립 모델(`--planner-model` 등, 미지정 시 `--model`)과
도구 스코프(planner=read-only, implementer=전체, reviewer=read+test)로 실행.
Reviewer는 diff·테스트를 직접 확인하고 `VERDICT: LGTM|CHANGES_REQUIRED`를 남기며,
CHANGES_REQUIRED면 이슈 목록을 Implementer에게 되돌려 `--review-rounds`회 반복.
도구 스코프는 실행 시점에도 검사한다(목록에 없는 도구를 모델이 불러도 거부).
Planner·Reviewer는 글로 답하면 완료이고, Implementer는 `task_complete`를
호출해야 완료다.

### Multi-repo workspace
```toml
# workspace.toml
[repos.core]
path = 'D:\work\my-project\core'
access = "ro"
[repos.web]
path = 'D:\work\my-project\services\web'
access = "rw"
```
`--workspace workspace.toml` 등록 후 도구에서 `repo="core"`로 읽기 접근.
ro 저장소에 대한 쓰기는 샌드박스가 거부한다(레포 복사/context 낭비 없음).
등록한 저장소 이름과 권한은 시스템 프롬프트에 들어간다. 모델이 `core/src/a.py`처럼
저장소를 폴더로 적어도, 작업 폴더에 그런 경로가 없으면 그 저장소로 읽는다.

저장소에 `guide = "SKILL.md"`처럼 안내 파일을 지정하면 그 파일이 시스템 프롬프트에
들어간다. 3000자 이하면 통째로, 길면 설명(front matter의 description)과 제목 목차
(줄 번호 포함), 그 파일이 가리키는 참고 파일 목록만 넣고 본문은 모델이
`read_file`로 필요한 부분을 읽는다.

### 컨텍스트 길이 (`--num-ctx`)
모델의 컨텍스트 길이를 토큰 수로 알려 주면 그 창을 기준으로 동작한다.

- **압축 시점**: 창의 1/4(`--max-tokens`를 주면 그 값)을 답변 몫으로 떼고, 나머지의
  85%를 넘으면 압축한다(16384면 약 10400토큰). 최근 메시지는 그 절반까지만 원문으로
  남기고, 과제 원문은 작으면 요약하지 않고 그대로 둔다. `--compact-chars`를 직접
  주면 그 값이 우선한다.
- **도구 출력**: 결과 하나가 압축 기준의 1/4을 넘으면 잘라서 돌려주고, 나눠 읽으라고
  알린다.
- **토큰 수**: 토크나이저 없이 글자 수로 추정한다(ASCII 3자당 1토큰, 한글 등은 1자당
  1토큰으로 넉넉하게). 모델이 보고한 prompt 토큰 수로 매 턴 보정한다.
- **초과 경고**: 보낸 대화가 창보다 길었거나 창이 가득 찼으면 stderr와
  `events.jsonl`(`context_warning`)에 남긴다. Ollama는 창을 넘은 대화를 오류 없이
  앞에서부터 잘라 읽으므로, 이 경고가 없으면 잘린 줄 알 수 없다.

AgentSpec에서도 정할 수 있다: `ModelPolicy(temperature=0.7, num_ctx=16384)`.
CLI 값이 스펙 값보다 우선한다.

### Ollama 공급자 (`--provider ollama`)
Ollama 고유 경로 `/api/chat`을 쓴다. 요청마다 `options.num_ctx`(`--num-ctx`),
`options.temperature`(`--temperature`), `options.num_predict`(`--max-tokens`)를
넘기고, 도구는 Ollama의 tools 형식으로 주고받는다. 응답의 `prompt_eval_count`·
`eval_count`가 토큰 사용량으로 기록된다. 주소는 `--base-url` 또는 `OLLAMA_HOST`
(기본 `http://localhost:11434`). thinking을 지원하는 모델은 `--think off|on|low|
medium|high|max`로 조절한다(생각에 쓴 토큰도 `--max-tokens`에 포함된다).

이미 올라가 있는 모델과 다른 `num_ctx`로 요청하면 Ollama가 모델을 다시 올린다.
서버를 여럿이 같이 쓰면 같은 값을 쓴다.

### 글로 쓴 도구 호출 읽기
모델이 도구 호출 채널 대신 답변 글에 호출을 적으면 읽어서 실행한다. 읽는 형식:

- json 코드 블록이나 답변 전체가 `{"name": …, "arguments": …}`인 경우
  (`parameters`, OpenAI식 `tool_calls` 배열도 읽는다)
- `<tool_call>{…}</tool_call>`, `<function=name>{…}</function>`
- gemma식: tool_code 코드 블록의 `name(key="value")`,
  `<start_function_call>call:name{…}<end_function_call>`

그 에이전트에 제공된 도구 이름이고 인자가 스키마(필수 항목, 모르는 키 없음, 타입)에
맞을 때만 받아들이고, 아니면 글로 둔다. 읽어 들인 턴은 `events.jsonl`에
`tool_calls_recovered`로 남는다. 끄려면 `--no-text-tool-calls`.

### 글쓰기 에이전트 (`--agent writer`)
문서를 쓰는 스펙이다. 도구는 `read_file`·`list_files`·`search_files`와, 출력
폴더에만 쓸 수 있는 `write_file`·`edit_file`이고 `run_command`는 없다. 출력 폴더는
기본 `output/`, `--output-dir`로 바꾼다(다른 에이전트에 주면 그 에이전트의 파일
도구도 그 폴더에만 쓴다).

흐름은 초안 → 자체 검토 → 수정이다. 초안을 쓰고 `task_complete`를 부르면 처음
한 번은 끝내지 않고 검토 항목(초안 다시 읽기, 과제·원자료·문체 지침과 대조, 고칠
곳 수정)을 돌려준다. 검토 뒤 다시 `task_complete`를 불러야 끝난다. 아무것도 쓰지
않고 끝내려 하면 거부한다. 붙인 지침이 길어 목차만 프롬프트에 들어간 경우, 지침
저장소의 파일을 하나도 읽지 않았으면 검토 항목에서 먼저 읽으라고 하고, 읽지 않은
채 끝내려 하면 한 번 더 돌려보낸다.

문체 지침은 읽기 전용 저장소로 붙인다. 예: humanizer 스킬 폴더(MIT)를 붙이기.

```toml
# writer-workspace.toml
[repos.style]
path = 'D:\tools\humanizer-1.5.8\humanizer'
access = "ro"
guide = "SKILL.md"
```

```powershell
python agent.py --workdir D:\docs\weekly --agent writer `
  --provider ollama --model gemma3:12b --num-ctx 16384 `
  --workspace writer-workspace.toml --task-file task.md
# 결과: D:\docs\weekly\output\ 아래
```

시스템 프롬프트에는 `SKILL.md`의 목차 요약만 들어가고, `references/` 아래 참고
파일은 모델이 `read_file(path="references/ko.md", repo="style")`로 읽는다.

#### 고르는 옵션 (기본은 모두 꺼짐)
하나씩 따로 켠다. 하나도 켜지 않으면 모델에 보내는 요청(메시지와 도구 정의)은
옵션이 없던 때와 같다.

- `--short-summary` — `task_complete`의 요약을 한 줄로 받는다. 시스템 프롬프트에
  규칙 한 줄이 붙고 도구 설명이 "한 줄이면 된다"로 바뀐다. 결과 파일만 쓰는 곳에서
  긴 요약은 출력 시간만 쓴다. `task_complete`로 끝나는 에이전트면 writer가 아니어도
  된다. planner·reviewer처럼 글로 끝나는 에이전트에 주면 효과가 없다고 알리고
  그대로 실행한다.
- `--guide FILE` — 파일 전체를 시스템 프롬프트의 GUIDE 절로 넣는다. 맨 앞의 `---`
  머리말(출처·라이선스를 적는 자리)은 빼고 넣는다. 짧은 지침에 쓴다: 지침 파일을
  읽는 턴이 없어지고 초안부터 지침을 따른다. `--num-ctx`를 준 실행에서 지침이
  압축 기준의 4분의 1을 넘으면 경고한다. workspace의 `guide =`와 함께 쓰지 않는다
  (모델에 지침이 둘이라고 알리게 되어 경고한다). writer가 아닌 에이전트에도 쓸 수
  있다.
- `--patch-review` — [writer] 검토 단계에서 문서를 다시 쓰지 않고 줄 단위로만
  고친다. 검토 항목에 초안이 줄 번호와 함께 실려 오고(6000자를 넘으면 `read_file`로
  읽으라고 한다), 모델은 `edit_lines`로 고칠 줄만 보낸다. 검토가 시작되면
  `write_file`·`edit_file`은 도구 목록에서 빠지고 불러도 실행되지 않는다.
- `--review-checks facts|FILE` — [writer] 검토 항목을 더한다. `facts`는 내장 항목
  4개(상태를 바꿔 쓰지 않았는지, 이름·수치·날짜가 제 항목에 붙어 있는지, 빠진
  항목, 덧붙인 내용)이고, 파일은 한 줄에 한 항목이다(글머리표·번호는 떼고 빈 줄·
  제목·머리말은 건너뛴다). 여러 번 줄 수 있다.
- `--keep-draft` — [writer] 첫 검토 직전의 초안을 `<run 폴더>/draft/<상대 경로>`에
  복사한다. 이미 있는 복사본은 덮어쓰지 않는다. 모델에 보내는 요청은 바뀌지 않는다.
  `--resume`으로 새 run 폴더에서 이어 가면 앞 실행의 `draft/`를 가져온다.

writer용 옵션을 다른 에이전트나 `--mode pipeline|chat`에 주면 실행 전에 오류로
끝난다. 켠 옵션은 `final.json`의 `options`에 남는다.

```powershell
python agent.py --workdir D:\docs\weekly --agent writer `
  --provider ollama --model gemma3:12b --num-ctx 16384 `
  --guide style-short.md --short-summary --patch-review `
  --review-checks facts --keep-draft --task-file task.md
```

### Command permission policy
셸 명령을 패턴 분류해 세 등급으로 처리:
- **deny**: format/diskpart/shutdown/registry/service·user 조작, mkfs·`dd of=/dev/…`·reboot,
  workdir 밖 경로(절대 경로, `..`, `~`) 대상 파괴 명령과 리다이렉션
- **approval-required**: `git reset --hard`, push/rebase/clean, 패키지 install, 원격 스크립트 실행,
  sudo, workdir 내 파괴 명령
- **allow**: 나머지 (pytest, godot --headless, mvn test …)

승인 모드: `--policy interactive`(콘솔 y/N)/`yolo`/`deny`. 지정하지 않으면
콘솔이 붙어 있을 때 interactive, 아니면 deny.
거부·미승인 시 모델에게 ERROR를 피드백해 다른 접근을 유도.

### Project profile
워크디렉터의 `.project-agent.toml`:
```toml
test_commands = ["godot --headless --path . -s res://tests/all.gd"]
rules_files = ["AGENTS.md", "GAME_DESIGN.md"]
env = { GODOT_BIN = "godot" }
enforce_tests = true   # task_complete 시 test_commands 통과 강제
fallback_encodings = ["cp949"]   # UTF-8이 아닌 파일을 읽을 때 시도할 인코딩(기본값)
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

- **파일 편집은 원래 인코딩과 줄바꿈을 지킨다.** UTF-8(BOM 포함)·UTF-16·CP949
  파일을 그 인코딩 그대로 다시 쓰고, CRLF 파일은 CRLF로 남는다. 어느 인코딩으로도
  읽히지 않는 파일은 `edit_file`이 거부한다(추측으로 다시 써서 망가뜨리지 않음).
- **run_command는 시간 제한(`--cmd-timeout`, 기본 120초)을 넘기면 셸이 띄운 자식
  프로세스까지 종료**하고 그때까지의 출력을 돌려준다. stdin은 연결하지 않으므로
  입력을 기다리는 명령은 바로 실패한다. 출력은 UTF-8이 아니면 콘솔 코드 페이지
  (한국어 Windows는 CP949)로 읽는다.
- 같은 호출이 같은 결과로 3번 이어지고 작업 폴더도 그대로면 `tool_loop_stalled`로
  멈춘다. 호출마다 파일이 바뀌면 멈추지 않는다.
- **`edit_lines`는 고르는 도구다.** 도구 범위(`allowed_tools`)에 이름을 적은
  에이전트에만 보이고 실행된다. 범위를 정하지 않은 에이전트(coding 등)가 부르면
  없는 도구로 답한다. `edits=[{line, problem, text}]`로 `read_file`이 보여 주는 줄
  번호와 고친 줄을 받는다. `text`에 여러 줄을 주면 그 줄 자리에 들어가고 `""`이면
  줄을 지운다. 틀린 항목(없는 줄, 같은 줄 두 번, 형식 오류)이 하나라도 있으면
  아무것도 바꾸지 않고 전부 다시 보내라고 답한다. 줄 수가 바뀐 뒤에는 파일을 다시
  읽기 전까지 다음 `edit_lines`를 거부한다(옛 번호로 다른 줄을 고치지 않게).
  `problem`은 고칠 이유를 먼저 적게 하는 칸이고 실행에는 쓰지 않는다. 인코딩과
  줄바꿈은 `edit_file`처럼 지킨다.

## 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--max-turns` | 40 | 최대 모델 턴 (초과 exit 2) |
| `--timeout` | 1800 | 전체 wall-clock 예산 초 (exit 3) |
| `--retries` | 6 | 429/5xx 재시도 예산 |
| `--provider` / `--base-url` | openrouter / - | `custom`은 OpenAI 호환 주소, `ollama`는 Ollama 서버 주소 |
| `--num-ctx` | - | 모델 컨텍스트 길이(토큰). 압축·도구 출력·초과 경고의 기준 |
| `--think` | 모델 기본값 | [ollama] thinking 끄기/켜기/강도 |
| `--output-dir` | - (writer는 output) | 파일 도구가 쓸 수 있는 폴더를 하나로 제한 |
| `--short-summary` | - | [single] `task_complete` 요약을 한 줄로 받음 |
| `--guide FILE` | - | [single] 파일 전체를 시스템 프롬프트에 지침으로 넣음 (workspace `guide =`와 함께 쓰지 않음) |
| `--patch-review` | - | [writer] 검토 때 줄 단위로만 고침 (`edit_lines`) |
| `--review-checks facts\|FILE` | - | [writer] 검토 항목 추가 (여러 번 가능) |
| `--keep-draft` | - | [writer] 첫 초안을 `<run 폴더>/draft/`에 보관 |
| `--no-text-tool-calls` | - | 답변 글에 적힌 도구 호출을 읽지 않음 |
| `--cmd-timeout` | 120 | run_command 기본 시간 제한 초 (최대 600) |
| `--variant low/high/max` | - | reasoning.effort 힌트 |
| `--policy` | auto | interactive(콘솔)/yolo/deny |
| `--compact-chars` / `--keep-messages` | 240000(또는 `--num-ctx` 기준) / 12 | compaction 임계/보존량 |
| `--no-checkpoint` / `--resume` | - | 체크포인트 제어 |

종료 코드: `0` 성공 / `1` 설정 오류 / `2` max turns / `3` timeout / `4` 미완료·provider 오류 /
`5` 반복 호출로 멈춤 / `6` 분석만 하고 끝남 / `130` 중단

## 안전/한계

- 파일 도구는 workdir(+등록 repo)로 하드 제한되지만, **run_command는 OS 격리가 아니라**
  cwd 고정 + 패턴 정책이다. 신뢰할 수 없는 태스크는 컨테이너/VM에서 실행할 것.
- 파일 도구는 `.git/` 안에 쓰지 못한다(읽기는 가능). 커밋/머지는 harness가
  finalize 단계에서만 수행.
- Reviewer는 테스트를 돌려야 해서 `run_command`를 갖는다. 파일 도구로는 못 쓰지만
  셸 명령으로는 쓸 수 있으므로 "읽기 전용"은 파일 도구 기준이다.
- policy는 best-effort 패턴 매칭이며 우회 가능성이 있다(예: 간접 실행).

### Web UI (Session 중심, stdlib 전용)

CLI를 대체하지 않는 얇은 운영 GUI. 의존성 추가 없음.

```powershell
python server.py --port 8765 --allow-root D:\game --allow-root D:\work
# 출력된 URL(랜덤 토큰 포함)을 브라우저로 열기

# 사내·로컬 모델로 띄우기 (모델 주소는 서버를 띄울 때만 정할 수 있다)
python server.py --allow-root D:\work --provider ollama `
  --base-url http://localhost:11434 --num-ctx 16384 --default-model gemma3:12b
```

`--runs-dir`로 실행 기록 위치를 바꿀 수 있다(기본: 스크립트 옆 `runs/`).
`--num-ctx`와 `--workspace`도 서버를 띄울 때 정하며 모든 세션에 적용된다.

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
- 파이프라인 세션은 Conversation에 단계(PHASE) 구분이 들어가고, 실행 중 지시는
  그때 돌고 있는 단계가 받는다.

Stop은 먼저 중단 신호(Windows는 Ctrl+Break, 그 외 SIGTERM)를 보내 에이전트가
체크포인트와 기록을 `interrupted`로 마감하게 하고, 8초 안에 끝나지 않으면
프로세스 트리를 강제 종료한다. 모델 응답을 기다리는 중에는 신호를 바로 처리하지
못해 강제 종료로 넘어갈 수 있다(직전 턴 체크포인트에서 재개 가능).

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
`planner`(읽기 전용) · `reviewer`(읽기+테스트, 판정) · `writer`(문서 작성, 출력
폴더에만 쓰기) · `chat`(도구 없음).
`--agent <name>` / `--mode pipeline|single|chat`으로 선택.

도구를 `optional=True`로 등록하면 `allowed_tools`에 이름을 적은 스펙에만 보인다.
완료 정책에 `tools_now(tool_ctx, allowed)`를 두면 턴마다 보여 줄 도구를 바꿀 수
있다(`--patch-review`가 검토 전후로 도구를 바꾸는 방법). 실행 옵션은
`spec_with_options(spec, ...)`가 스펙 사본을 만들어 적용하고, 등록된 스펙은 그대로
둔다.

## 검증 상태 (2026-12-22)

- `python selftest.py` — **85/85 통과**
  (Windows: Python 3.10 · 3.11 · 3.14, Linux(WSL Ubuntu): Python 3.14)
- 옵션을 모두 끈 요청이 옵션이 없던 코드와 같은지: 요청을 기록하는 로컬 서버로
  coding · implementer · planner · reviewer · chat · pipeline · writer(workspace
  지침 있음/없음, 압축이 일어나는 경우)를 양쪽 코드로 돌려 요청 본문이 모두 같음을
  확인했다. `--keep-draft`만 켠 writer도 같다.
- writer 옵션(`--short-summary` · `--guide` · `--patch-review` · `--review-checks` ·
  `--keep-draft`)은 각본대로 답하는 로컬 서버로만 확인했다. 실제 모델로는 돌리지
  않았다.
- 각본대로 답하는 로컬 OpenAI 호환 서버를 띄워 실제 `agent.py`·`server.py`를 거친
  확인: single · pipeline(LGTM) · chat, UI에서 세션 생성 → 실행 중 대화 조회 →
  Stop → Resume
- Ollama 서버(12b 모델, `num_ctx` 16384)로 2026-12-21에 확인한 것: writer 1회
  (9턴 34초, 도구 호출·검토 단계·토큰 수 기록 정상), 창을 넘긴 대화 1회(서버는 오류
  없이 15277토큰만 읽었고 초과 경고가 남음). `--think`와 큰 모델은 확인하지 않았다.
- OpenRouter로 돌린 기록은 2026-08-26(`stealth/ox-alpha`)이 마지막이다. 그 뒤 바뀐
  부분은 OpenRouter로 다시 확인하지 않았다.

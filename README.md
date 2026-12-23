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
  fileset.py          검색·색인이 함께 쓰는 파일 목록 (.gitignore, 링크는 따라가지
                      않음, 건너뛴 것 집계)
  search.py           search_files 본체 (결과 배분, 찾지 않은 범위 보고)
  scan.py             정규식 검사 (오래 걸릴 수 있는 패턴은 별도 프로세스로 돌려 끊음)
  codemap.py          언어별 개요 추출 (Python·Java·JS/TS·Vue/Svelte·SQL·MyBatis XML)
  codeindex.py        개요 색인 (저장소 밖 SQLite, 바뀐 파일만 다시 읽음)
  codetools.py        code_map · find_definition · find_references · ask_explorer
  explorer.py         explorer 에이전트 실행, 탐색 위임, 인용 위치 확인
  evidence.py         초안에서 근거에 없는 날짜 찾기 (--date-review)
  loop.py             agent loop (max turns, timeout, compaction, checkpoint/resume)
  pipeline.py         Planner → Implementer → Reviewer (역할별 모델/도구 스코프)
  worktree.py         git worktree 격리 + 자동 커밋/머지 (python -m harness.worktree)
  gitpath.py          git 실행 파일 찾기 (작업 폴더에 든 git.bat·git.exe는 쓰지 않음)
server.py / ui.html   로컬 Web UI (아래 Web UI 절)
selftest.py           오프라인 종합 셀프테스트 (네트워크 불필요)
```

## V2 기능

### Git Worktree 격리 ★
`--worktree <name>`: 저장소 형제 위치에 `<repo>-worktrees/<name>` 워크트리를 만들고
브랜치 `agent/<name>`에서 작업. 여러 lane이 같은 repo를 동시에 수정해도 충돌 없음.
`--on-complete commit` 성공 시 자동 커밋(`__pycache__` 등은 제외),
`--merge-after-success`면 메인 체크아웃으로 `--no-ff` 머지까지 수행(둘 다 `--worktree`가
있어야 한다). 커밋이 실패하면(훅 거부 등) 머지하지 않고, 커밋이나 머지가 안 되면 실행을
`finalize_failed`로 끝낸다(종료 코드 4). 작업은 워크트리와 브랜치에 그대로 남는다.
메인 체크아웃에 끝내지 않은 머지·리베이스가 있으면 건드리지 않는다.
수동 관리: `python -m harness.worktree add|list|remove|merge <repo> <name>`

### Checkpoint / Resume ★
모든 턴마다 `runs/<run-id>/checkpoint.json`에 messages·usage·변경 파일·테스트 출력·
elapsed 등을 원자적으로 기록. API 장애/타임아웃/Ctrl+C 후:

```powershell
python agent.py ... --resume runs\<run-id>\checkpoint.json
```

도구 실행 도중에 끊긴 체크포인트는 결과 없는 tool call이 남는데, 재개할 때
"중단됨" 결과를 채워 넣어 API가 거부하지 않게 한다.

재개한 실행은 체크포인트를 자기 run 폴더에 쓰고, 이어받은 파일도 같은 상태로 맞춘다.
max turns로 끝난 실행을 같은 `--max-turns`로 재개하면 그만큼의 턴을 새로 준다.
chat은 `--mode chat --resume`으로 이어 가고(`--task`는 다음 질문이 된다), pipeline은
재개할 수 없다. 다른 모드의 체크포인트를 주면 거부한다.

### Context 압축 ★
누적 컨텍스트가 `--compact-chars`(기본 240k ≈ 60k token)를 넘으면 오래된 턴을
모델 요약(GOAL/FILES/DECISIONS/FAILURES/TEST/NEXT)으로 치환하고 최근
`--keep-messages`개만 유지. 안전한 대화 경계에서만 절단(tool 고아 방지).
과제 원문은 요약하지 않고 그대로 두며(압축 기준의 절반을 넘을 만큼 길 때만 요약),
앞서 만든 요약은 다음 요약에 통째로 넘긴다. 요약에 쓴 토큰도 합계에 들어간다.
요약 요청이 오류로 끝나면 건너뛰고 다음 턴에 다시 시도한다. 모델이 빈 요약을 내면
(생각만 하다 답을 못 쓴 경우 등) 세 번까지 물어본 뒤, 그동안 부른 도구와 쓴 파일의
목록으로 대신하고 경고를 남긴다.

서버가 대화가 너무 길다고 거부하면(`context_length_exceeded` 등) 끝내지 않고 그 자리에서
압축해 다시 보내고, 그래도 길면 오래된 도구 결과를 줄여 한 번 더 보낸다. 그 뒤로는 더
일찍 압축한다. 크레딧·할당량 소진(`insufficient_quota` 등)은 기다려도 풀리지 않으므로
재시도하지 않는다.

### Model Router / Fallback ★
`--model A --fallback-models "B,C"`: A가 재시도 소진 후 죽으면 B, C 순서로 이어서
같은 대화를 계속한다. provider 하나가 죽어도 lane 전체가 죽지 않음.
실패한 모델은 5분 동안 순서의 맨 뒤로 밀려, 죽은 주 모델을 턴마다 다시
기다리지 않는다.

### Planner → Implementer → Reviewer
`--mode pipeline`. 각 역할은 독립 모델(`--planner-model` 등, 미지정 시 `--model`)과
도구 스코프(planner=read-only, implementer=전체, reviewer=read+test)로 실행.
Reviewer는 diff·테스트를 직접 확인하고 `VERDICT: LGTM|CHANGES_REQUIRED`를 남기며,
CHANGES_REQUIRED면 계획과 이슈 목록을 Implementer에게 되돌려 `--review-rounds`회 반복.
한 줄로 적은 판정 중 마지막 것을 따르고, 판정이 없으면 CHANGES_REQUIRED로 보고 답을
그대로 넘긴다.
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
- **도구 출력**: 결과 하나는 압축 기준의 1/4까지다. `read_file`은 들어가는 줄까지만
  보여 주고 다음에 읽을 위치를 알리며, 명령 출력은 가운데를 뺀다.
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
- `<function=name><parameter=path>…</parameter></function>`(Qwen3-Coder 등),
  `<invoke name="…">`, `[TOOL_CALLS]name[ARGS]{…}`, `<|python_tag|>{…}`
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

문서(`.md`·`.markdown`·`.txt`)를 `edit_file`로 고칠 때 바꿀 곳은 일부만 적고 새 글은
그 위의 제목부터(또는 그 아래 글까지) 다시 쓰면 같은 글이 두 번 남는다. 이런 고침은
적용하지 않고 이유를 알려 돌려보낸다.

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
- `--date-review` — [writer] 글 전체를 다시 보는 검토 대신, 근거(과제 글과 읽은
  파일)에 없는 날짜가 초안에 있을 때만 그 줄을 짚어 한 번 돌려보낸다. 모델은
  `edit_lines`로 그 줄만 고친다. 그런 날짜가 없으면 검토 없이 끝난다. 날짜는 모델을
  부르지 않고 글자로 견준다: `2026. 12. 21.`, `12. 21.`, `12월 21일`, `2026-12-21`
  꼴을 같은 날짜로 보고, 연도는 근거가 그 날짜를 늘 다른 연도로 적었을 때만 짚는다.
  근거에서는 `2026.12.21`, `26.12.21`, `12.21`, `Dec 21, 2026`, `21 December 2026`
  꼴도 날짜로 읽는다. 초안의 `12/21`처럼 연도 없이 빗금으로 적은 것은 분수와,
  `3.11.`처럼 연도·띄어쓰기·요일 없이 붙여 쓴 것은 절 번호·판 번호와 가릴 수 없어
  보지 않는다. 근거에 '어제'·'내일'·'모레'·'이번 주'·'다음 주' 같은 말이 있으면
  근거의 날짜에서 그 말이 가리킬 수 있는 날(내일이면 다음 날, 이번 주면 그 주의
  월~일)은 짚지 않는다. 그만큼 그 범위 안의 틀린 날짜는 잡지 못한다. 근거는 합해서
  20만 자까지 견주고, 끝까지 견주지 못한 파일이 있으면 돌려보낼 때 그 파일을
  알린다. 날짜가 근거에 있기만 하면 짚지 않으므로, 맞는 날짜를 다른 일에 붙인 것은
  잡지 못한다. `--patch-review`·`--review-checks`와 함께 쓰지 않는다.
- `--keep-draft` — [writer] 첫 검토 직전의 초안을 `<run 폴더>/draft/<상대 경로>`에
  복사한다. 이미 있는 복사본은 덮어쓰지 않는다. 모델에 보내는 요청은 바뀌지 않는다.
  `--resume`으로 새 run 폴더에서 이어 가면 앞 실행의 `draft/`를 가져온다.

writer용 옵션을 다른 에이전트나 `--mode pipeline|chat`에 주면 실행 전에 오류로
끝난다. 켠 옵션은 `final.json`의 `options`에 남는다.

```powershell
python agent.py --workdir D:\docs\weekly --agent writer `
  --provider ollama --model gemma3:12b --num-ctx 16384 `
  --guide style-short.md --short-summary --date-review `
  --keep-draft --task-file task.md
```

### 코드 탐색 (`--agent explorer`, `--explore`)
큰 저장소에서 볼 곳을 찾는 기능이다. 표준 라이브러리만 쓰고 언어 서버·tree-sitter·
ripgrep·ctags는 쓰지 않는다. 그래서 정의와 참조는 **이름으로 맞춘 결과**이고 타입을
해석한 결과가 아니다. 도구 출력에도 그렇게 적혀 나간다.

```powershell
# 읽기 전용 탐색 에이전트: 결론과 path:line 근거로 답한다
python agent.py --workdir D:\work\big-repo --agent explorer `
  --provider ollama --model gemma3:12b --num-ctx 16384 `
  --task "주문 저장은 어디서 하고 누가 부르나?"

# 다른 에이전트에 탐색 도구를 주거나(tools), 탐색을 맡기게 하거나(delegate), 둘 다(both)
python agent.py --workdir D:\work\big-repo --explore both `
  --provider ollama --model gemma3:12b --num-ctx 16384 --task-file task.md
```

**파일 내용은 설정한 모델 공급자에게 그대로 전송된다.** 사내 코드를 탐색할 때는
로컬 공급자(`--provider ollama`, 사내 주소를 준 `--provider custom`)를 써야 한다.
색인은 이 PC에만 저장되고 어디로도 보내지 않는다.

| 도구 | 하는 일 | 호출 예 |
|---|---|---|
| `code_map` | 폴더나 파일의 개요. `depth` 1은 폴더별 파일·정의 수, 2는 파일별 타입과 최상위 함수, 3은 메서드까지. 안 주면 결과 한도에 들어가는 가장 깊은 단계를 고른다. `query`를 주면 이름이나 경로에 그 단어가 있는 것만 보여 준다. 파일을 주면 `줄 종류 이름` 목록 | `code_map(path="src/shop", depth=2)` |
| `find_definition` | 이름이 정의된 곳을 `path:line`, 종류, 소속, 첫 줄로 보여 준다. `OrderStore.save`처럼 소속을 붙일 수 있다. 같은 이름이 여럿이면 전부 보여 준다 | `find_definition(name="OrderStore.save")` |
| `find_references` | 이름이 쓰인 줄을 파일별, 감싼 함수별로 묶어 보여 준다. 주석과 문자열 안은 세지 않는다 | `find_references(name="save", path="src/shop")` |
| `ask_explorer` | 질문 하나를 탐색 에이전트에 맡기고 답만 받는다 | `ask_explorer(question="save를 부르는 곳은?")` |
| `search_files` 추가 파라미터 | `fixed`(정규식이 아닌 글자 그대로), `files_only`(파일별 건수만), `context`(앞뒤 줄 수, 0~5) | `search_files(pattern="total(", fixed=true, context=1)` |

`code_map`·`find_definition`·`find_references`는 `explorer` 에이전트와
`--explore tools|both`에, `ask_explorer`는 `--explore delegate|both`에 보인다.
`search_files` 추가 파라미터는 그중 어느 쪽이든 켜진 실행에 보인다. 그 밖의
실행에서 모델에 보내는 도구 정의는 전과 같다. 정의·참조 도구는 `path`·`repo`를
주지 않으면 작업 폴더와 붙인 저장소 전부에서 찾는다.

- **개요를 뽑는 파일**: Python(`ast`. 문법 오류로 읽히지 않으면 `def`/`class` 줄로
  대신하고 결과에 그렇게 표시), Java, JavaScript·TypeScript(JSX·TSX 포함),
  Vue·Svelte의 `<script>` 블록, SQL의 `CREATE` 대상, MyBatis mapper XML(namespace와
  select·insert·update·delete·sql·resultMap의 id). 그 밖의 파일은 개요가 없으므로
  `search_files`로 찾는다. 언어를 더하려면 `codemap.py`에 `@language(...)` 함수
  하나를 등록한다.
- **연결(이름 기준)**: 인터페이스·클래스 → 구현하거나 상속한 타입, Java 인터페이스 메서드 ↔ 그 인터페이스를 `implements`한
  클래스의 같은 이름·같은 인자 수 메서드, 부모 클래스의 같은 메서드, MyBatis mapper
  인터페이스 메서드 ↔ namespace와 id가 같은 XML 문. 결과에 `(matched by name)`이
  붙는다.
- **참조의 범위**: 같은 이름이면 다른 클래스의 것도 함께 나온다. 정의와 같은 언어
  계열(Java+XML / JS·TS·Vue·Svelte / Python / SQL)의 파일만 보고, 다른 계열에 같은
  이름이 있으면 파일 수만 알려 준다. 문자열·템플릿·설정 파일 안의 사용은 나오지
  않는다.
- **결과 크기**: `--num-ctx`가 있으면 도구 결과 한 번이 차지할 수 있는 몫(16384면
  약 2600토큰)에 맞춰 줄이고, 줄인 것은 무엇을 뺐는지 적는다.

**색인.** 저장소(작업 폴더, 붙인 저장소)마다 SQLite 파일 하나를 만든다. 위치는
`--index-dir` → 환경 변수 `HARNESS_INDEX_DIR` → 기본값(Windows
`%LOCALAPPDATA%\coding-harness\index`, 그 밖에는 `$XDG_CACHE_HOME` 또는 `~/.cache`
아래 `coding-harness/index`) 순으로 정한다. 탐색하는 저장소 안에는 아무것도 쓰지
않는다. 색인 폴더가 탐색 대상 안에 놓이게 되면 파일로 남기지 않고 메모리에만 둔다.
경로·크기·수정 시각이 같은 파일은 다시 읽지 않고, 달라진 파일은 내용 해시가
바뀐 경우에만 개요를 다시 뽑는다. 도구 호출 한 번이 색인에 쓰는 시간은 60초까지다.
넘으면 그때까지의 색인으로 답하면서 덜 읽은 파일 수를 알리고, 다음 호출이 이어서
읽는다. 다른 실행이 같은 색인을 쓰는 중이면 있는 그대로 쓰고 그렇게 알린다.
작업 폴더 안에 다른 저장소가 들어 있으면(서브모듈 등) 본 저장소의 파일을 먼저
읽고, 안쪽 저장소는 호출마다 5초까지만 이어서 읽는다. `path`로 그 저장소를 직접
가리키면 그쪽부터 읽는다. `search_files`도 같은 순서로 찾고, 안쪽 저장소를 다 보지
못했으면 몇 개 중 몇 개를 봤는지 적는다. 결과가 많으면 본 저장소의 소스부터 보이고
안쪽 저장소는 파일 수만 한 줄로 알린다.
깨졌거나 판이 다른 색인 파일은 지우고 다시 만든다. 1 MB를 넘는 파일, 바이너리,
한 줄이 5000자를 넘는 생성·압축 코드는 개요를 뽑지 않고 건너뛴 것으로 센다.
다른 프로그램이 잡고 있어 열지 못한 파일은 다음 갱신 때 다시 읽는다. 이름을
유니코드로 풀 수 없는 파일은 색인에 넣지 않고 몇 개인지만 알린다. 줄 번호는
`read_file`이 보여 주는 것과 같다(폼 피드 같은 글자도 줄바꿈으로 센다).

**explorer 에이전트.** 도구는 `read_file`·`list_files`·`search_files`와 위 탐색 도구
셋뿐이라 파일을 바꾸거나 명령을 실행하지 못한다. 답은 결론, `path:line` 근거, 확인
못 한 것 순서로 쓰게 한다. 답에 적힌 `path:line`은 실제로 있는지 확인해서, 없는
파일이나 줄 수를 넘는 위치에는 `[NOT FOUND: ...]`를 붙이고 끝에 확인 결과 한 줄을
단다(위치가 있는지만 본다. 그 줄이 주장을 뒷받침하는지는 보지 않는다).
`a.py:3에서`처럼 뒤에 말이 붙은 것도 위치로 읽는다. 폴더 없이 이름만 적은 것은
그런 확장자의 파일이 저장소에 하나도 없으면(`cache.internal:6379`) 위치로 세지
않는다. 시작할 때 언어별 파일 수, 많이 쓰는 라이브러리, 주요 폴더를 짧게 알려
준다. 이것을 만드는 시간(색인이 없으면 색인을 만드는 시간까지)은 `--timeout`에
들어가고, 그 4분의 1까지만 쓴다. 라이브러리는
Java·Python·JS/TS 파일의 import에서 센다(표준 라이브러리와 저장소 자신의 패키지는
뺀다). 이것이 없으면 작은 모델은 익숙한 프레임워크라고 짐작하고 거기에만 있는
이름을 찾는다. 다음과 같은 답은 이유를 붙여 돌려보낸다(합해서 3번까지):

- 도구를 한 번도 쓰지 않은 답, 없는 위치를 댄 답
- 위치가 하나도 없는 답(한 번만)
- 확인 못 한 것(`UNCONFIRMED:` 줄)이 남았는데 턴이 4번 이상 남은 답(한 번만)
- "모두", "every"처럼 빠짐없이 찾으라는 질문에 서로 다른 검색을 3번도 하지 않고
  턴이 4번 이상 남은 답(한 번만)
- 더 찾아보라고 돌려보냈는데 도구를 부르지 않고 다시 낸 답(한 번만). 하지 않은
  검색을 했다고 적는 일이 있다

더 찾아보라고 돌려보낸 뒤 새 답 없이 끝나면(같은 호출 되풀이, 시간·턴 초과, 빈 답,
모델 쪽 오류) 먼저 낸 답을 쓰고 그렇게 됐다고 적는다. 이 동작은 셀프테스트로만
확인했다.

끝까지 코드를 보지 않으면 성공으로 치지 않고 `ungrounded`로 끝난다. 마지막 턴이거나
남은 시간이 `--timeout`의 20% 아래면(맡긴 탐색은 토큰 한도를 넘겼을 때도) 도구를
거두고 지금까지 본 것으로 답하라고 알린다.

**탐색 위임(`--explore delegate|both`).** `ask_explorer`를 부르면 같은 공급자·
모델로 explorer가 별도 대화에서 돌고, 답만 도구 결과로 돌아온다. 탐색 중에 읽은
파일 내용은 부른 쪽 대화에 들어가지 않는다. 한 번에 하나, 한 단계만이다(explorer는
다시 위임할 수 없다). 한도는 `--explorer-turns`(기본 12)와 `--explorer-tokens`
(기본 120000)이고, 부른 쪽의 남은 `--timeout`을 넘지 않는다(30초도 안 남았으면
시작하지 않는다). Ctrl+C는 둘 다 멈춘다. 쓴 토큰은 실행 합계에 더해지고, 대화와
이벤트는 `<run 폴더>/explorer-01/` 식의 폴더에 `transcript.json`·`events.jsonl`·
`final.json`으로 남는다.

**보지 않고 낸 답은 받지 않는다.** 글로 끝나는 에이전트(planner·reviewer)에
`--explore`를 주면, 도구를 한 번도 부르지 않고 낸 답을 이유와 함께 돌려보낸다(3번
까지). 작은 모델은 저장소를 보지 않고 있지도 않은 파일로 계획을 세우는 일이 있다.
끝까지 보지 않으면 상태가 `ungrounded`가 되고 성공으로 치지 않는다. 탐색 도구를
준 실행은 explorer처럼 저장소의 언어·라이브러리·주요 폴더를 짧게 알려 주고
시작한다.

`--explore`는 `--mode single`에서만 쓴다. `--mode pipeline|chat`, 도구가 없는
`chat` 에이전트, `explorer` 에이전트에 `delegate`를 주면 실행 전에 오류로 끝난다.
Web UI에서는 `explorer` 에이전트만 고를 수 있고 `--explore`는 CLI에서만 준다.

#### 정확도와 속도 (2026-12-22 측정)
정답은 Python은 `ast`·`tokenize`, Java는 JDK 컴파일러의 구문 분석기, TypeScript는
TypeScript 컴파일러로 구해 이름과 줄 번호까지 맞춰 보았다. 비공개 저장소는 읽기만
했다.

| 대상 | 정의 | 참조 |
|---|---|---|
| Python: 이 저장소 25개 파일 | 클래스·함수·메서드 588개, 누락 0·오검출 0 (`def`/`class` 줄로 대신하는 경로를 강제해도 같음) | 이름 30개·177줄, 누락 0·오검출 0 |
| Java: 비공개 서버 저장소 두 곳 922개 파일 | 타입·메서드·생성자·필드·record 구성 요소 8677개, 누락 0·오검출 0 (메서드 안의 익명·로컬 클래스 멤버는 빼고 셈. 아래 한계) | 이름 800개·72346줄, 누락 0·오검출 0 |
| TypeScript·Svelte: 비공개 프런트 144개 파일 | 함수·클래스·인터페이스와 그 멤버·타입·enum·최상위 변수 1951개. 누락은 따옴표로 쓴 인터페이스 속성(`'data-x'`) 11개와 `declare` 블록 이름 2개 | 이름 400개·8490줄, 누락 0. 더 나온 89줄은 `type`·`undefined`·`catch`를 이름으로 찾았을 때의 것 |

표의 TypeScript 수치는 2026-12-22의 코드로 잰 것이다. 그 뒤 세미콜론을 쓰지 않는
JavaScript·TypeScript에서 문자열·정규식·템플릿으로 끝난 줄 다음의 선언을 놓치거나
앞 선언의 이름으로 올리던 것을 고쳤고(2026-12-23), 표의 저장소로는 다시 재지
않았다. 대신 공개 npm 패키지의 `.js` 1215개로 고치기 전과 후의 결과를 견주었다.
세미콜론을 쓰는 파일 582개(`;`로 끝나는 줄이 25% 이상)와 섞어 쓰는 57개는 결과가
같았다. 쓰지 않는 576개(2% 미만) 중 135개에서 정의 389개가 새로 나오고 76개가
빠졌다. 빠진 것 중 72개는 같은 줄의 같은 이름이 종류나 소속만 바뀌어 다시 나온
것이고, 4개는 함수 안에서 문자열·정규식을 넣은 변수의 이름을 다음 줄 함수의
이름으로 잘못 올리던 것이다. 앞뒤 결과끼리 견준 것이고, 세미콜론 없는 코드를
컴파일러의 정답과 맞춰 보지는 않았다.

텍스트 검색은 같은 저장소 세 곳에서 정규식 7개로 `git grep -P`와 파일별 건수를 맞춰
보았고 모두 같았다.

Java 연결은 같은 저장소에서 인터페이스 → 구현 21건 중 21건, mapper 메서드 ↔ XML 문
56건 중 56건(양쪽 방향)을 찾았다. Vue 파일과 SQL은 실제 저장소로 재지 않았고
셀프테스트의 작은 예로만 확인했다.

| 대상 | 처음 색인 | 변경 없을 때 갱신 |
|---|---|---|
| Python 25개 파일 | 0.4초 | 0.04초 |
| TypeScript·Svelte 49개 파일 | 0.25초 | 0.05초 |
| 여러 언어가 섞인 2336개 파일 | 10초 (파일을 하나씩 읽던 때 맨 처음 잰 값은 40초) | 0.6~0.8초 |
| 합성 트리 20000개 파일(정의 약 22만 개) | 14~24초 | 1.3초 (루트 `code_map` 호출 전체) |

합성 트리에서 메모리는 최대 약 206 MB, 색인 파일은 31.5 MB였다. 처음 읽는 파일은
백신 검사 때문에 하나에 9 ms쯤 걸려서(두 번째부터는 0.04 ms) 검색과 색인이 파일을
8개씩 미리 읽는다. 그러면 하나에 3 ms쯤이다. 색인이 있는 상태에서 하위 폴더
`code_map`과 `find_definition`은 0.1초 안쪽, 6667개 파일에 나오는 이름의
`find_references`는 2~4초였다. 문서·JSON·PDF가 많이 섞인 32265개 파일의 저장소를
루트에서 `search_files`로 찾는 데는 13~20초였다. 다른 작업이 돌고 있는 PC에서 잰
값이다.

**실제 모델(2026-12-22).** 비공개 Java 서버 저장소에 대한 질문 10개를 12B 모델
(Ollama, `num_ctx` 16384, thinking 끔)에 한 번씩 물었다. 비교 대상은 같은 검사 루프에
`read_file`·`list_files`·`search_files`만 준 것이다.

| | 탐색 도구 있음 | 기본 도구만 |
|---|---|---|
| 답에 있어야 할 항목 | 16/23 | 16/23 |
| 다 맞춘 질문 | 6/10 | 6/10 |
| 턴 | 31 | 50 |
| 프롬프트 토큰 | 116,248 | 180,092 |
| 시간 | 157초 | 185초 |

정확도는 같았고 턴과 토큰이 줄었다. 질문이 10개이고 한 번씩만 물어서 작은 차이는
말할 수 없다. 답을 돌려보내는 검사가 없던 때에는 첫 질문에서 두 방식 모두 코드를
보지 않고 없는 클래스를 지어냈다.

**답을 돌려보내는 이유를 늘린 뒤(2026-12-23, 같은 모델).** 라이브러리를 알려 주고,
한 가지로만 찾았거나 남겨 둔 것이 있거나 찾지 않고 다시 낸 답을 돌려보내게 한 것을
그 전과 견주었다. 한 번씩만 물었다.

| | 고치기 전 | 고친 뒤 |
|---|---|---|
| 처음 쓰는 프런트 저장소 두 곳의 새 질문 8개: 항목 / 다 맞춘 질문 / 시간 | 11/13 · 6 · 225초 | 11/13 · 6 · 219초 |
| 고치는 데 쓴 질문 12개(참고): 항목 / 다 맞춘 질문 / 시간 | 23/35 · 5 · 573초 | 28/35 · 9 · 419초 |

새 질문에서는 차이가 없었다. 뒤쪽 차이는 그 질문을 보고 고친 것이라 일반적인 효과로
볼 수 없고, 5개는 모델이 저장소의 프레임워크를 잘못 짐작하던 질문 2개에서 나왔다.

**다른 에이전트에 준 탐색(2026-12-23, 같은 모델).** planner에게 변경 계획 4건을
세우게 하고, 꼭 짚어야 할 파일 15개 중 몇 개를 짚는지 세었다.

| | 그대로 | `--explore tools` | `--explore delegate` |
|---|---|---|---|
| 짚은 파일 | 6/15 | 7/15 | 9/15 |
| 시간 합 | 139초 | 156초 | 181초 |

12B 모델은 4건 중 한 번만 탐색을 맡겼고, 그 과제는 세 방식 모두 다 짚었다. 그래서
이 차이를 맡긴 덕이라고 할 수 없다. 보지 않고 낸 계획을 돌려보내는 검사는 8건 중
3건에서 걸렸다. 더 큰 모델에서는 재지 않았다.

#### 한계
- 타입을 해석하지 않는다. 오버로드, 상속으로 물려받은 메서드, import 별칭, 같은
  이름의 다른 것을 구별하지 못한다. 중요한 것은 그 줄을 읽어 확인해야 한다.
- 메서드 본문 안의 익명 클래스·로컬 클래스의 멤버(Java), 함수 안에서 객체에 붙이는
  핸들러(`obj.onDone = () => ...`)는 정의로 올리지 않는다. 참조로는 나온다.
- 문자열 안에서만 쓰인 이름(리플렉션, f-string 안의 식, SQL 문자열, 설정 파일)은
  참조에 나오지 않는다.
- 색인 한도는 저장소당 200000개 파일이다. 20000개까지만 재 보았다.
- 작은 모델에서는 도구가 있어도 답이 맞는다는 보장이 없다(아래 측정). 위치 확인은
  그 위치가 있는지만 본다.

### Command permission policy
셸 명령을 패턴 분류해 세 등급으로 처리:
- **deny**: format/diskpart/shutdown/registry/service·user 조작, mkfs·`dd of=/dev/…`·reboot,
  workdir 밖 경로(절대 경로, `..`, `~`, `%USERPROFILE%`·`$HOME` 같은 경로 변수) 대상
  파괴 명령·리다이렉션과, 밖으로 쓰는 복사·이동·쓰기 명령(cp, move, tee, mkdir 등)
- **approval-required**: `git reset --hard`, push/rebase/clean, 패키지 install,
  `mvn deploy`, 원격 스크립트 실행, sudo, workdir 내 파괴 명령(`find -delete`,
  `rsync --delete` 포함)
- **allow**: 나머지 (pytest, godot --headless, mvn clean install …)

git은 `-C`, `-c`, `--no-pager` 같은 앞 옵션을 떼고 판정한다. 목록만 보는
`git branch`·`git tag`는 승인이 필요 없다. 테스트 실행기·grep·커밋 메시지의 따옴표 안
글자는 명령으로 보지 않는다(`pytest -k "rm or add"`).

`--allow-command "npm ci"`(여러 번 가능, 서버에도 있음)는 그 명령과 뒤에 인자가 더 붙은
것을 미리 승인한다. `&&`나 `|`로 다른 명령을 이은 줄은 빼고, deny는 풀리지 않는다.
허용은 실행하는 사람만 정할 수 있고 프로젝트 파일로는 정할 수 없다.

승인 모드: `--policy interactive`(콘솔 y/N)/`yolo`/`deny`. 지정하지 않으면
콘솔이 붙어 있을 때 interactive, 아니면 deny.
거부·미승인 시 모델에게 ERROR를 피드백해 다른 접근을 유도.

명령의 출력은 모델로 가므로, 이름이 `KEY`·`TOKEN`·`SECRET`·`PASSWORD` 등으로 끝나거나
값이 비밀번호가 든 주소인 환경 변수는 명령에 넘기지 않는다(시작할 때 뺀 이름을 알린다).
이름과 값의 모양만 보므로 다 걸러 내지는 못한다. 빌드에 필요한 것은
`HARNESS_PASS_ENV=NPM_TOKEN,...`으로 하네스를 띄울 때 정한다.

### Project profile
워크디렉터의 `.project-agent.toml`:
```toml
test_commands = ["godot --headless --path . -s res://tests/all.gd"]
rules_files = ["AGENTS.md", "GAME_DESIGN.md"]
env = { GODOT_BIN = "godot" }
enforce_tests = true   # task_complete 시 test_commands 통과 강제
fallback_encodings = ["cp949"]   # UTF-8이 아닌 파일을 읽을 때 시도할 인코딩(기본값)
```
규칙 파일은 시스템 프롬프트에 주입되고(프로젝트 폴더 밖의 파일은 읽지 않는다),
테스트 게이트는 완료 선언을 가로채
실패 출력을 모델에 되돌려 "통과 전 완료"를 원천 차단한다. (`--no-test-gate` 해제)
실패한 명령의 출력은 끝부분을 남긴다. `deny`에서 거부될 명령이 `test_commands`에 있으면
끝까지 통과할 수 없으므로 시작하지 않고 알린다(`--allow-command`로 허용). Windows에서는
여러 줄짜리 항목도 거부한다.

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
- **Windows에서 여러 줄로 된 명령은 실행하지 않는다.** cmd.exe는 첫 줄만 돌리고 성공으로
  끝내므로, `&&`로 잇거나 스크립트 파일로 만들라고 답한다.
- **`read_file`은 알린 범위를 실제로 보여 준 범위에 맞춘다.** 한도를 넘으면 들어가는
  줄까지만 보여 주고 다음 `offset`을 알린다. 명령 출력은 앞 1/4과 뒤 3/4을 남긴다.
- **모르는 내용을 덮어쓰지 않는다.** `write_file`은 이미 있는 파일을 이 대화에서 읽지
  않았거나, 일부만 읽었거나, 읽은 뒤에 다른 것이 고쳤으면 거부한다. `edit_lines`도 읽은
  뒤 바뀐 파일은 거부한다. 있는 코드 파일을 고치면서 `// ... 나머지 코드 ...` 같은 줄을
  새로 넣는 것도 거부한다(문서 파일은 보지 않는다).
- **`git_diff`는 git이 아직 추적하지 않는 새 파일의 이름도 알린다.**
- 같은 호출이 같은 결과로 3번 이어지고 작업 폴더도 그대로면 `tool_loop_stalled`로
  멈춘다. 호출 2~4개를 번갈아 되풀이하는 것도 같게 본다. 두 번째에 한 번 경고하고,
  호출마다 파일이 바뀌면 멈추지 않는다.
- **길이 한도에서 잘린 답은 완성된 답으로 보지 않는다.** 다시 쓰게 하고(두 번까지), 그래도
  잘리면 끝에 잘렸다고 적는다. 인자가 잘린 도구 호출은 실행하지 않는다.
- 파일을 쓰거나 명령을 돌린 뒤 `task_complete` 없이 글로만 끝났다고 세 번 답하면, 완료
  검사를 거쳐 완료로 끝낸다.
- **`list_files`·`search_files`의 `glob`은 `/`가 있으면 경로에 맞춘다.** `**/`는 폴더
  몇 단계든(없어도) 맞는다. `list_files`는 맞는 것이 없으면 그 폴더에 어떤 파일이
  있는지 알려 준다.
- **`search_files`는 찾지 않은 범위를 함께 알린다.** 결과 줄은 전과 같은
  `path:line: text`이고, 그 뒤에 건너뛴 것(1 MB 초과, 바이너리, `.gitignore`에 걸린
  파일 수, 기본 제외 폴더)과 중간에 멈춘 이유가 붙는다. `.gitignore`는 하위 폴더의
  것과 `!` 예외까지 따르며, git이 없으면 같은 규칙을 직접 계산한다. 무시된 파일이나
  기본 제외 폴더도 `path`로 직접 가리키면 찾는다. 결과가 150줄을
  넘으면 앞에서부터 자르지 않고 맞은 파일들에 나눠 보여 준 뒤 파일별(많으면
  폴더별) 건수를 붙인다. 파일 하나를 `path`로 줄 수 있다. 검색 한 번은 20초까지이고,
  소스 파일부터(작업 폴더의 것 다음에 그 안에 든 다른 저장소의 것) 찾는다.
  다 찾지 못했으면 없다고 하지 않고 끝나지 않았다고 알린다.
  끝나지 않을 수 있는 정규식은 별도 프로세스에서 돌리다가 시간이 되면 끊고 어느
  파일에서 멈췄는지 알린다. 폴더 링크(심볼릭 링크, Windows 정션)는 따라가지 않는다.
  결과 경로는 검색한 저장소의 루트 기준이다.
- **`code_map`·`find_definition`·`find_references`·`ask_explorer`도 고르는 도구다.**
  `explorer` 에이전트와 `--explore`를 준 실행에만 보인다(위 코드 탐색 절).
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
| `--date-review` | - | [writer] 근거에 없는 날짜가 있을 때만 그 줄을 돌려보내는 검토 |
| `--keep-draft` | - | [writer] 첫 초안을 `<run 폴더>/draft/`에 보관 |
| `--explore tools\|delegate\|both` | - | [single] 탐색 도구를 주거나, 탐색을 explorer에 맡기게 하거나, 둘 다 |
| `--index-dir` | 사용자 캐시 폴더 | 코드 색인을 두는 폴더 (환경 변수 `HARNESS_INDEX_DIR`도 가능) |
| `--explorer-turns` / `--explorer-tokens` | 12 / 120000 | [`--explore delegate`] 맡긴 탐색 한 번의 턴·토큰 한도 |
| `--no-text-tool-calls` | - | 답변 글에 적힌 도구 호출을 읽지 않음 |
| `--cmd-timeout` | 120 | run_command 기본 시간 제한 초 (최대 600) |
| `--variant low/high/max` | - | reasoning.effort 힌트 |
| `--policy` | auto | interactive(콘솔)/yolo/deny |
| `--allow-command` | - | 미리 승인할 명령 (여러 번 가능) |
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
- 명령이 뒤에 남긴 백그라운드 프로세스는 Windows에서 정리되지 않을 수 있고, 명령 출력은
  자르기 전에 메모리에 모두 올라온다.
- `--timeout`은 모델 응답을 기다리는 동안에는 재지 않는다. 응답 하나의 한도는
  `--request-timeout`과 `--retries`가 정한다.

### Web UI (Session 중심, stdlib 전용)

CLI를 대체하지 않는 얇은 운영 GUI. 의존성 추가 없음.

```powershell
python server.py --port 8765 --allow-root D:\game --allow-root D:\work
# 출력된 URL(랜덤 토큰 포함)을 브라우저로 열기. 토큰 없는 주소로는 아무것도 할 수 없다

# 사내·로컬 모델로 띄우기 (모델 주소는 서버를 띄울 때만 정할 수 있다)
python server.py --allow-root D:\work --provider ollama `
  --base-url http://localhost:11434 --num-ctx 16384 --default-model gemma3:12b
```

`--runs-dir`로 실행 기록 위치를 바꿀 수 있다(기본: 스크립트 옆 `runs/`).
`--num-ctx`, `--workspace`, `--allow-command`도 서버를 띄울 때 정하며 모든 세션에
적용된다.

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
  원자적으로 소비해 대화에 `[USER INSTRUCTION]`으로 주입한다. 마지막 턴이 도는 동안
  보낸 지시가 있으면 끝내지 않고 이어서 처리한다(턴 한도에 닿은 경우는 제외)
- Controls: Stop(graceful→force) / Resume(checkpoint) / Retry(fresh) /
  Copy result. 강제로 멈췄거나 죽은 세션도 체크포인트가 있으면 Resume이 나온다.
  실행 중이거나 이미 이어서 돌고 있는 세션, 사용 중인 워크트리에는 새로 시작하지 않는다
- 시작하지 못한 세션도 목록에 FAILED로 남고 콘솔의 마지막 줄이 이유로 보인다
- chat 세션은 처음 준 질문에만 답한다(추가 지시·Resume 없음). 이어 가려면 CLI를 쓴다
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
+ CORS 차단 + allow-root/model/policy/mode 서버 측 검증. 토큰은 서버가 출력한 주소에만
있고 페이지에는 들어 있지 않다(브라우저는 그 탭에만 보관한다). `--allowed-models`는
fallback과 pipeline 역할별 모델에도 적용된다. 웹 API에는 임의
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
폴더에만 쓰기) · `explorer`(읽기 전용 코드 탐색, 근거를 `path:line`으로) ·
`chat`(도구 없음).
`--agent <name>` / `--mode pipeline|single|chat`으로 선택.

도구를 `optional=True`로 등록하면 `allowed_tools`에 이름을 적은 스펙에만 보인다.
완료 정책에 `tools_now(tool_ctx, allowed)`를 두면 턴마다 보여 줄 도구를 바꿀 수
있다(`--patch-review`가 검토 전후로 도구를 바꾸는 방법). 실행 옵션은
`spec_with_options(spec, ...)`가 스펙 사본을 만들어 적용하고, 등록된 스펙은 그대로
둔다.

## 검증 상태 (2026-12-23)

- `python selftest.py` — **182/182 통과**
  (Windows: Python 3.10 · 3.11 · 3.14, Linux(WSL Ubuntu): Python 3.14)
- 안전장치와 실행 루프(명령 정책, 덮어쓰기 거부, 읽은 범위, 완료 검사, 길이 초과·잘린
  답·빈 요약 처리, 반복 감지, 이어하기, 워크트리 마감, 웹 서버)는 셀프테스트와 각본대로
  답하는 로컬 서버로만 확인했다. 실제 모델에서 이런 일이 얼마나 자주 생기고 고친 것이
  성공률을 얼마나 올리는지는 재지 않았다.
- 코드 탐색은 셀프테스트의 작은 합성 예와 각본대로 답하는 로컬 서버로 확인했다:
  검색 범위 보고, 언어별 개요, 색인 갱신·손상 복구·동시 사용, 정의·참조·연결,
  explorer 실행과 인용 위치 확인, 위임(답만 돌아옴, 한 단계, 합계에 더해지는
  사용량, 시간 초과, 실행 중 중단). 폴더 링크는 Windows에서는 정션, Linux에서는
  심볼릭 링크로 확인했다. 정확도와 속도는 위 코드 탐색 절의 수치가 전부다.
  실제 모델로는 12B 하나로 `--agent explorer`와, planner에 준 `--explore
  tools`·`delegate`를 돌려 보았다(위 코드 탐색 절). 다른 에이전트에 준 것과
  `both`는 돌리지 않았다.
- 옵션을 모두 끈 요청이 옵션이 없던 코드와 같은지: 요청을 기록하는 로컬 서버로
  coding · implementer · planner · reviewer · chat · pipeline · writer(workspace
  지침 있음/없음, 압축이 일어나는 경우)를 양쪽 코드로 돌려 요청 본문이 모두 같음을
  확인했다. `--keep-draft`만 켠 writer도 같다. 그 뒤(2026-12-23) 일부러 바꾼 것은 두
  가지다. 파일을 쓴 뒤 글로만 답했을 때의 안내 문구, 그리고 reviewer에게 주는 과제에
  더한 쓴 파일 목록이다.
- writer 옵션(`--short-summary` · `--guide` · `--patch-review` · `--review-checks` ·
  `--keep-draft`)은 각본대로 답하는 로컬 서버로 확인한 뒤, 12B 모델(Ollama,
  `num_ctx` 16384)로 업무 문서 9건을 2번씩 써서 옵션 없는 writer와 견주었다. 옵션을
  모두 켜면 글쓰기 시간(가운데값)이 48.0초에서 20.9초로, 입력 토큰이 평균 38,581에서
  15,543으로 줄었다. 자동 평가자가 매긴 글 점수는 비슷했다(5점 만점에 3.91과 3.93).
  writer가 낸 글의 틀린 사실은 18건 합계 5개에서 9개로 늘었다. 9개는 모두 초안에서
  생겼고, 줄 단위 검토와 사실 항목은 새로 틀리게 한 것도 바로잡은 것도 없었다. 뒤에
  말투를 다듬는 별도 단계까지 거친 글에서는 틀린 사실이 8개와 12개, 빠진 사실과
  덧붙인 내용이 9개와 2개였다. 건수가 적어 우연인지 가릴 수 없고, 옵션을 하나씩 켠
  비교는 하지 않아 어느 옵션 때문인지는 모른다.
- 2026-12-23에 새 근거 8개로 세 가지를 견주었다(같은 모델, 2번씩, 방식마다 16건).
  어느 방식의 글인지 가리고 평가자 둘이 따로 보아 둘 다 짚은 줄만 셌다.

  | 켠 옵션 | 틀린 사실 | 덧붙임 | 빠짐 | 잘못 없는 글 | 평균 시간 |
  |---|---|---|---|---|---|
  | 없음 | 6 | 3 | 1 | 9건 | 61.2초 |
  | `--short-summary --guide`(첫 판) `--patch-review --review-checks facts` | 7 | 0 | 1 | 10건 | 25.0초 |
  | `--short-summary --guide`(고친 판) `--date-review` | 1 | 0 | 2 | 14건 | 19.6초 |

  차이는 대부분 고친 지침에서 나왔다. 뜻이 바뀌는 줄임, 근거에 없는 연도와 요일,
  끝나지 않은 일을 끝났다고 쓰는 것을 막는 규칙을 더한 것이다(지침 파일은 이
  저장소에 없다). `--date-review`가 글을 고친 것은 16건 중 1건이다. 근거와 고친
  지침을 같은 사람이 만들었고, 평가는 모델이 했으며 사람이 보지 않았다.
- 글 전체를 근거와 다시 대조하게 하는 검토는 12B 모델에서 효과를 보지 못했다. 이미
  쓴 초안 36개로 따로 해 보니 확실히 틀린 10줄 중 2줄만 고쳤고, 둘 다 근거에 없는
  날짜였다. 그래서 그것만 모델 없이 찾는 `--date-review`를 만들었다.
- 각본대로 답하는 로컬 OpenAI 호환 서버를 띄워 실제 `agent.py`·`server.py`를 거친
  확인: single · pipeline(LGTM) · chat, UI에서 세션 생성 → 실행 중 대화 조회 →
  Stop → Resume
- Ollama 서버(12b 모델, `num_ctx` 16384)로 2026-12-21에 확인한 것: writer 1회
  (9턴 34초, 도구 호출·검토 단계·토큰 수 기록 정상), 창을 넘긴 대화 1회(서버는 오류
  없이 15277토큰만 읽었고 초과 경고가 남음). `--think`와 큰 모델은 확인하지 않았다.
- OpenRouter로 돌린 기록은 2026-08-26(`stealth/ox-alpha`)이 마지막이다. 그 뒤 바뀐
  부분은 OpenRouter로 다시 확인하지 않았다.

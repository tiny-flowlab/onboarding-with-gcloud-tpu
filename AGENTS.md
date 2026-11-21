# onboarding-with-gcloud-tpu — Antigravity 에이전트 운영 규칙

Google TPU Builder 프로그램 및 Cloud TPU(TorchTPU 중심) 온보딩·실험을 안전하게 수행하기 위한 워크스페이스 상시 규칙이다.

## 1. 언어 및 소통 원칙 (최우선)
- 사용자에게 보내는 모든 설명, 진행 상황 보고, 백그라운드 대기 후 짧은 한 줄 알림까지 **반드시 한국어**로 작성한다. 영어 로그가 길게 이어진 직후에도 첫 문장이 한국어인지 확인하고 보낸다.
- 인프라도어와 클라우드 용어는 풀어서 설명하며, 의사결정이 필요한 질문은 `ask_question` 도구를 사용해 **객관식 선택지(2~4개, 추천안 첫 번째, 각 선택지의 예상 비용·위험 명시)** 로 묻는다.

## 2. 개인 설정 분리 및 보안
- 프로젝트 ID, GCS 버킷 이름, 개인 계정·알림 스크립트 경로는 반드시 로컬 `.env`(Git 미추적)에만 두고, 코드·문서·스크립트에는 하드코딩하지 않는다.
- 커밋이나 외부 공유 전에는 `bin/check-public-ready`로 개인 식별 정보 누출 여부를 확인한다.

## 3. 비용 사전 점검 및 0원 정리 (최우선)
- TPU는 켜져 있는 순간(`ACTIVE` / `RUNNING`)부터 초 단위로 과금되는 **일회용 연산기**다. 대기열(`WAITING_FOR_RESOURCES` / `PENDING`) 상태는 0원이지만 켜지는 즉시 과금이 시작된다.
- TPU 대기열(`WAITING_FOR_RESOURCES` / `PENDING`) 대기는 **최대 1시간(60분)** 을 상한으로 둔다. 60분이 지나도록 할당되지 않으면 즉시 대기 요청을 취소·삭제하고 `bin/check-clean`으로 정리한 뒤 사용자에게 보고한다.
- 유료 자원을 만들거나 삭제하는 명령(`bin/tpu-up`, `bin/tpu-race`, `bin/tpu-batch`, `gcloud compute tpus ... create`, `gcloud compute instances create`, 버킷 생성·대량 삭제 등)을 실행하기 전에는 반드시:
  1. **이 명령이 만드는 시간당/월간 예상 비용**(`단가 × 칩 수 × 예상 시간`)과
  2. **중단·실패 시 남을 수 있는 과금 자원과 정리 방법**을 먼저 제시하고 사용자 승인을 받는다.
- TPU를 켜기 전에 로컬(비용 $0)에서 끝낼 수 있는 확인(쿼터 `view=FULL` 조회, HF API로 모델 크기·아키텍처·라이선스 확인, `uv pip install --dry-run`, CPU `--tiny` 연기 시험)을 먼저 마친다.
- 작업이 끝나면 즉시 `bin/tpu-down`으로 결과(`~/out`)와 컴파일 캐시를 버킷에 올린 뒤 TPU를 삭제하고, **`bin/check-clean`으로 TPU·대기열·Flex-start VM·디스크·공인 IP가 모두 0건인지 확인해 보고**한다.

## 4. 데이터 위치 및 로컬 10GB 상한
- 이 프로젝트가 로컬 머신 디스크에서 쓰는 용량은 **10GB 이하**로 유지한다(초과 예상 시 실행 전 고지).
- 모델 가중치, 데이터셋, 체크포인트, 대용량 원본 결과물은 모두 TPU와 **같은 리전의 비공개 GCS 버킷(`$BUCKET`)** 에서 관리하며 로컬 PC로 큰 모델을 내려받지 않는다.
  - `$BUCKET/models/<HF모델ID>/` : 모델 가중치 (30일 미사용 모델은 `bin/model-gc`로 점검, 사용자 승인 후 삭제)
  - `$BUCKET/cache/vllm/` : vLLM 컴파일 캐시 및 KV 메모리 고정값
  - `$BUCKET/results/<TPU이름>/` : 실험 결과 원본 (`bin/results-pull`은 1MB 이하 요약 파일만 `runs/`로 가져옴)
  - `$BUCKET/jobs/<작업이름>/` : Spot 대량 처리 입력·출력

## 5. 모델 출처 및 도구 설치 검증
- Hugging Face의 **공식 제작사 조직 저장소**(예: `Qwen/`, `google/`, `black-forest-labs/`)만 기본으로 사용한다. 제3자 파인튜닝·양자화·검열 제거 모델은 반드시 사전 승인을 받는다.
- 모델 후보를 제안할 때는 기억에 의존하지 말고 Hugging Face API로 최신 모델 목록, 파라미터 크기(`safetensors.total`), 라이선스, `gated` 여부를 실시간 조회한다.
- 도구를 설치하기 전에는 `PATH`만 보지 말고 `~/.local`, `/opt`, `~/.config` 등 기존 설치 경로를 먼저 확인해 중복 설치를 막고, 패키지 설치 직후 실제 버전(`0.0.0` 자리표시 버전 여부)을 검증한다.

## 6. Antigravity 제어 및 원격 실행 안전 수칙
- 복잡한 실험이나 신규 구성 변경 전에는 `/plan` 워크플로우로 계획과 비용을 먼저 합의한다.
- `.agents/skills/`의 온디맨드 스킬(`tpu-onboard-check`, `tpu-lifecycle`, `torchtpu-serving-bench`, `torchtpu-image-gen`)이 작업 목적에 맞으면 작업 전 해당 `SKILL.md`를 읽고 절차를 따른다.
- 원격 셸이나 로컬에서 프로세스를 종료할 때 `pkill -f <패턴>; <재시작명령>`처럼 한 줄로 묶지 않는다(자기 셸 종료 및 SSH 재시도 사고 방지). 반드시 `pgrep -f '[패]턴'`으로 PID를 먼저 확인한 뒤 **단독 명령으로 `kill <PID>`** 를 실행한다.
- 백그라운드 대기 시 `pgrep -f` 자기 일치 무한 루프를 쓰지 말고, Antigravity의 비동기 태스크 완료 알림이나 고유 종료 표식(`__DONE_...__`, `kill -0 <PID>`)을 사용한다.
- 실험이 끝날 때마다 `runs/<YYYY-MM-DD>-<요약>/README.md`에 목적, TPU 구성·사용 시간·추정 비용, 버전, 결과표를 구조화해 남긴다.

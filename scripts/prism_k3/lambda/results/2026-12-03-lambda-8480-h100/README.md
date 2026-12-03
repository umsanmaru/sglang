# Kimi-K3 planner plan, Lambda (Xeon 8480+ x2, H100 80GB x8, RAM 1771 GiB), 2026-12-03

공통: sglang `prism-k3` @ 7a454607c4 + 이 branch의 수정, ktransformers `prism-orchestration` @ 6e0e7a4, torch 2.13.0+cu130,
TP=2, `MEM_FRAC=0.97`, `SGLANG_PRISM_STREAM_REGISTER=1`, 요청은 `{"text":"hello", max_new_tokens, temperature 0, ignore_eos}`.

| tag | plan (hot / warm / cold GiB) | cold thread | NUMA 정책 | 결과 |
|---|---|---|---|---|
| `exp12gb_v6` | 12.19 / 244.89 / 1090.04 | 94 | interleave | 실패: layer 90에서 GPU 0 CUDA OOM (`MEM_FRAC=0.90`) |
| `exp8gb_v6` | 7.95 / 246.04 / 1093.13 | 94 | preferred=1 | gen throughput 8.25~8.38 tok/s (128 token x 5) |
| `exp8gb_v6_warmhalf_t102_il` | 7.95 / 123.03 / 1216.14 | 102 | interleave | 9.245 / 9.256 / 9.257 tok/s (256 token x 3, 첫 25 token 제외) |

참고: 9월 uniform plan(0 / 33.41 / 1313.71, thread 102, interleave, 다른 코드 버전)은 9.19 tok/s였다.
planner 예측(exp8gb_v6 search.log): Total latency 104,134.2 us, PCIe IO 포함 107,131.6 us.

`exp8gb_v6`와 `warmhalf_t102_il`은 warm 양, thread 수, NUMA 정책이 모두 다르다. 차이를 어느 하나의 효과로 읽을 수 없다.
warm 절반 plan은 planner 결과가 아니라 `halve_warm.py`로 warm 행의 절반을 cold로 돌린 것이다.

## raw/ 의 파일

- `k3_full_<tag>*.log.gz` — 서버 log 전체. `attemptN_*`, `*_killed`는 실패하거나 중단한 실행이다(이유는 `../../LESSONS.md` 1절).
- `mem_<tag>*.log` — 10초마다: epoch, host used MiB, buff/cache MiB, available MiB, GPU0 MiB, GPU1 MiB
- `node_<tag>*.log` — 10초마다: epoch, node0 free/anon/shmem/file GiB, node1 free/anon GiB, 등록된 layer 수
- `gen_<tag>_<i>.json` — 128 token 요청의 응답 원문
- `tokens_<tag>.json` — 256 token streaming 요청의 token별 도착 시각(초)과 생성 텍스트 (`tok_timing.py`)
- `dmon_<tag>.txt` — decode 중 `nvidia-smi dmon -i 0 -s ut` (마지막 두 열이 PCIe 수신/송신 MB/s)
- `spy_*.log.gz` — 로딩 중 py-spy stack 표본
- `dmesg_oom.txt` — kernel의 OOM 기록 (node 0 부족)
- `PLAN_SHA256SUMS` — 변환된 plan 파일의 sha256 (plan 자체는 175 MB라 넣지 않았다)
- `start_<tag>` — 실행 시작 epoch
- `run_real_roll*.sh` — 실제로 실행한 launch script

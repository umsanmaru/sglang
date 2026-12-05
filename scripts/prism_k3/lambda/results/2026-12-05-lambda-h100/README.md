# Kimi-K3 decode 측정 — Lambda (Xeon 8480+ x2, H100 80GB), 2026-12-05

머신: Xeon Platinum 8480+ x2 (물리 core 104, NUMA 2, HT 켬 → 논리 208), RAM 1771 GiB, H100 80GB x8 (GPU 0·1은 NUMA 0, 4·5는 NUMA 1).
THP `always` / `defer+madvise`. 원자료(log, mem/node log, token json, plan)는 Mac `~/smallmodel-eval/k3_lambda_2026-12-05/`.

측정 방법은 두 가지다.

- **tok_timing**: `tok_timing.py <tag> 3 256 25` — 짧은 prompt, 256 token x 3회, 첫 25 token 제외.
- **main eval**: `run_main_eval.sh <lane> all` (`kimi_decode_eval_settings.md`) — aime26 x3, gpqa x3, swebench x3,
  256 token, batch 1, temperature 0, 첫 25 token 제외. 값은 `recompute.py`로 trace에서 다시 계산한 것.

## 1. 요약

| # | 구성 | plan | GPU | tok_timing (tok/s) | main eval (tok/s) |
|---|---|---|---|---|---|
| A | TP=2, TP shard 없음 (routed expert는 GPU 0만) | exp8gb_v6 (planner) | 0,4 | 8.110 / 8.115 / 8.114 | — |
| B | TP=2, TP shard | exp8gb_v6 | 0,4 | 9.604 / 9.626 / 9.633 | — |
| C | B + COLD_SPLIT | exp8gb_v6 | 0,4 | 9.912 / 9.927 / 9.936 | — |
| D | C + custom allreduce | exp8gb_v6 | 0,4 | 10.154 / 10.144 / 10.156 | **9.827** |
| E | TP=2, TP shard + COLD_SPLIT + custom allreduce | expertwise hot20 (손으로 만듦) | 0,4 | 10.367 / 10.350 / 10.381 | — |
| F | TP=2, TP shard만 | expertwise hot20 | 0,4 | 9.736 / 9.741 / 9.739 | — |
| G | TP=2, TP shard 없음, 세 기능 모두 끔 | expertwise hot8.5 (손으로 만듦) | 0,4 | 9.618 / 9.596 / 9.632 | **9.300** |
| H | G, `numactl --preferred=1` | expertwise hot8.5 | 0,4 | (측정 중) | — |
| L | llama.cpp, UD-Q8_K_XL | expert 12 layer GPU, 나머지 CPU | 0,1,4,5 | — | **4.390** |
| — | TP=4, TP shard + COLD_SPLIT + custom allreduce | exp172gb_v6 (Jun, planner) | 0,1,4,5 | GPU 메모리 초과 — layer 35에서 중단 | — |
| — | 같음 | exp172gb_v6 hot78 (손으로 줄임) | 0,1,4,5 | 들어갈 것으로 외삽됐으나 사용자 요청으로 로딩 중 중단 | — |
| 참고 | 9월 uniform plan (hot 0 / warm 33.41 GiB), TP shard 없음 | uniform | 0,1 | 9.19 | — |

공통: cold thread 102 (TP shard면 rank마다 102/size), `MEM_FRAC=0.97`, context 8192, `--max-running-requests 1`,
CUDA graph decode (bs 1), sparsity k2wl2 p=0.5 (decode에서만 마스킹). A는 `--preferred=1`, 나머지 Prism은 `--interleave=all`.
custom allreduce는 D·E에서 켜고(JIT build 고침, 3절), F·G는 `--disable-custom-all-reduce`.
A·B·C는 custom allreduce JIT build가 실패해 자동으로 꺼진 상태였다.

## 2. 기능별 효과 (exp8gb_v6, 차례로 더하며 잼)

| 단계 | ms/token | 직전 대비 |
|---|---|---|
| A 기준 | 123.2 | |
| + TP shard | 103.9 | −19.3 ms |
| + COLD_SPLIT | 100.7 | −3.2 ms |
| + custom allreduce | 98.5 | −2.2 ms |

같은 hot20 plan에서 COLD_SPLIT + custom allreduce를 함께 빼면 96.5 → 102.7 ms (−6.2 ms, E vs F).
하나씩 따로 뺀 측정은 없다.

TP shard가 빠른 이유(관찰 + 추정): warm을 GPU 두 장의 PCIe로 나눠 읽는다(각 GPU 평균 rx 약 13 GB/s),
cold를 rank마다 자기 NUMA node의 thread로 계산한다, hot GEMV를 나눠 한다. profile상 이후 critical path는 cold(GPU가
token당 30~37 ms 기다림)이고, perf에서 cold worker 시간의 약 70%가 spin wait였다.

## 3. 코드 변경

기본 동작(환경 변수 미설정)은 그대로다.

- `SGLANG_PRISM_TP_SHARD=1` (`tp_shard.py`): routed expert를 intermediate 축으로 32행 block interleave해 rank마다 1/size씩.
  all-reduce가 partial을 더한다. rank마다 cold pool 하나를 한 NUMA node에 둔다.
  - TP=4 (rank > NUMA node): `cold_placement_for_rank`가 rank마다 (node, slot)을 준다. GPU가 붙은 node를 따르고,
    같은 node의 rank는 slot 0, 1… 을 받는다. method.py가 `KT_CPU_CORE_OFFSET = slot x (THREADS/size)`를 넘긴다.
  - kt 쪽 변경이 필요하다: `kt-kernel/cpu_backend/worker_pool.cpp`가 `KT_CPU_CORE_OFFSET`을 읽어 pool의 시작 core에
    더한다 (기본 0). patch: `kt_core_offset.patch`. offset 25에서 node 0 worker가 CPU 50,52,54,56에 붙는 것을 확인했다.
- `tp_shard.py`/`formats.py`: `create_weights`가 `torch.device("cuda")` 안에서 돌아 index 텐서가 GPU에 생기던 것을
  `device="cpu"`로 고정.
- `ipc.cuh`: custom allreduce JIT build 실패(`no matching function for call to get`) → `tvm::ffi::get<0>/<1>`.
- test: `test_tp_shard.py` — TP=4 slot 배치, node 수의 배수가 아닌 rank 수는 거부. prism test 603 passed, 9 skipped.

## 4. TP=4 (GPU 0,1,4,5)

- 배치는 의도대로 나왔다: rank 0·1 → node 0 core 0~24 / 25~49, rank 2·3 → node 1 core 0~24 / 25~49,
  intermediate 3072 → 768.
- **exp172gb_v6는 GPU에 안 들어간다.** layer를 올리기 전 GPU당 고정분이 약 39.0~39.6 GB(dense 중 rank마다 복제되는
  부분 포함)로, planner 가정(dense 101.3 GiB / 4 ≈ 25 GiB)보다 크다. layer당 약 543 MiB씩 늘어 layer 92에서 약 89.5 GB로
  외삽돼 layer 35에서 멈췄다. hot 1 GiB → GPU 약 1.03 GiB.
- exp160gb_v6도 외삽으로 약 86 GB라 돌리지 않았다.
- `demote_hot.py`로 hot을 (layer, proj)마다 78%만 남기고 나머지를 warm으로 내린 plan(hot 약 142 GiB, warm 약 237 GiB)은
  layer 42에서 GPU 0 56.9 GB → 끝 약 77.0 GB(rank 2는 약 78.4 GB)로 외삽됐다. 상한(0.97 x 81.5 ≈ 79.1 GB) 안이지만
  여유 1 GB 미만. 사용자 요청으로 끝나기 전에 내렸다.

## 5. expert 단위 plan (`expert_plan.py`)

planner 결과가 아니다. expert 하나를 통째로 hot 또는 cold로 두고 warm은 없다. 순위는 Jun의 exp172gb_v6 plan에서 그
expert가 받은 GPU 행 수(hot 행 x2 + warm 행)다 — 실제 routing frequency가 아니라 대체 지표다.

| plan | hot expert | hot | cold | GPU 메모리 |
|---|---|---|---|---|
| hot20 (TP shard용) | 1,261 / 82,432 (1.53%) | 20.5 GiB | 1319.6 GiB | GPU당 weight 72.9 GB, KV 1.80 GB, 남은 1.77 GB |
| hot8.5 (GPU 0만) | 522 (0.63%) | 8.5 GiB | 1331.6 GiB | GPU 0 weight 74.75 GB, **KV 0.06 GB = 2,440 token**, 남은 1.84 GB |

- hot expert 하나가 GPU에서 차지하는 실측: TP shard에서 GPU당 약 10.1 MiB, GPU 0만이면 약 20.6 MiB
  (행 수로 계산한 16.25 MiB보다 크다 — 원인 미확인).
- hot20의 layer별 hot 수는 0~46 (중간값 12), 12·24·54번 layer는 0개.
- hot8.5 서버는 입력+출력 2,440 token을 넘는 요청을 받을 수 없다.

## 6. main eval 세부

| lane | aime26 | gpqa | swebench | 평균 | decode/요청 |
|---|---|---|---|---|---|
| D `k3-tps-split-car` | 9.823 | 9.863 | 9.795 | 9.827 | 25.93 s |
| G `k3-gpu0-expertwise-hot8p5` | 9.322 | 9.300 | 9.277 | 9.300 | 27.40 s |
| L `llamacpp-k3-q8xl-4gpu` | 4.393 | 4.443 | 4.334 | 4.390 | 58.21 s |

- main eval은 tok_timing보다 약 3% 낮다 (D 10.15 → 9.83, G 9.62 → 9.30).
- D: main eval 문서와 다른 점 — COLD_SPLIT 설정(문서는 `COLD_*` 미설정), context 8192, TP=2, prefetcher 제어 불가, lock 없음.
- L: llama.cpp는 `continuous_usage_stats`를 지원하지 않아 token 시각 대신 SSE chunk 시각을 썼다(`src=chunks`).
  9개 중 3개는 256 token이 250~254 chunk로 왔다(chunk 하나에 token 2개). 문서의 "chunk 하나 = token 하나"를 이 3개는
  만족하지 않는다.
- L 구성: llama.cpp mainline a105b1924, GGUF unsloth UD-Q8_K_XL(expert는 MXFP4 원본), `-ngl 999 -sm layer -ts 1,1,1,1`,
  expert는 layer 1~3, 24~26, 47~49, 70~72만 GPU(`-ot`), 나머지 CPU, `--no-repack -t 104 -c 8192`. `run_llama.sh`.
  GPU 메모리 79.0 / 72.3 / 73.1 / 72.6 GB. 지난번 GPU 2장 측정(4.51 tok/s)의 quant는 기록이 없다.

## 7. 출력

- 모든 Prism run에서 "프랑스의 수도" → Paris/파리, "17 x 23" → 391, main eval smoke 출력 정상.
- TP shard 출력은 TP shard 없는 출력과 token 2부터 갈라진다(logprob 차 0.4~0.6). 답은 맞다. bf16 all-reduce의 partial 합
  반올림이 마스크 threshold에서 커지는 것으로 추정하나 확인하지 않았다. TP shard 없는 출력은 thread 94와 102에서
  byte 단위로 같다.

## 8. 남은 것

- H(`--preferred=1`) 결과.
- uniform plan 파일은 남아 있지 않다. `test/prism/gen_uniform_plan.py`는 64행 단위라 9월 warm 33.41 GiB를 그대로 만들
  수 없다 (25.3 또는 42 GiB). frequency는 보지 않는다.
- expert 단위 plan을 실제 routing frequency로 다시 만들기 (데이터 필요).

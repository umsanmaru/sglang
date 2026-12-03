# Kimi-K3를 Lambda 머신에 올리며 배운 것 (2026-12-03 ~ 04)

Kimi-K3(1561 GB, 93 layer, layer당 expert 896개)를 Lambda 머신에서 Prism(sglang `prism-k3` + kt-kernel)으로,
planner가 만든 plan으로 올린 작업의 기록이다. 다음에 같은 일을 하는 사람이 같은 실패를 반복하지 않도록 쓴다.

- 머신: Xeon Platinum 8480+ 2개(물리 core 104, NUMA node 2개, node당 885 GiB), RAM 1771 GiB, H100 80GB 8장(81559 MiB), KVM guest, 시간당 약 5만 원
- 코드: sglang `prism-k3` @ 7a454607c4 + 이 작업의 수정(branch `perf/prism-k3-fast-load`), ktransformers `prism-orchestration` @ 6e0e7a4
- "확인됨"은 log나 측정으로 본 것, "추정"은 정황으로 판단한 것이다.

## 0. 결과 요약

| plan | 결과 |
|---|---|
| exp12gb_v6 (hot 12.19 GiB) | 실패. layer 90에서 GPU 0 VRAM 부족(CUDA OOM) |
| exp8gb_v6 (hot 7.95 / warm 246.04 / cold 1093.13 GiB) | 성공. **8.25~8.38 tok/s (약 120 ms/token)** |

exp8gb_v6의 조건: TP=2, `MEM_FRAC=0.97`, cold thread 94, `numactl --preferred=1`, 읽기와 등록 겹치기 켬.

| | ms/token | tok/s |
|---|---|---|
| planner 예측 (search.log Total latency) | 104.1 | 9.60 |
| planner 예측 (layer별 PCIe IO 포함) | 107.1 | 9.33 |
| 실측 | 약 120 | 8.3 |
| 참고: 9월 uniform plan (hot 0 / warm 33.41 / cold 1313.71 GiB, thread 102, interleave) | 108.8 | 9.19 |

- 요청 5회의 log 값: (1.39, 8.25, 8.37) (7.79, 8.31, 8.35) (7.79, 8.31, 8.34) (7.82, 8.30, 8.36) (7.78, 8.33, 8.34, 8.38). 각 묶음의 첫 값은 요청 사이의 빈 시간이 섞인 것이다.
- 출력은 정상 문장이다. "프랑스의 수도" → Paris, "17 × 23" → 391. reasoning parser 없이 띄워서 답에 think tag가 섞여 나온다.
- 로딩: 시작에서 서버 준비까지 21분 28초. rank 0 가중치 로딩 1232.74초, rank 1은 132.02초.
- 메모리: host peak 1189924 MiB, GPU 0 80256 MiB, GPU 1 65090 MiB, node 0은 anon 548 + shmem 293 GiB.
- 성공까지 전체 로딩을 6번 시도했다(아래 1절). 시도 하나가 20~30분, 2~2.5만 원이다.

## 1. 실패한 순서와 원인

| # | 무엇을 | 어디서 실패 | 원인 | 고친 것 |
|---|---|---|---|---|
| 1 | exp12gb_v6 | layer 90, CUDA OOM | hot 12.19 GiB가 GPU 0에 안 들어감 | exp8gb_v6로 변경, `MEM_FRAC=0.97` |
| 2 | exp8gb_v6 | layer 65에서 중단 (layer당 80초) | RAM이 차서 THP 할당 실패 + OpenMP 헛돌기 | page cache를 창(window)으로 제한 |
| 3 | exp8gb_v6 | layer 22에서 중단 (layer당 75초) | OpenMP 헛돌기 (perf로 확정) | 등록 중 intra-op thread 1 + 전용 pool |
| 4 | exp8gb_v6 | layer 91, kernel OOM | NUMA node 0 부족 | (rank 대기 제한으로 오진함) |
| 5 | exp8gb_v6 | layer 91, kernel OOM | 같은 원인 | `numactl --preferred=1` |
| 6 | exp8gb_v6 | 성공 | | |

오진도 기록해 둔다. 같은 증상을 보면 같은 오진을 하기 쉽다.

- "prepare가 느린 것은 GIL 다툼" → 아니었다. py-spy로 GIL을 쥔 thread가 안 잡혔다.
- "RAM과는 무관" → 틀렸다. 2번 시도에서는 RAM이 실제 원인 중 하나였다.
- "warm 모으기가 한 thread라서" → 그 함수 자체는 순차로도 1.5초다. 느린 것은 OpenMP 때문이었다.
- "읽기가 CPU를 써서 등록이 밀린다" → 읽기가 끝난 뒤에도 느렸다.
- "rank 1이 480초 대기 제한에 걸렸다" → rank 0이 kernel OOM으로 죽은 결과였다. `dmesg`를 먼저 봤어야 했다.

교훈: **증상에서 원인을 추측하지 말고 profiler와 kernel log를 먼저 본다.** `perf` 5초와 `dmesg` 한 번이 추측 다섯 번보다 빨랐다.

## 2. 로딩이 느린 이유들

전체 로딩은 shard 읽기(disk → host RAM의 tensor)와 layer 등록(tensor → hot/warm/cold 배치)으로 나뉜다.
처음 상태로는 약 1시간 50분이 걸렸을 것이고, 지금은 약 21분이다.

### 2.1 shard 읽기는 한 thread로 돈다 (확인됨)

- `safe_open().get_tensor()`는 mmap view만 돌려준다. 실제 disk 읽기는 그 tensor를 복사하는 순간, 복사하는 thread 하나에서 일어난다.
- 그래서 loader의 multithread 옵션은 효과가 없다. 읽기 benchmark는 `clone()`까지 해야 한다. view만 만들면 128 GB/s 같은 거짓 값이 나온다.
- 이 disk는 한 줄기 약 1 GB/s, 8줄기 5~8 GiB/s다. page cache에서 읽으면 복사 thread 하나가 약 4.8 GB/s다.
- 해결: 별도 process가 `dd`를 8개 병렬로 돌려 page cache를 먼저 채운다. loader는 page cache에서 읽는다.
- 지금 읽기 속도는 shard당 11~13초(96개에 약 19분)이고, 이것이 전체 로딩 시간을 정한다. 더 줄이려면 loader의 복사를 병렬로 해야 한다.

### 2.2 page cache를 다 채우면 안 된다 (확인됨, 기전은 추정)

- checkpoint 1561 GB를 전부 미리 읽으면, 모델이 차지하는 메모리와 page cache의 합이 RAM 전체(1771 GiB)에 닿는다.
- 그 순간부터 kernel이 page cache를 밀어내며 메모리를 내주는데, 2 MiB huge page를 못 구해 4 KiB로 내준다. THP 할당 561만 번 중 229만 번이 실패했다.
- 그 시기에 읽은 가중치는 4 KiB 조각 위에 놓이고, huge page 비율이 578 GiB 중 521 GiB에서 1015 GiB 중 304 GiB로 떨어졌다. 이후 여유가 생겨도 회복되지 않았고, khugepaged를 빠르게 돌려도 40초에 1 GiB만 합쳤다.
- 밀려난 뒤쪽 shard는 disk에서 한 줄기로 다시 읽혀 읽기도 shard당 8초에서 40초로 느려졌다.
- 해결(`prefetch_window.sh`): 읽는 위치보다 10 shard 앞까지만 채우고, 다 읽은 shard의 page cache는 `dd iflag=nocache count=0`으로 버린다. page cache가 250~350 GiB에 머물고 huge page 비율이 97% 이상으로 유지된다.
- 실행이 끝난 직후에는 page cache가 거의 비어 있다. 바로 다시 올려도 disk에서 읽는다.

### 2.3 OpenMP thread가 헛돈다 (확인됨: perf)

가장 큰 시간을 잡아먹었고 가장 오래 못 찾은 문제다.

- 증상: CPU 사용률은 core 100개가 꽉 찬 것으로 보이는데 layer 등록이 30~80초씩 걸린다. 빠를 때(8~10초)와 느릴 때가 불규칙하게 섞인다.
- 원인: 등록은 expert 896개를 루프로 돌며 작은 PyTorch 연산을 수십만 번 부른다. PyTorch의 intra-op thread가 104개면 그 작은 연산마다 OpenMP가 104개를 깨우고 모은다. 대기하는 thread는 잠들지 않고 CPU를 돌린다(spin wait).
- 증거: `sudo perf record -g -p <pid>` 5초에서 CPU 시간의 약 99%가 `libgomp.so`, 실제 계산(`libtorch_cpu.so`)은 0.05%였다.
- 왜 생겼나: 원래 코드는 등록할 때 intra-op thread를 1에서 104로 올린다. 등록이 혼자 돌 때는 이득이었다. 읽기와 등록을 겹치면서 등록이 background thread로 옮겨 갔고, 그 전제가 깨졌다.
- 해결:
  - 겹쳐 등록할 때는 intra-op thread를 올리지 않는다(1로 둔다).
  - 무거운 expert 루프 두 개(`_cold_flat_rows`, `_gather_rows`)는 전용 thread 64개로 돈다(`_expert_pool_map`). 작은 연산을 104조각으로 쪼개는 대신 expert 단위로 한 번만 나눈다.
  - pool 크기는 intra-op thread 수에서 유도하지 않고 상수 64로 둔다. 유도하면 intra-op이 1일 때 pool도 1이 된다.
- 결과: prepare가 layer당 8.6~11초로 일정해졌다(중앙값 9.5초). 등록이 읽기를 바로 뒤따라간다.
- 한 layer benchmark(`bench_prepare.py`): 순차 43.4초 → 5.8초, 출력은 `torch.equal`로 같다.

### 2.4 cold 행 모으기가 한 thread였다 (확인됨)

- planner plan은 band가 잘게 섞여 있어(region당 평균 33개) 연속 구간 빠른 경로를 못 탄다. 일반 경로는 expert별 `index_select` 순차 루프였다.
- 9월의 `gen_k3_plan.py` plan은 band가 연속이라 이 문제가 드러나지 않았다. **plan의 모양이 바뀌면 로딩 경로의 성능도 바뀐다.**
- thread 64개로 나눠 layer당 48.4초 → 4.9초가 됐다(2.3의 pool과 같은 것).

### 2.5 읽기와 등록을 겹쳤다 (확인됨)

- 원래는 모든 shard를 읽은 뒤에야 등록을 시작했다. 한 layer의 expert tensor 5376개가 다 들어오면 바로 background에서 등록하게 했다(`SGLANG_PRISM_STREAM_REGISTER=1`일 때만).
- 12-layer 실제 가중치로 켠 것과 끈 것의 생성 결과 md5가 같았다.
- 겹치면 full tensor가 쌓이지 않아 host 메모리 peak도 낮아진다(약 1162 GiB. 겹치지 않으면 script 주석 기준 약 1.45 TB).
- 2.3을 고치기 전에는 겹치기가 오히려 문제를 만들었다. 겹치기와 thread 설정은 한 묶음으로 봐야 한다.

## 3. 메모리가 모자라는 세 군데

host 전체 숫자만 보면 전부 놓친다. **GPU 0의 VRAM, NUMA node 0의 RAM, host 전체**를 따로 계산해야 한다.

### 3.1 GPU 0의 VRAM (확인됨)

- TP=2에서 dense는 두 GPU가 반씩 갖지만, routed expert(hot/warm/cold 전부)는 rank 0(GPU 0)이 맡는다. rank 1에는 expert 경로가 없다.
- 그래서 **GPU 1의 빈 약 17 GiB는 hot으로 쓸 수 없다.** TP=2의 두 번째 GPU는 hot 용량을 늘려 주지 않는다.
- GPU 0의 사용량(exp8gb_v6 실측): 로딩 시작 직후 62.3 GiB(dense 59.85 + 고정분) → 끝 76.2 GiB(Load weight end 시 74.66 GB 사용, 3.00 GB 여유) → 서버 준비 후 80256 MiB.
- hot 외에도 layer마다 GPU 0에 올라가는 것이 있다. exp12gb_v6에서는 89 layer 동안 18.6 GiB가 늘었는데 그 구간의 hot은 약 11.8 GiB였다.
- 이 GPU에서 hot의 상한은 약 11 GiB로 본다. exp12gb_v6(12.19)는 넘쳤고 exp8gb_v6(7.95)는 3 GiB가 남았다. exp10gb는 해 보지 않았다.
- `MEM_FRAC=0.90`은 로딩 뒤 약 7.96 GiB를 요구해 exp8gb_v6도 통과하지 못한다. 0.97에서 `max_total_num_tokens=6005`, `available_gpu_mem=1.87 GB`로 떴다.
- planner는 GPU 1장에 dense 101.29 GiB를 가정했다. 실제 배치와 다르므로 "8/10/12 GB" 예산 이름을 믿으면 안 된다.
- 로딩 초반의 GPU 0 증가율로 끝을 외삽하면 30분을 기다리지 않고 미리 알 수 있다. 단 증가율이 뒤쪽 layer에서 커지므로(119 → 178 MiB/layer) 여유 있게 잡는다.
- log의 `hot=True/False`는 expert 0만 보고 찍는 값이라 그 layer에 hot이 있는지를 알려 주지 않는다.

### 3.2 NUMA node 0의 RAM (확인됨: dmesg)

- 증상: layer 91에서 rank 0이 traceback 없이 사라지고, rank 1이 "다른 rank가 끝나지 않았다"는 오류를 낸다. host 전체로는 300 GiB가 남아 있다.
- `dmesg`: `oom-kill:constraint=CONSTRAINT_MEMORY_POLICY,nodemask=0`. node 0만 가득 찬 것이다.
- node 0(885 GiB)에 몰리는 것:
  - cold의 절반: plan의 `cold_shards`가 두 node에 똑같이 나눈다. 약 547 GiB.
  - warm과 그 부속 전부: GPU 0이 node 0에 붙어 있어 pinned memory가 전부 node 0에 간다. warm 246 GiB인데 실제 shmem은 layer당 3.21 GiB, 전체 약 296 GiB다.
  - 그 밖의 메모리의 절반: `numactl --interleave=all` 때문이다. 약 34 GiB.
- 합이 약 880 GiB라 들어가지 않는다. 9월 plan은 warm이 33 GiB라 문제가 없었다. **planner plan은 warm이 7배라 node 0에 몰린다.** 6개 plan 모두 warm이 245 GiB 안팎이다.
- 해결: `numactl --preferred=1`로 그 밖의 메모리를 node 1로 보낸다. node 0은 anon 548 + shmem 293 = 841 GiB로 끝났다. 여유가 약 40 GiB뿐이다.
- 더 근본적인 해결은 cold를 node 0에 덜 두는 것(예: 45 대 55)이다. 변환기가 균등 분할만 지원해서 하지 않았다.
- 로딩 중 node별 메모리를 기록해 두면(`nodelog.sh`) layer 30쯤에 끝을 외삽할 수 있다. layer당 anon 5.97 GiB, shmem 3.21 GiB로 선형이다.

### 3.3 host 전체 (확인됨)

- peak 약 1162 GiB(겹치기 켬). 2.2의 이유로 page cache와의 합이 RAM 전체에 닿지 않게 한다.

## 4. decode 속도에 대해 아는 것과 모르는 것

- 실측 약 120 ms/token은 planner 예측보다 약 12% 느리고, 9월의 hot 없는 plan(108.8 ms)보다도 느리다. 다만 9월과는 thread 수(102 대 94), NUMA 정책(interleave 대 preferred=1), plan이 모두 달라 직접 비교할 수 없다.
- decode 중 GPU 0은 PCIe로 약 26 GB/s를 끊김 없이 받는다(`nvidia-smi dmon -s ut`). token당 약 3.1 GB의 warm을 읽는 셈이다.
- 이 머신의 pinned host → GPU 복사는 55.4 GB/s가 나온다(빈 GPU로 측정). planner가 가정한 warm 대역폭(51 GB/s)과 맞는다. 즉 PCIe 선이 꽉 찬 것은 아니다.
- 그래도 3.1 GB를 최대 속도로 받는 데 약 57 ms로 token 시간의 절반이다. warm이 병목인지는 warm과 cold가 layer 안에서 어떻게 맞물리는지에 달려 있고, 이것은 재지 못했다.
- cold thread 94개는 쉬는 동안에도 CPU 99%를 쓴다(spin wait). CPU 사용률로는 cold가 병목인지 알 수 없다.
- 다음에 할 것: layer별 warm/cold/hot 시간을 찍는 설정을 켜고 올린다(`SGLANG_PRISM_MASK_STATS` 등이 무엇을 찍는지 코드로 확인 필요).

## 5. plan 변환

- planner의 `plan.json.gz`는 Plan IR이고 runtime 형식이 아니다. 변환기 `compiled_plan_to_prism.py`는 `prism-orchestration` branch에만 있다.
- 변환기에 K3 preset이 없다. 변환기를 고치지 않고 preset만 주입하는 wrapper(`convert_k3.py`)를 썼다. plan당 약 78초.
- 미확인: `p = 0.5`, `lambda = 6.895919996396177`(calibration의 lam0)는 내가 정한 값이다. plan을 만든 쪽의 확인이 필요하다.
- 변환된 plan의 sha256: exp8gb_v6 `d149dde2dd4d2f895547d4f8c6e27e1b8ca0ba23bec720868237c508531d28f5`, exp12gb_v6 `8749f01d1de55371e817973758eef08dcdd8e17fd50663bc5ee3f6b0acaac7e1`.
- 올리기 전에 `check_plan.py`로 정적 검사를 한다. 다만 이 검사는 3절의 세 가지 메모리 한계를 잡지 못했다. tier 총량에서 GPU 0, node 0 사용량을 계산하는 검사를 추가해야 한다.

## 6. 머신과 환경의 함정

- HF snapshot 폴더를 그대로 `--model`에 주면 `trust_remote_code`가 symlink를 따라가 `blobs/media_utils.py`를 찾다 죽는다. 작은 파일은 복사하고 safetensors만 symlink한 폴더를 따로 만든다.
- runbook의 `hf download --include ...`는 `config.json`을 받지 않는다.
- HF download가 `TypeError: process() takes no keyword arguments`로 죽으면 brotli가 낡은 것이다.
- 재시도 루프에는 `set -o pipefail`이 있어야 한다.
- ssh로 `pkill -f <pattern>`이나 `pgrep -f <pattern>` 뒤 kill을 보내면, 그 pattern이 자기 명령줄에도 있어서 내 shell이 죽는다. 이 작업에서 세 번 당했다. GPU process는 `nvidia-smi --query-compute-apps=pid`로 pid를 얻어 죽인다.
- `&&` 없이 이어 쓴 명령은 앞이 실패해도 뒤가 돈다.
- 서버를 죽이면 메모리 1.1 TB를 반납하는 데 1분쯤 걸리고 그동안 ssh와 `nvidia-smi`가 멈춘 것처럼 보인다.
- nutella2 → Lambda 직접 전송은 약 1 MB/s, Mac을 거치면 약 10 MB/s였다.
- sudo 없이는 perf, py-spy, gdb를 실행 중인 process에 붙일 수 없다(`ptrace_scope=1`, `perf_event_paranoid=4`).
- `numactl`은 conda 환경 안에만 있다.
- `Setup Custom allreduce failed`, `freeze_gc` 연결 오류는 무해하다.
- 9월에는 두 rank가 모두 disk에서 느리게 읽어 비슷하게 끝났다. 지금은 rank 1이 132초, rank 0이 1233초다. rank 1은 그동안 기다린다(`UNBALANCED_MODEL_LOADING_TIMEOUT_S = 480`이 있지만 이 대기에서 걸리지는 않았다).

## 7. 일하는 방식

- **profiler와 kernel log를 먼저.** 느리면 `perf record -g -p <pid> -- sleep 5`, process가 사라지면 `dmesg -T | tail`.
- **단계마다 시간을 찍는다.** `prepare / cold_load / register`가 layer마다 log에 나와서 어디가 느린지 바로 보였다.
- **외삽해서 일찍 멈춘다.** GPU 0, node 0은 layer에 선형으로 는다. layer 30에서 끝을 계산하고, 넘칠 것이면 그때 멈춘다. 끝까지 가서 죽으면 20분을 버린다.
- **작게 먼저.** 12-layer dummy → 12-layer 실제 가중치 → 전체. 단, 12-layer는 메모리 한계(3절)를 전혀 보여 주지 않는다. 메모리는 계산으로 먼저 확인해야 한다.
- **동시에 두 실험을 돌린 측정은 방향만 믿는다.**
- **고친 뒤에는 한 layer benchmark로 확인하고 올린다.** 3분짜리 확인이 20분짜리 실패를 막는다.
- **진행 상황을 한 화면에.** shard, layer, host/GPU 메모리를 10초마다 모아 보는 페이지(`track.py`)가 판단을 빠르게 했다.

## 8. 남은 일

- 나머지 plan 5개(exp8gb_v4, exp10gb_v4/v6, exp12gb_v4, 그리고 exp12gb_v6는 VRAM 때문에 불가). 4개는 아직 변환하지 않았다.
- decode에서 warm/cold/hot 각각의 layer당 시간 (4절)
- 정확도 eval. K3는 항상 thinking을 해서 GSM8K 한 문제에 1~2분이 걸린다. 서버를 `--reasoning-parser kimi_k3`로 띄워야 답이 깨끗하게 나온다.
- `p`, `lambda` 값 확인 (5절)
- GPU 1의 빈 17 GiB를 hot에 쓰는 방법. runtime과 planner를 둘 다 바꿔야 한다.
- cold의 node 분할을 비균등으로 (3.2절)
- loader의 복사를 병렬로 (2.1절). 지금 로딩 시간을 정하는 것은 읽기다.
- 가이드 6절의 `bench_cold_cpu.py`는 돌리지 않았다.
- `SGLANG_PRISM_STREAM_REGISTER`는 prism 모듈의 기존 방식(`os.environ`)으로 넣었다. sglang의 규칙은 `environ.py`의 `Envs`에 등록하는 것이다.

## 9. 코드와 파일

sglang branch `perf/prism-k3-fast-load` (`prism-k3` @ 7a454607c4 기준):

- `python/sglang/srt/layers/moe/prism/formats.py` — `_expert_pool_map`, `_cold_flat_rows`와 `_gather_rows`의 expert 루프 병렬화
- `python/sglang/srt/layers/moe/prism/method.py` — 읽기와 등록 겹치기(`stream_note_loaded`), 겹칠 때 intra-op thread를 올리지 않음
- `python/sglang/srt/models/kimi_k3.py` — expert tensor를 쓴 직후 `stream_note_loaded` 호출
- `scripts/prism_k3/run_k3_h100.sh` — `K3_NUMACTL`로 NUMA 정책을 바꿀 수 있게 함(기본은 그대로 `--interleave=all`)
- `scripts/prism_k3/lambda/` — `run_real.sh`, `prefetch_window.sh`, `nodelog.sh`, `convert_k3.py`, `check_plan.py`, `bench_prepare.py`, 이 문서

Lambda `~/k3/`: `k3_full_<tag>*.log`, `mem_<tag>*.log`, `node_<tag>.log`, `gen_exp8gb_v6_{1..5}.json`, `patches/all_prism_k3_changes.git.diff`, `plans/k3/*_block32_sp50.json`.

실제로 성공한 실행의 명령:

```bash
# tmux 세 개로
MEM_FRAC=0.97 ./run_real_roll_pref1.sh plans/k3/kimi_k3_exp8gb_v6_block32_sp50.json exp8gb_v6
./roll2.sh exp8gb_v6 10        # branch의 prefetch_window.sh
./nodelog.sh exp8gb_v6
# 서버 준비 뒤
curl -s localhost:30113/generate -H 'Content-Type: application/json' \
  -d '{"text":"hello","sampling_params":{"max_new_tokens":128,"temperature":0,"ignore_eos":true}}'
```

## 10. 추가: warm 절반 실험과 긴 입력 (0절 이후에 측정)

| 구성 | cold thread | NUMA 정책 | 결과 |
|---|---|---|---|
| exp8gb_v6 원본 (warm 246.04 GiB) | 94 | preferred=1 | log 값 평균 8.331 tok/s (n=11, 표준편차 0.037) |
| exp8gb_v6 warm 절반 (warm 123.03 / cold 1216.14 GiB) | 102 | interleave | **9.253 tok/s** (256 token x 3, 첫 25 token 제외, 표준편차 0.007) |

- warm 절반 plan은 planner 결과가 아니다. `halve_warm.py`로 모든 layer의 warm 행 절반을 cold로 돌렸다.
- 두 구성은 warm 양, thread 수, NUMA 정책이 모두 다르다. 10% 차이를 어느 하나의 효과로 읽을 수 없다. 하나씩만 바꾼 실행은 하지 않았다.
- warm 절반에서 token 간격은 평균 108.07 ms, 표준편차 2.16 ms(693개). 요청을 반복해도 값이 변하지 않아 서버 warm-up 효과는 없다. 요청 안에서는 뒤로 갈수록 조금 빨라진다(25 token 구간별 9.15 → 9.37).
- decode 중 GPU 0의 PCIe 수신은 원본 약 26 GB/s, warm 절반 약 18 GB/s였다(1초 평균). warm을 절반으로 줄였는데 수신량은 약 30%만 줄었다.
- 입력이 길어도 decode 속도는 같다(92 token 뒤 9.31/9.26, 453 token 뒤 9.29/9.30).
- 입력 처리는 느리다. 453 token에 약 34초로 추정한다(log 시각으로 추정, 직접 측정 아님).
- **약 1400 token 입력의 prefill에서 GPU 0 CUDA OOM으로 서버가 죽었다.** 로딩 뒤 GPU 0 여유가 1.8 GiB뿐이기 때문이다. 긴 입력을 받으려면 `--chunked-prefill-size`를 줄이거나 hot을 더 줄여야 한다.
- 이 OOM은 내가 취소된 줄 알았던 ssh 명령이 머신에서 계속 돌면서 일어났다. 로컬에서 취소한 명령은 머신에서 따로 확인해야 한다.
- warm 절반 plan은 node 0이 약 790 GiB로 끝나 interleave로도 들어간다. interleave로 안전하게 올릴 수 있는 warm은 약 215 GiB까지로 계산된다.

백지 머신에서 다시 하는 절차는 `k3_lambda_reproduce.md`(branch의 `scripts/prism_k3/lambda/REPRODUCE.md`)에 있다.
변환된 plan 파일은 `k3_plans/converted_prism/`에 보관했다.

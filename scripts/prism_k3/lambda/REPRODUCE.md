# 백지 상태의 Lambda 머신에서 Kimi-K3 측정 재현하기

2026-12-03에 실제로 성공한 순서를 그대로 적었다. 목표: warm 절반 plan, cold thread 102, interleave에서 **약 9.25 tok/s**.
실패 사례와 이유는 `LESSONS.md`, 원자료는 `results/2026-12-03-lambda-8480-h100/`에 있다.

## 0. 필요한 것

| 항목 | 값 |
|---|---|
| 머신 | Xeon Platinum 8480+ x2 (물리 core 104, NUMA 2), RAM 1771 GiB, H100 80GB 2장 이상, disk 1.7 TB 이상, passwordless sudo |
| Mac에 보관된 입력 | `~/smallmodel-eval/k3_plans/kimi_k3_calib.pt` (5.9 GB, sha256 `f8eacba2...53b51`), `~/smallmodel-eval/k3_plans/converted_prism/*.json` (변환된 plan) |
| HF token | checkpoint 다운로드용. 머신의 파일에 남기지 않는다 |
| 걸리는 시간 | 설치 7분 + checkpoint 다운로드(1561 GB) + calib 전송 약 10분 + 로딩 약 20분 |

변환된 plan의 sha256:

```
cb5c0aa68fb6b8ea9997b15dc5cf3f70ef0e351697109b06f1f5312faa5135d1  kimi_k3_exp8gb_v6_block32_sp50_warmhalf.json   (hot 7.95 / warm 123.03 / cold 1216.14 GiB)
d149dde2dd4d2f895547d4f8c6e27e1b8ca0ba23bec720868237c508531d28f5  kimi_k3_exp8gb_v6_block32_sp50.json            (hot 7.95 / warm 246.04 / cold 1093.13 GiB)
8749f01d1de55371e817973758eef08dcdd8e17fd50663bc5ee3f6b0acaac7e1  kimi_k3_exp12gb_v6_block32_sp50.json           (hot 12.19: 이 GPU에 안 들어간다)
```

plan 안에 calibration 경로가 `/home/ubuntu/k3/planner_in/db/sparsity/raw/kimi_k3_calib.pt`로 박혀 있다.
사용자가 `ubuntu`이고 작업 폴더가 `~/k3`이면 그대로 쓸 수 있다. 다르면 plan의 `sparsity.calib.path`를 고쳐야 한다.

## 1. 머신 준비

```bash
mkdir -p ~/k3 && cd ~/k3
# THP (sudo는 이 두 줄에만 쓴다)
echo always        | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
echo defer+madvise | sudo tee /sys/kernel/mm/transparent_hugepage/defrag
lscpu | grep -E "Model name|Socket|Core"; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv | head -3
```

## 2. 설치 (약 7분)

Mac에서 `install.sh`를 올리고 실행한다. sglang은 이 branch(`perf/prism-k3-fast-load`)를 받는다.

```bash
# Mac
scp scripts/prism_k3/lambda/install.sh ubuntu@<HOST>:k3/
# 머신
cd ~/k3 && bash install.sh 2>&1 | tee install.log        # 끝에 INSTALL_OK, cpu_variant avx512_bf16
cp sglang-k3/scripts/prism_k3/lambda/*.sh sglang-k3/scripts/prism_k3/lambda/*.py ~/k3/ && chmod +x ~/k3/*.sh
```

- CUDA header가 `/usr`에 있다고 가정한다(`CUDA_HOME=/usr`). 다르면 `install.sh`의 그 줄을 고친다.
- 확인된 버전: torch 2.13.0+cu130, ktransformers `prism-orchestration` @ 6e0e7a4, driver 580.105.08. 전체 목록은 `results/.../env_pip_freeze.txt`.

## 3. checkpoint (1561 GB)

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate prism-k3
pip install -U "huggingface_hub[cli]" brotli
read -s HF_TOKEN && export HF_TOKEN          # 화면과 history에 남지 않게 입력
set -o pipefail; until hf download moonshotai/Kimi-K3 2>&1 | tail -3; do sleep 10; done
unset HF_TOKEN
bash mk_ckpt.sh        # ~/k3/ckpt/Kimi-K3: 작은 파일은 복사, safetensors 96개는 symlink
```

- HF snapshot 폴더를 그대로 `--model`에 주면 `blobs/media_utils.py`를 찾다 죽는다. 반드시 `mk_ckpt.sh`를 거친다.
- 9월 실측 다운로드 속도는 1.4 GB/s(약 19분)였다.

## 4. calibration과 plan 올리기 (Mac에서)

```bash
ssh ubuntu@<HOST> 'mkdir -p ~/k3/planner_in/db/sparsity/raw ~/k3/plans/k3'
scp ~/smallmodel-eval/k3_plans/kimi_k3_calib.pt ubuntu@<HOST>:k3/planner_in/db/sparsity/raw/
scp ~/smallmodel-eval/k3_plans/converted_prism/kimi_k3_exp8gb_v6_block32_sp50*.json ubuntu@<HOST>:k3/plans/k3/
# 머신에서 대조
sha256sum ~/k3/planner_in/db/sparsity/raw/kimi_k3_calib.pt ~/k3/plans/k3/*.json
python check_plan.py plans/k3/kimi_k3_exp8gb_v6_block32_sp50_warmhalf.json     # 정적 검사, 약 1분
```

plan을 planner 출력에서 다시 만들려면: `convert_k3.py`(변환기는 `prism-orchestration` branch의
`prism-lab/scripts/compiled_plan_to_prism.py`, `~/k3/sglang-orch`에 worktree로 둔다) →
`python convert_k3.py planner_in/output/<name>/plan.json.gz -o plans/k3/<name>_block32_sp50.json --block 32 --numa-nodes 2 --p 0.5`
→ `python halve_warm.py <in> <out>`. 두 단계 모두 결정적이라 같은 sha256이 나와야 한다.

## 5. 실행 (로딩 약 20분)

tmux 세션 세 개를 띄운다. 세션 이름 `k3real`은 다른 script가 참조하므로 바꾸지 않는다.

```bash
cd ~/k3; T=exp8gb_v6_warmhalf_t102_il; P=plans/k3/kimi_k3_exp8gb_v6_block32_sp50_warmhalf.json
tmux new-session -d -s k3real  "THREADS=102 MEM_FRAC=0.97 K3_NUMACTL=--interleave=all ./run_real.sh $P $T"
tmux new-session -d -s roll    "./prefetch_window.sh $T 10"
tmux new-session -d -s nodelog "./nodelog.sh $T"
```

- 원본 exp8gb_v6(warm 246 GiB)는 `K3_NUMACTL=--preferred=1`이어야 한다. interleave로는 layer 91에서 node 0이 차서 kernel이 죽인다.
- 진행 확인: `grep -c "registered (" k3_full_$T.log`(92가 되면 끝), `tail -1 node_$T.log`, `tail -1 mem_$T.log`.
- 정상일 때의 값: shard당 11~13초, layer당 prepare 8.6~11초, 서버 준비까지 1182초.
- **중간에 외삽해서 확인한다.** layer 30~40에서 `node_$T.log`의 node 0 anon + shmem을 92 layer로 늘려 885 GiB를 넘는지,
  `mem_$T.log`의 GPU 0이 81559 MiB를 넘는지 본다. 넘을 것이면 그때 멈춘다.
- 실패하면 먼저 `sudo dmesg -T | grep -E "oom-kill|Out of memory" | tail`과 log의 첫 Traceback을 본다.

### 5-1. TP shard로 실행 (2026-12-05 추가, GPU에서 아직 돌려 보지 않음)

`TP_SHARD=1`을 주면 expert 행렬을 rank마다 절반씩 나눈다 (`tp_shard.py`). warm을 GPU 두 장의 PCIe로
나눠 읽고, hot과 cold metadata도 GPU마다 절반씩 들어간다. cold는 rank마다 한 NUMA node에서 thread
절반으로 계산한다.

```bash
T=exp8gb_v6_tpshard_t102; P=plans/k3/kimi_k3_exp8gb_v6_block32_sp50.json
tmux new-session -d -s k3real "TP_SHARD=1 THREADS=102 MEM_FRAC=0.97 K3_NUMACTL=--interleave=all ./run_real.sh $P $T"
```

- 먼저 GPU 두 장이 서로 다른 socket에 붙었는지 본다: `cat /sys/bus/pci/devices/<주소>/numa_node`.
  같은 socket이면 warm 두 벌이 그 node에 몰린다 (cold는 그래도 rank마다 다른 node다).
- log에서 확인할 줄: `TP shard rank r/2: intermediate 3072 -> 1536`, `cold pool = 51 threads on NUMA node n`
  (rank마다 n이 달라야 한다), 그리고 rank 0·1 모두의 `layer N registered`.
- rank 0·1이 모두 checkpoint 전체를 읽는다. page cache는 공유되므로 `prefetch_window.sh`는 그대로 쓴다.
- node당 메모리는 warm 절반 + cold 절반으로 균형이 맞으므로 원본 plan도 interleave로 올라갈 것으로 본다
  (추정). 5절의 외삽 확인은 두 node 모두에 대해 한다.
- GPU 4장(TP=4): kt에 `results/2026-12-05-lambda-h100/kt_core_offset.patch`를 적용하고 다시 build해야 한다
  (같은 node의 두 rank가 core를 겹쳐 쓰지 않게 `KT_CPU_CORE_OFFSET`을 받는다). 실행은
  `CUDA_VISIBLE_DEVICES=0,1,4,5 TP=4 TP_SHARD=1 ...`. planner plan exp172gb_v6/160gb_v6는 GPU에 안 들어간다
  (결과 README 4절).
- 측정 전에 출력이 기존 방식과 같은지 본다 (같은 prompt, temperature 0, 6절의 문장 두 개).

## 6. 측정

```bash
grep "fired up" k3_full_$T.log
python3 tok_timing.py $T 3 256 25        # 256 token x 3회, 첫 25 token 제외. tokens_$T.json에 token별 도착 시각
```

기대값(2026-12-03): 9.245 / 9.256 / 9.257 tok/s, token 간격 평균 108.07 ms(표준편차 2.16 ms), 첫 token 0.39~0.50초.

## 7. 주의

- **긴 입력을 보내지 않는다.** 이 구성은 GPU 0 여유가 1.8 GiB라 약 1400 token 입력의 prefill에서 CUDA OOM으로 서버가 죽는다. 453 token까지는 통과했다. 긴 입력을 재려면 `--chunked-prefill-size`를 줄여서 띄워야 한다(해 보지 않았다).
- ssh로 보낸 명령을 로컬에서 취소해도 머신에서는 계속 돌 수 있다. 다음 명령을 보내기 전에 머신에서 확인한다.
- `pkill -f <pattern>`을 ssh로 보내지 않는다(자기 shell이 죽는다). GPU process는 `nvidia-smi --query-compute-apps=pid --format=csv,noheader`로 pid를 얻는다.
- 서버를 내리면 메모리 반납에 1분쯤 걸린다. `free -g`의 used가 40 GiB 아래로 내려온 뒤 다시 띄운다.
- 머신을 반납하기 전에 가져올 것: `k3_full_*.log`, `mem_*.log`, `node_*.log`, `tokens_*.json`, 새로 만든 plan.

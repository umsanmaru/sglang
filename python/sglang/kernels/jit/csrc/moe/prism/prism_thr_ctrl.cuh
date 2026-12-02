#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

namespace {

// Online threshold controller step for one layer (driver: srt/layers/moe/prism/thr_ctrl.py).
// Launched once per masked decode step after the layer's rejoin, so the GPU warm kernels, the
// delta-tier kernels and the kt cold job of this step have finished adding to their counters.
// Every `window` steps it turns the window's mask counts into a realized full-K sparsity d per
// proj, updates alpha <- clamp(alpha * (1 - mu * (d - target))), and rewrites both live threshold
// tables as calib * alpha (the host table kt reads as max(calib * alpha, host_floor) when
// host_floor > 0: the turn re-plan's kt threshold floor). Single block: the token counter needs no
// cross-block agreement, and the table rewrite only happens once per window.
//
// Counts (turn re-plan, thr_ctrl.py docstring): kept = GPU + kt + delta-tier kept; total = GPU +
// kt total + skip_ctr. skip_ctr adds, every step, skip_units[p][e] for each routed expert e: the
// mask units of promoted rows whose static tier skips e entirely, so it does not count them.
constexpr int kProj = 3;  // gate, up, down; the order shared with thr_ctrl.py and kt keep_ctr
constexpr int kThreads = 256;

struct CtrlParams {
  long long window;
  long long table_elems;  // E * ng of one proj's table
  long long log_windows;  // ring length of the per-window log
  float mu, alpha_min, alpha_max;
  float target[kProj];
  double units_per_token[kProj];  // full-K mask units per decode token: top_k * K (/2 for pairs)
  float host_floor;               // > 0: live_host = max(calib * alpha, host_floor)
  long long n_ids;                // routed (token, slot) ids of this step; 0 = no skip units
  long long skip_e;               // experts per row of skip_units
};

template <class IdxT>
__global__ void prism_thr_ctrl_step(
    float* __restrict__ live_dev, const float* __restrict__ calib_dev, float* live_host,
    const long long* __restrict__ gpu_ctr, const long long* cpu_ctr,
    const long long* __restrict__ delta_ctr, long long* __restrict__ skip_ctr,
    const long long* __restrict__ skip_units, const IdxT* __restrict__ ids,
    long long* __restrict__ snap, long long* __restrict__ tokens, float* __restrict__ alpha,
    float* log, long long* windows_host, CtrlParams prm) {
  __shared__ long long s_t;
  __shared__ float s_alpha[kProj];
  if (threadIdx.x == 0) s_t = ++tokens[0];
  if (threadIdx.x < kProj && prm.n_ids > 0) {
    // Every step, before the window check: this step's units of rows no static tier scanned.
    const int p = threadIdx.x;
    long long add = 0;
    for (long long j = 0; j < prm.n_ids; ++j) {
      const long long e = static_cast<long long>(ids[j]);
      if (e >= 0 && e < prm.skip_e) add += skip_units[p * prm.skip_e + e];
    }
    skip_ctr[p] += add;
  }
  __syncthreads();
  const long long t = s_t;
  if (t % prm.window != 0) return;

  if (threadIdx.x < kProj) {
    const int p = threadIdx.x;
    // cpu_ctr is host memory written by the kt job between launches; __ldcv skips stale cache lines.
    const long long kept = gpu_ctr[2 * p] + __ldcv(cpu_ctr + 2 * p) + delta_ctr[2 * p];
    const long long total = gpu_ctr[2 * p + 1] + __ldcv(cpu_ctr + 2 * p + 1) + skip_ctr[p];
    const long long d_kept = kept - snap[2 * p];
    const long long d_total = total - snap[2 * p + 1];
    snap[2 * p] = kept;
    snap[2 * p + 1] = total;
    float a = alpha[p];
    float d = __int_as_float(0x7fc00000);  // NaN: no masked rows in this window, alpha unchanged
    const double units = static_cast<double>(prm.window) * prm.units_per_token[p];
    if (d_total > 0 && units > 0.0) {
      d = static_cast<float>(static_cast<double>(d_total - d_kept) / units);
      a = fminf(fmaxf(a * (1.0f - prm.mu * (d - prm.target[p])), prm.alpha_min), prm.alpha_max);
      alpha[p] = a;
    }
    s_alpha[p] = a;
    const long long slot = (t / prm.window - 1) % prm.log_windows;
    log[(slot * kProj + p) * 2] = a;
    log[(slot * kProj + p) * 2 + 1] = d;
  }
  __syncthreads();
  // Published after the log entries, so a host reader never sees a count ahead of its records.
  if (threadIdx.x == 0) {
    __threadfence_system();
    *reinterpret_cast<volatile long long*>(windows_host) = t / prm.window;
  }

  const long long n = kProj * prm.table_elems;
  for (long long i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = calib_dev[i] * s_alpha[i / prm.table_elems];
    live_dev[i] = v;
    live_host[i] = prm.host_floor > 0.f ? fmaxf(v, prm.host_floor) : v;
  }
  // The next reader of live_host is the CPU (the kt job of the next step).
  __threadfence_system();
}

void thr_ctrl_step(
    tvm::ffi::TensorView live_dev, tvm::ffi::TensorView calib_dev, tvm::ffi::TensorView live_host,
    tvm::ffi::TensorView gpu_ctr, tvm::ffi::TensorView cpu_ctr, tvm::ffi::TensorView delta_ctr,
    tvm::ffi::TensorView skip_ctr, tvm::ffi::TensorView skip_units, tvm::ffi::TensorView ids,
    tvm::ffi::TensorView snap, tvm::ffi::TensorView tokens, tvm::ffi::TensorView alpha,
    tvm::ffi::TensorView log, tvm::ffi::TensorView windows_host, int64_t window, double mu,
    double alpha_min, double alpha_max, double target_gate, double target_up, double target_down,
    double units_gate, double units_up, double units_down, double host_floor) {
  using namespace host;

  auto E = SymbolicSize{"num_experts"};
  auto Ng = SymbolicSize{"ng"};
  auto R = SymbolicSize{"log_windows"};
  auto cuda_device = SymbolicDevice{};
  TensorMatcher({kProj, E, Ng}).with_dtype<float>().with_device<kDLCUDA>(cuda_device).verify(live_dev);
  TensorMatcher({kProj, E, Ng}).with_dtype<float>().with_device(cuda_device).verify(calib_dev);
  TensorMatcher({kProj, E, Ng}).with_dtype<float>().with_device<kDLCPU, kDLCUDAHost>().verify(live_host);
  TensorMatcher({kProj, 2}).with_dtype<int64_t>().with_device(cuda_device).verify(gpu_ctr);
  TensorMatcher({kProj, 2}).with_dtype<int64_t>().with_device<kDLCPU, kDLCUDAHost>().verify(cpu_ctr);
  TensorMatcher({kProj, 2}).with_dtype<int64_t>().with_device(cuda_device).verify(delta_ctr);
  TensorMatcher({kProj}).with_dtype<int64_t>().with_device(cuda_device).verify(skip_ctr);
  TensorMatcher({kProj, 2}).with_dtype<int64_t>().with_device(cuda_device).verify(snap);
  TensorMatcher({1}).with_dtype<int64_t>().with_device(cuda_device).verify(tokens);
  TensorMatcher({kProj}).with_dtype<float>().with_device(cuda_device).verify(alpha);
  TensorMatcher({R, kProj, 2}).with_dtype<float>().with_device<kDLCPU, kDLCUDAHost>().verify(log);
  TensorMatcher({1}).with_dtype<int64_t>().with_device<kDLCPU, kDLCUDAHost>().verify(windows_host);
  RuntimeCheck(window >= 1, "thr_ctrl_step: window must be >= 1, got ", window);
  RuntimeCheck(alpha_min > 0.0 && alpha_min <= alpha_max,
               "thr_ctrl_step: bad alpha range [", alpha_min, ", ", alpha_max, "]");
  RuntimeCheck(host_floor >= 0.0, "thr_ctrl_step: host_floor must be >= 0, got ", host_floor);

  // Skip units (turn re-plan) are optional: an empty skip_units or ids tensor turns them off.
  long long n_ids = 0, skip_e = 0;
  if (skip_units.numel() > 0 && ids.numel() > 0) {
    auto Es = SymbolicSize{"skip_experts"};
    auto Ni = SymbolicSize{"n_ids"};
    TensorMatcher({kProj, Es}).with_dtype<int64_t>().with_device(cuda_device).verify(skip_units);
    TensorMatcher({Ni}).with_dtype<int32_t, int64_t>().with_device(cuda_device).verify(ids);
    n_ids = Ni.unwrap();
    skip_e = Es.unwrap();
  }

  CtrlParams prm{};
  prm.window = window;
  prm.table_elems = E.unwrap() * Ng.unwrap();
  prm.log_windows = R.unwrap();
  prm.mu = static_cast<float>(mu);
  prm.alpha_min = static_cast<float>(alpha_min);
  prm.alpha_max = static_cast<float>(alpha_max);
  prm.target[0] = static_cast<float>(target_gate);
  prm.target[1] = static_cast<float>(target_up);
  prm.target[2] = static_cast<float>(target_down);
  prm.units_per_token[0] = units_gate;
  prm.units_per_token[1] = units_up;
  prm.units_per_token[2] = units_down;
  prm.host_floor = static_cast<float>(host_floor);
  prm.n_ids = n_ids;
  prm.skip_e = skip_e;

  auto launch = [&](auto idx_tag) {
    using IdxT = typename decltype(idx_tag)::type;
    LaunchKernel(dim3(1), dim3(kThreads), cuda_device.unwrap())(
        prism_thr_ctrl_step<IdxT>, static_cast<float*>(live_dev.data_ptr()),
        static_cast<const float*>(calib_dev.data_ptr()), static_cast<float*>(live_host.data_ptr()),
        static_cast<const long long*>(gpu_ctr.data_ptr()), static_cast<const long long*>(cpu_ctr.data_ptr()),
        static_cast<const long long*>(delta_ctr.data_ptr()), static_cast<long long*>(skip_ctr.data_ptr()),
        n_ids > 0 ? static_cast<const long long*>(skip_units.data_ptr()) : nullptr,
        n_ids > 0 ? static_cast<const IdxT*>(ids.data_ptr()) : nullptr,
        static_cast<long long*>(snap.data_ptr()), static_cast<long long*>(tokens.data_ptr()),
        static_cast<float*>(alpha.data_ptr()), static_cast<float*>(log.data_ptr()),
        static_cast<long long*>(windows_host.data_ptr()), prm);
  };
  if (n_ids > 0 && host::is_type<int32_t>(ids.dtype())) {
    launch(std::type_identity<int32_t>{});
  } else {
    launch(std::type_identity<int64_t>{});
  }
}

}  // namespace

}  // namespace sglang

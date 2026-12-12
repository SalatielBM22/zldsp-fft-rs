# Changelog

All notable changes to `timeless-fft` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Exact dyadic `*_normalized` backward variants**: added `try_backward_*_normalized` / `backward_*_normalized` across `Cfft<F>` (AoS, SoA, AoS-to-SoA, SoA-to-AoS, scaling by `1/N`) and `Rfft<F>` (AoS, SoA, unordered, and typed `try_backward_unordered_from_normalized`, scaling by `2/N`) via a branchless zero-alloc `fearless_simd` pass (zero extra ULP outside subnormals, zero changes to unnormalized hot kernels).
- **Bidirectional `UnorderedSpectrum<F>` <-> ordered Hermitian spectrum bridge**: added `Rfft::try_unordered_to_ordered_{aos,soa}` and `Rfft::try_ordered_{aos,soa}_to_unordered` with plan `(order, layout_id)` and length validation across both native `radf4_last_unordered` and fallback layouts.
- **Microarchitecture-aware planner & optional `Wisdom`**: safe (`#![forbid(unsafe_code)]`, `no_std` + optional `std`) host/cache geometry detection (`src/plan/microarch.rs`), `PlanMode::{Deterministic, Measure}`, host-scoped `Wisdom` text format (`timeless-fft-wisdom-v1`) with FFTW3-style cross-CPU isolation, `FftError::InvalidWisdom`, and `Cfft::try_with_plan` / `Rfft::try_with_plan` (`with_plan`, `selected_schedule_name`).
- **Interleaved `f32x8` L1 codelet for `N = 64` (H5)**: dedicated safe x86-64 AVX2 `order6_interleaved` kernel delivering +35–38% on Zen 1 and 1.92× PFFFT on EPYC 7763.
- **Full-ISA 169-bit `mpmath` CI oracle**: extended `examples/oracle_dump.rs` and `scripts/verify_oracle_mpmath.py` with `--level [auto|sse42|fallback]`, running 169-bit verification in CI across AVX2+FMA, forced 128-bit SSE4.2, and AArch64 NEON (`ubuntu-24.04-arm`).
- **Large-`N` algebraic & bit-exact dyadic verification**: extended `tests/ergun_verify.rs` through `order = 17..=20` (`N = 131,072..1,048,576`) including bit-exact dyadic stimuli (`k in {0, N/4, N/2, 3N/4}`).
- **Per-call tail-latency (10,000 samples) & `--mode both` profile on AMD Ryzen 3 PRO 2300U (Zen 1 AVX2+FMA)** with honest WSL2 `manifest.json` provenance in `docs/benchmarks/hosts/ryzen-2300u-zen1-avx2/`.

### Changed
- **Internal modularization (zero SemVer breakage)**: split monolithic kernel/plan/API files into cohesive modules (`<= 800 LOC`) while preserving `#![no_std]`, `#![forbid(unsafe_code)]`, zero execution allocations, and zero AArch64 NEON regression.
- **4 KiB set-aliasing hardening (H2)**: expanded 256-bit Stockham workspace color avoidance to `±256 B` with `+64 B` quadrant padding (`use_stockham_quad_pad`, disabled conservatively on `IntelModern` deterministic profile).

## [0.1.0] - 2026-12-12

### Added
- **100% Safe `#![no_std]` (`alloc`) Power-of-Two FFT/RFFT Engine**: Zero `unsafe` (`#![forbid(unsafe_code)]`), portable runtime 128-bit and 256-bit SIMD dispatch via `fearless_simd 1.3` (ARM64 NEON, x86-64 SSE4.2 / AVX2+FMA / AVX-512, WASM SIMD128, scalar fallback).
- **Complex FFT (`Cfft<f32>` / `Cfft<f64>`)**: AoS, SoA, and mixed AoS/SoA forward/backward transforms backed by L1-resident small-`N` (`N = 64..512`, including a zero-spill `N = 256` `16×16` codelet) kernels, build-time `FFTL.jl`-inspired symbolic `R8`/`R16` codelets, 128-bit (`KB = 2` on AArch64) & 256-bit AoSoA Stockham with 4K-aliasing workspace coloring, Hybrid DIF, and L1d-bounded 2-pass Bailey 4-Step Batched AoSoA (`N >= 32768/65536`).
- **Native Real FFT (`Rfft<f32>` / `Rfft<f64>`)**: Native real-data `radf4`/`radf8` forward and `radb4`/`radb8` backward pipelines up to `ArchTuning::native_rfft_max_order` (`f32`: `order <= 14` on `aarch64` / `<= 15` on `x86_64`; `f64`: `order <= 13`, routing larger orders through cache-blocked `N/2` `Cfft<F>` + fused real unpack/pack) with L1-resident stack paths (`N = 64, 256, 512`) and fused `N = 128` codelets, supporting `forward_aos`, zero-copy `forward_soa`, `backward_aos`, `backward_soa`, `forward_sqr_mag`, and native-pipeline `convolve_aos` / `convolve_soa` / `convolve_real`.
- **Fallible `no_std` API (`FftError`)**: Non-panicking `try_new`, `try_with_level`, and `try_*` processing methods across `Cfft<F>` and `Rfft<F>` implementing `core::error::Error` with `InvalidOrder`, `LengthMismatch`, and `IncompatibleSpectrum`.
- **Plan-Tagged `UnorderedSpectrum<F>` Wrapper**: Zero-allocation-in-callback typed spectrum buffer (`alloc_unordered_spectrum`, `clear`, `try_forward_unordered_into`, `try_zconvolve_accumulate_typed`, `try_backward_unordered_from`) preventing accidental mixing across incompatible orders or SIMD layouts.
- **Unordered Frequency-Domain Convolution API**: `Rfft::forward_unordered`, `Rfft::backward_unordered`, and `Rfft::zconvolve_accumulate` operating directly on contiguous per-plan SoA blocks for high-throughput circular and partitioned (Overlap-Save / UPOLS) convolution.
- **Metrological & Assembly Verification Suite**:
  - $O(N \log N)$ algebraic Ergün (1995) verifier across `order = 1..=16` (`f32`/`f64`, 5 BMOA stress families).
  - 169-bit `mpmath` (`gmpy2`) golden oracle covering 32 `CFFT`, `RFFT`, Bailey (including 2 exact dyadic `b-dyad` checks), and `rfft_uconv` cases.
  - Multi-ISA assembly audit (`scripts/check_asm.py`) enforcing zero inner-loop panics/allocs, zero NEON `fneg`, zero AVX2 `vinsertps`, and bounded stack frames.
- **Runnable Examples**: `basic_fft`, `partitioned_convolution` (Overlap-Save / UPOLS FDL), and `spectrum_analyzer` (Hann + `forward_sqr_mag` in dBFS).

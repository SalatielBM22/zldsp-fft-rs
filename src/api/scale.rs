// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::{FloatSimd, SimdVec};
use crate::types::Complex;

/// Branchless SIMD in-place real slice scaling: `data[i] *= scale`.
/// Zero allocations, zero inner-loop panics.
#[inline(always)]
pub(crate) fn scale_slice_in_place<S: Simd, F: FloatSimd<S>>(simd: S, data: &mut [F], scale: F) {
    let w = <F::Vec as SimdVec<S, F>>::LANES;
    let vs = <F::Vec as SimdVec<S, F>>::splat(simd, scale);
    let mut chunks = data.chunks_exact_mut(w);
    for chunk in &mut chunks {
        let v = <F::Vec as SimdVec<S, F>>::load_slice(simd, chunk);
        (v * vs).store_slice_at(chunk);
    }
    for x in chunks.into_remainder() {
        *x = *x * scale;
    }
}

/// Branchless SIMD in-place AoS complex slice scaling: `data[i] *= scale`.
/// Zero allocations, zero inner-loop panics.
#[inline(always)]
pub(crate) fn scale_complex_slice_in_place<S: Simd, F: FloatSimd<S>>(
    simd: S,
    data: &mut [Complex<F>],
    scale: F,
) {
    let w = <F::Vec as SimdVec<S, F>>::LANES;
    let vs = <F::Vec as SimdVec<S, F>>::splat(simd, scale);
    let mut chunks = data.chunks_exact_mut(w);
    for chunk in &mut chunks {
        let (re, im) = <F::Vec as SimdVec<S, F>>::load_aos_slice::<true>(simd, chunk);
        (re * vs).store_aos_slice::<true>(im * vs, chunk);
    }
    for c in chunks.into_remainder() {
        c.re = c.re * scale;
        c.im = c.im * scale;
    }
}

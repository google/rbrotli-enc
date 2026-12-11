// Copyright 2024 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::constants::*;
use crate::huffman::HuffmanCodeEntry;
use crate::metablock::{DIST_MODE_IMPLICIT_D0, DIST_MODE_STATIC_DICT};
use bounded_utils::{BoundedArrayExt, BoundedPrefix, BoundedU16, BoundedU8, BoundedUsize};
use hwy::{I32Vec, Mask32, SimdDescriptor, U32Vec, U64Vec, U8Vec};
use lsb_bitwriter::BitStreamCursor;

pub(crate) const INS_BASE: [u32; 24] = [
    0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114, 6210,
    22594,
];
pub(crate) const INS_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
];

pub(crate) const COPY_BASE: [u32; 24] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094, 2118,
];
pub(crate) const COPY_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
];

/// Upper inclusive bound of `copy_len` for each `copy_code` `0..24`.
pub(crate) const COPY_MAX: [u32; 24] = {
    let (mut t, mut i) = ([u32::MAX; 24], 0);
    while i < 23 {
        t[i] = COPY_BASE[i] + ((1u32 << COPY_EXTRA[i]) - 1);
        i += 1;
    }
    t
};

const INS_CODE_SMALL: [BoundedU8<23>; 130] = {
    let (mut t, mut l) = ([BoundedU8::<23>::constant::<0>(); 130], 0);
    while l < 130 {
        let len = l as u32;
        let c = if len < 6 {
            len as u8
        } else {
            let nb = 30 - (len - 2).leading_zeros();
            ((nb << 1) + ((len - 2) >> nb) + 2) as u8
        };
        t[l] = BoundedU8::<23>::new_clamped(c);
        l += 1;
    }
    t
};

const COPY_CODE_SMALL: [BoundedU8<23>; 134] = {
    let (mut t, mut l) = ([BoundedU8::<23>::constant::<0>(); 134], 0);
    while l < 134 {
        let len = if l < 2 { 2 } else { l as u32 };
        let c = if len < 10 {
            (len - 2) as u8
        } else {
            let nb = 30 - (len - 6).leading_zeros();
            ((nb << 1) + ((len - 6) >> nb) + 4) as u8
        };
        t[l] = BoundedU8::<23>::new_clamped(c);
        l += 1;
    }
    t
};

const SHORT_D0_SYM: [u8; 7] = [8, 6, 4, 0, 5, 7, 9];
const SHORT_D1_SYM: [u8; 7] = [14, 12, 10, 1, 11, 13, 15];

#[rustfmt::skip]
pub(crate) const SHORT_CODE_SPEC: [(u8, i8); 16] = [
    (0, 0), (1, 0), (2, 0), (3, 0),
    (0, -1), (0, 1), (0, -2), (0, 2), (0, -3), (0, 3),
    (1, -1), (1, 1), (1, -2), (1, 2), (1, -3), (1, 3),
];

/// Returns `true` iff `(ins_len, copy_len)` can use RFC 7932 implicit-`d0` (`iac_sym < 128`).
#[inline(always)]
pub(crate) const fn can_use_implicit_d0(ins_len: u32, copy_len: u32) -> bool {
    ins_len < 10 && copy_len < 70
}

#[inline(always)]
pub(crate) fn resolve_short_dist_code(
    sc: u8,
    rb: [u32; 4],
    valid_mask: u8,
    max_dist: u32,
) -> Option<u32> {
    let &(slot, delta) = SHORT_CODE_SPEC.get(sc as usize)?;
    if (valid_mask & (1u8 << slot)) == 0 {
        return None;
    }
    let d = (rb[slot as usize] as i64 + delta as i64).min(u32::MAX as i64);
    (1..=max_dist as i64).contains(&d).then_some(d as u32)
}

#[inline(always)]
pub(crate) fn advance_dist_rb(
    rb: [u32; 4],
    valid_mask: u8,
    dist: u32,
    dist_mode: u8,
) -> ([u32; 4], u8) {
    match dist_mode {
        0 | DIST_MODE_IMPLICIT_D0 | DIST_MODE_STATIC_DICT => (rb, valid_mask),
        _ => ([dist, rb[0], rb[1], rb[2]], ((valid_mask << 1) | 1) & 0x0F),
    }
}

/// Advances `[d0, d1, d2, d3]` after emitting an explicit non-static-dictionary distance `dist`.
/// Per RFC 7932 Section 4, `dist_rb` is unchanged when `sc == 0` (`dist == ring[0]`).
#[inline(always)]
pub(crate) fn push_last_distance(ring: &mut [u32; 4], dist: u32) {
    debug_assert!(dist >= 1 && (dist & STATIC_DICT_DIST_FLAG) == 0);
    if dist != ring[0] {
        *ring = [dist, ring[0], ring[1], ring[2]];
    }
}

#[inline(always)]
pub(crate) fn ins_code_bounded(len: u32) -> BoundedUsize<23> {
    if let Some(idx) = BoundedUsize::<129>::new(len as usize) {
        return (*INS_CODE_SMALL.bget(idx)).into();
    }
    if len < 2114 {
        BoundedUsize::<23>::new_clamped((41 - (((len - 66) | 64) & 2047).leading_zeros()) as usize)
    } else if len < 6210 {
        BoundedUsize::<23>::constant::<21>()
    } else if len < 22594 {
        BoundedUsize::<23>::constant::<22>()
    } else {
        BoundedUsize::<23>::MAX
    }
}

#[inline(always)]
pub(crate) fn ins_code_only(len: u32) -> usize {
    ins_code_bounded(len).get()
}

#[inline(always)]
pub(crate) fn copy_code_bounded(len: u32) -> BoundedUsize<23> {
    if let Some(idx) = BoundedUsize::<133>::new(len as usize) {
        return (*COPY_CODE_SMALL.bget(idx)).into();
    }
    if len < 2118 {
        BoundedUsize::<23>::new_clamped((43 - (((len - 70) | 64) & 2047).leading_zeros()) as usize)
    } else {
        BoundedUsize::<23>::MAX
    }
}

#[inline(always)]
pub(crate) fn copy_code_only(len: u32) -> usize {
    copy_code_bounded(len).get()
}

/// Computes `iac_sym` (`0..704`) directly from `(ins_code, copy_code, implicit_d0)`.
#[inline(always)]
pub(crate) const fn iac_sym_from_codes(
    ins_code: usize,
    copy_code: usize,
    implicit_d0: bool,
) -> usize {
    let bits64 = (copy_code & 0x7) | ((ins_code & 0x7) << 3);
    // Specification: 5 Encoding of ... (last table).
    // All values in specification are K * 64, where K = [2, 3, 6, 4, 5, 8, 7, 9, 10],
    // K - (i + 1) = [1, 1, 3, 0, 0, 2, 0, 1, 2], packed into 2-bit pairs in `0x520D40`.
    let mut offset = 2 * ((copy_code >> 3) + 3 * (ins_code >> 3));
    offset = (offset << 5) + 0x40 + ((0x520D40usize >> offset) & 0xC0);
    let sym = offset | bits64;
    if implicit_d0 {
        debug_assert!(sym >= 128 && sym < 256);
        sym - 128
    } else {
        sym
    }
}

const IAC_BLOCK_OFFSET: [[BoundedU16<640>; 16]; 2] = {
    let (mut t, mut k) = ([[BoundedU16::<640>::constant::<0>(); 16]; 2], 0usize);
    while k < 12 {
        let (ib, cb) = (k >> 2, k & 3);
        if cb < 3 {
            let s = iac_sym_from_codes(ib << 3, cb << 3, false) as u16;
            t[0][k] = BoundedU16::<640>::new_clamped(s);
            t[1][k] = BoundedU16::<640>::new_clamped(s - if ib == 0 && cb < 2 { 128 } else { 0 });
        }
        k += 1;
    }
    t
};

#[inline(always)]
pub(crate) fn iac_sym_from_codes_bounded(
    ins_code: BoundedUsize<23>,
    copy_code: BoundedUsize<23>,
    implicit_d0: bool,
) -> BoundedU16<{ MAX_IAC - 1 }> {
    let (ic, cc) = (ins_code.get(), copy_code.get());
    let blk_idx = BoundedUsize::<15>::new_masked(((ic >> 3) << 2) | (cc >> 3));
    let hi = *IAC_BLOCK_OFFSET[usize::from(implicit_d0)].bget(blk_idx);
    let lo = BoundedU16::<63>::new_masked((((ic & 7) << 3) | (cc & 7)) as u16);
    hi.add_bounded::<63, { MAX_IAC - 1 }>(lo)
}

/// Packed `(sym_no_d0 | (eb_n << 10) | (eb_b << 16))` for `insert_len < 32 && copy_len - 2 < 16`.
const IAC_FAST_NO_D0: [u32; 512] = {
    let (mut t, mut idx) = ([0u32; 512], 0usize);
    while idx < 512 {
        let (ins, copy) = ((idx >> 4) as u32, ((idx & 15) + 2) as u32);
        let (ic, cc) = (
            INS_CODE_SMALL[ins as usize].get() as usize,
            COPY_CODE_SMALL[copy as usize].get() as usize,
        );
        let (inb, cnb) = (INS_EXTRA[ic], COPY_EXTRA[cc]);
        let eb = ((copy - COPY_BASE[cc]) << inb) | (ins - INS_BASE[ic]);
        t[idx] = (iac_sym_from_codes(ic, cc, false) as u32) | ((inb + cnb) << 10) | (eb << 16);
        idx += 1;
    }
    t
};

/// Encodes `(insert_len, copy_len, implicit_d0)` into bounded `(iac_sym, extra_nbits, extra_bits)`.
#[inline(always)]
pub(crate) fn encode_iac_bounded(
    insert_len: u32,
    copy_len: u32,
    implicit_d0: bool,
) -> (BoundedU16<{ MAX_IAC - 1 }>, BoundedU8<48>, u64) {
    let cm2 = copy_len.wrapping_sub(2);
    if (insert_len < 32) & (cm2 < 16) {
        debug_assert!(!implicit_d0 || insert_len < 10);
        let idx = BoundedUsize::<511>::new_masked(((insert_len as usize) << 4) | (cm2 as usize));
        let p = *IAC_FAST_NO_D0.bget(idx);
        let sym = (p as u16).wrapping_sub(u16::from(implicit_d0) << 7);
        return (
            BoundedU16::<511>::new_masked(sym).widen(),
            BoundedU8::<7>::new_masked((p >> 10) as u8).widen(),
            (p >> 16) as u64,
        );
    }
    let ins_code = ins_code_bounded(insert_len);
    let ins_nbits = *INS_EXTRA.bget(ins_code);
    let ins_bits = insert_len - *INS_BASE.bget(ins_code);
    let copy_code = copy_code_bounded(copy_len);
    let copy_nbits = *COPY_EXTRA.bget(copy_code);
    let copy_bits = copy_len.saturating_sub(*COPY_BASE.bget(copy_code));
    let sym = iac_sym_from_codes_bounded(ins_code, copy_code, implicit_d0);
    (
        sym,
        BoundedU8::<48>::new_clamped((ins_nbits + copy_nbits) as u8),
        ((copy_bits as u64) << ins_nbits) | (ins_bits as u64),
    )
}

/// Encodes `(insert_len, copy_len, implicit_d0)` into `(iac_sym, extra_nbits, extra_bits)`.
#[inline(always)]
pub(crate) fn encode_iac(insert_len: u32, copy_len: u32, implicit_d0: bool) -> (u16, u8, u64) {
    let (s, nb, b) = encode_iac_bounded(insert_len, copy_len, implicit_d0);
    (s.get(), nb.get(), b)
}

/// Total extra bits (`INS_EXTRA[ic] + COPY_EXTRA[cc]`) for each IAC symbol `0..704`.
pub(crate) const IAC_EXTRA_BITS: [u8; MAX_IAC] = {
    let (mut t, mut ic) = ([0u8; MAX_IAC], 0usize);
    while ic < 24 {
        let mut cc = 0usize;
        while cc < 24 {
            let eb = (INS_EXTRA[ic] + COPY_EXTRA[cc]) as u8;
            t[iac_sym_from_codes(ic, cc, false)] = eb;
            if ic < 8 && cc < 16 {
                t[iac_sym_from_codes(ic, cc, true)] = eb;
            }
            cc += 1;
        }
        ic += 1;
    }
    t
};

/// Extra-bit count for a distance symbol `sym` under `(npostfix, ndirect)`.
#[inline(always)]
pub(crate) const fn dist_sym_extra_bits(sym: usize, npostfix: u8, ndirect: u8) -> u8 {
    let base = 16 + ndirect as usize;
    if sym < base {
        0
    } else {
        (1 + ((sym - base) >> (npostfix + 1))) as u8
    }
}

/// Computes the RFC 7932 distance alphabet size for `(npostfix, ndirect, large_window)`.
#[inline(always)]
pub(crate) const fn dist_alphabet_size(npostfix: u8, ndirect: u8, large_window: bool) -> usize {
    16 + (ndirect as usize) + ((if large_window { 62usize } else { 24usize }) << (npostfix + 1))
}

/// Maximum legal distance symbol count (`BrotliCalculateDistanceCodeLimit(0x7FFF_FFFC, npostfix,
/// ndirect).max_alphabet_size` in Large Window mode, `dist_alphabet_size` in standard mode).
/// Symbols `>= max_dist_symbol` are rejected by `libbrotlidec` because their complete distance
/// code group exceeds `BROTLI_MAX_ALLOWED_DISTANCE = 0x7FFF_FFFC`.
#[inline(always)]
pub(crate) const fn max_dist_symbol(npostfix: u8, ndirect: u8, large_window: bool) -> usize {
    if !large_window {
        return dist_alphabet_size(npostfix, ndirect, false);
    }
    const BOUND: [usize; 4] = [0, 4, 12, 24];
    const DIFF: [usize; 4] = [73, 126, 228, 424];
    let (np, nd) = (npostfix as usize, ndirect as usize);
    let postfix = 1usize << np;
    if nd < BOUND[np] {
        nd + DIFF[np] + postfix
    } else if nd > BOUND[np] + postfix {
        nd + DIFF[np]
    } else {
        BOUND[np] + DIFF[np] + postfix
    }
}

/// Branchless raw-distance encoder for `(NPOSTFIX, NDIRECT) == (0, 0)` (`sym` in `16..=73`).
#[inline(always)]
pub(crate) fn encode_raw_distance_00(distance: u32) -> (u16, u8, u32) {
    debug_assert!(distance >= 1);
    let u = distance.wrapping_add(3);
    let nbits = 30 - ((u | 4) & 0x7FFF_FFFF).leading_zeros();
    let hcode = (u >> nbits) & 1;
    let bits = u.wrapping_sub((2 + hcode) << nbits);
    ((14 + (nbits << 1) + hcode) as u16, nbits as u8, bits)
}

/// Returns bounded `(symbol, nbits, bits)`. Assumes `NPOSTFIX = 0` and `NDIRECT = 0` without distance cache.
#[inline(always)]
pub(crate) fn distance_to_sym_bounded(
    distance: u32,
) -> (
    BoundedU8<{ LARGE_DIST_ALPHABET_SIZE - 1 }>,
    BoundedU8<30>,
    u32,
) {
    let (sym, nbits, bits) = encode_raw_distance_00(distance);
    (
        BoundedU8::<{ LARGE_DIST_ALPHABET_SIZE - 1 }>::new_clamped(sym as u8),
        BoundedU8::<30>::new_clamped(nbits),
        bits,
    )
}

/// Encodes a raw distance `>= 1` into `(dist_sym >= 16, extra_nbits, extra_bits)` for arbitrary
/// RFC 7932 `(npostfix, ndirect)` (`npostfix in 0..=3`, `ndirect = k << npostfix` with `k in 0..=15`).
#[inline(always)]
pub(crate) fn encode_raw_distance_params(
    distance: u32,
    npostfix: u8,
    ndirect: u8,
) -> (u16, u8, u32) {
    debug_assert!(distance >= 1 && npostfix <= 3 && (ndirect >> npostfix) < 16);
    debug_assert_eq!(ndirect & ((1u8 << npostfix) - 1), 0);
    let d = distance.wrapping_sub(1);
    if d < ndirect as u32 {
        return ((16 + d) as u16, 0, 0);
    }
    let d = d.wrapping_sub(ndirect as u32);
    let postfix = d & ((1u32 << npostfix) - 1);
    let u = (d >> npostfix).wrapping_add(4);
    // For all valid Brotli distances `1..=0x7FFF_FFFC`, `u` is in `4..=0x7FFF_FFFF` (bit 31 = 0).
    // Masking `& 0x7FFF_FFFF` before `leading_zeros` lets LLVM prove `1 <= lz <= 29`, eliminating
    // `new_clamped` branches completely in `distance_to_sym_bounded`.
    let nbits = 30 - ((u | 4) & 0x7FFF_FFFF).leading_zeros();
    let hcode = (u >> nbits) & 1;
    let bits = u.wrapping_sub((2 + hcode) << nbits);
    let sym = 16 + ndirect as u32 + ((((nbits - 1) << 1) | hcode) << npostfix) + postfix;
    (sym as u16, nbits as u8, bits)
}

/// Matches `d` (`1..=2^30`) against `(d0 ± 3, d1 ± 3)`, returning bounded short code `0..=15`.
#[inline(always)]
pub(crate) fn match_short_dist_d01(d: u32, d0: u32, d1: u32) -> Option<BoundedU8<15>> {
    if let Some(idx0) = BoundedUsize::<6>::new(d.wrapping_sub(d0).wrapping_add(3) as usize) {
        return Some(BoundedU8::<15>::new_masked(*SHORT_D0_SYM.bget(idx0)));
    }
    if let Some(idx1) = BoundedUsize::<6>::new(d.wrapping_sub(d1).wrapping_add(3) as usize) {
        return Some(BoundedU8::<15>::new_masked(*SHORT_D1_SYM.bget(idx1)));
    }
    None
}

/// Encodes `raw_distance` (with optional `STATIC_DICT_DIST_FLAG`) against the full 4-entry RFC 7932
/// distance ring `ring = [d0, d1, d2, d3]` and `(npostfix, ndirect)`, using all 16 short codes `0..15`.
#[inline(always)]
pub(crate) fn distance_to_sym_and_bits_with_ring(
    raw_distance: u32,
    ring: [u32; 4],
    npostfix: u8,
    ndirect: u8,
) -> (u16, u32, u32) {
    let d = (raw_distance & !STATIC_DICT_DIST_FLAG).max(1);
    if (raw_distance & STATIC_DICT_DIST_FLAG) == 0 {
        if let Some(sc) = match_short_dist_code(d, ring) {
            return (sc as u16, 0, 0);
        }
    }
    let (sym, nbits, bits) = encode_raw_distance_params(d, npostfix, ndirect);
    (sym, nbits as u32, bits)
}

const fn u16x8_to_le_bytes(vals: [u16; 8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    let mut i = 0;
    while i < 8 {
        let b = vals[i].to_le_bytes();
        out[2 * i] = b[0];
        out[2 * i + 1] = b[1];
        i += 1;
    }
    out
}

#[inline(always)]
fn finish_len_simd<D: SimdDescriptor>(
    d: D,
    olen: I32Vec<D>,
    nbits: I32Vec<D>,
    nbitsshift: I32Vec<D>,
    sym_add: I32Vec<D>,
    low_mask: Mask32<D>,
) -> (I32Vec<D>, I32Vec<D>, I32Vec<D>) {
    let one = I32Vec::splat(d, 1);
    let bits = olen & (one.shl_vec(nbits) - one);
    let sym = nbits.shl_vec(nbitsshift) + sym_add;
    let shifted = olen
        .bitcast::<u32>()
        .shr_vec(nbits.bitcast::<u32>())
        .bitcast::<i32>();
    (sym + low_mask.if_then_else_zero(shifted), nbits, bits)
}

#[inline(always)]
fn copy_len_to_sym_and_bits_simd<D: SimdDescriptor>(
    d: D,
    len: I32Vec<D>,
) -> (I32Vec<D>, I32Vec<D>, I32Vec<D>) {
    let one = I32Vec::splat(d, 1);
    let less_134 = len.lt(I32Vec::splat(d, 134));
    let nbitsoff = less_134.if_then_else(I32Vec::splat(d, 128), I32Vec::splat(d, 127));
    let olen = len - less_134.if_then_else(I32Vec::splat(d, 6), I32Vec::splat(d, 70));
    let addoff = less_134.if_then_else(I32Vec::splat(d, 4), I32Vec::splat(d, 12));
    let exp = olen
        .max(one)
        .as_f32()
        .bitcast::<u32>()
        .shr::<23>()
        .bitcast::<i32>();
    let nbits = (!len.lt(I32Vec::splat(d, 10))).if_then_else_zero(exp - nbitsoff);
    let (sym, nbits, bits) = finish_len_simd(
        d,
        olen,
        nbits,
        less_134.if_then_else_zero(one),
        addoff,
        less_134,
    );
    let thresh = I32Vec::splat(d, 2118);
    let lt = len.lt(thresh);
    (
        lt.if_then_else(sym, I32Vec::splat(d, 23)),
        lt.if_then_else(nbits, I32Vec::splat(d, 24)),
        lt.if_then_else(bits, len - thresh),
    )
}

#[inline(always)]
fn insert_len_to_sym_and_bits_simd<D: SimdDescriptor>(
    d: D,
    len: I32Vec<D>,
) -> (I32Vec<D>, I32Vec<D>, I32Vec<D>) {
    let one = I32Vec::splat(d, 1);
    let gt5 = len.gt(I32Vec::splat(d, 5));
    let lt130 = len.lt(I32Vec::splat(d, 130));
    let lt2114 = len.lt(I32Vec::splat(d, 2114));
    let lt6210 = len.lt(I32Vec::splat(d, 6210));
    let lt22594 = len.lt(I32Vec::splat(d, 22594));
    let num_lt = (lt130.if_then_else_zero(one) + lt2114.if_then_else_zero(one))
        + (lt6210.if_then_else_zero(one) + lt22594.if_then_else_zero(one));
    let idx = num_lt * I32Vec::splat(d, 0x202) + I32Vec::splat(d, 0x302);
    let offset_tbl = U8Vec::load_dup128_array(
        d,
        &const { u16x8_to_le_bytes([0, 22594, 6210, 2114, 66, 2, 0, 0]) },
    );
    let nbitsoff_tbl =
        U8Vec::load_dup128_array(d, &const { u16x8_to_le_bytes([0, 25, 15, 13, 1, 0, 0, 0]) });
    let addoff_tbl =
        U8Vec::load_dup128_array(d, &const { u16x8_to_le_bytes([0, 0, 9, 10, 11, 3, 0, 0]) });

    let idx_u8 = idx.bitcast::<u8>();
    let olen = len
        - offset_tbl
            .table_lookup_bytes_lt16_or_msb(idx_u8)
            .bitcast::<i32>();
    let nbitsoff = nbitsoff_tbl
        .table_lookup_bytes_lt16_or_msb(idx_u8)
        .bitcast::<i32>()
        + gt5.if_then_else_zero(I32Vec::splat(d, -1));
    let nbitsadd = addoff_tbl
        .table_lookup_bytes_lt16_or_msb(idx_u8)
        .bitcast::<i32>()
        - one;
    let exp = olen
        .max(one)
        .as_f32()
        .bitcast::<u32>()
        .shr::<23>()
        .bitcast::<i32>();
    let nbits = (gt5 & lt2114).if_then_else_zero(exp - I32Vec::splat(d, 127)) + nbitsoff;
    finish_len_simd(
        d,
        olen,
        nbits,
        lt130.if_then_else_zero(one),
        nbitsadd,
        lt130,
    )
}

#[derive(Default)]
pub(crate) struct IcdBatchBufs {
    pub iac_bits: [u64; 8],
    pub iac_sym: [u32; 8],
    pub dist_ctx: [u32; 8],
    pub dist_bits: [u32; 8],
    pub dist_sym: [u32; 8],
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
pub(crate) fn insert_copy_len_to_sym_and_bits_simd<D: SimdDescriptor, const TWO_DIST_CTX: bool>(
    d: D,
    insert: &[u32; 8],
    copy: &[u32; 8],
    bufs: &mut IcdBatchBufs,
) {
    crate::constants::simd_step!(d.maybe_downgrade_256bit(), |d| {
        let step = U32Vec::<D::Descriptor256>::LEN;
        let table = U8Vec::load_dup128_array(d, &[0, 2, 3, 6, 0, 4, 5, 8, 0, 7, 9, 10, 0, 0, 0, 0]);
        let mask7 = U32Vec::splat(d, 0x7);
        let one = U32Vec::splat(d, 1);

        for (h, (ins_c, copy_c)) in insert
            .chunks_exact(step)
            .zip(copy.chunks_exact(step))
            .enumerate()
        {
            let base = h * step;
            let ins_v = U32Vec::load(d, ins_c).bitcast::<i32>();
            let copy_v = U32Vec::load(d, copy_c).bitcast::<i32>();
            if TWO_DIST_CTX {
                let ctx = copy_v
                    .gt(I32Vec::splat(d, 4))
                    .if_then_else_zero(I32Vec::splat(d, 1))
                    .bitcast::<u32>();
                ctx.store(&mut bufs.dist_ctx[base..]);
            }
            let (ic, inb, ib) = insert_len_to_sym_and_bits_simd(d, ins_v);
            let (cc, _, cb) = copy_len_to_sym_and_bits_simd(d, copy_v);
            let (cb_u, inb_u, ib_u) = (
                cb.bitcast::<u32>(),
                inb.bitcast::<u32>(),
                ib.bitcast::<u32>(),
            );
            let lo = cb_u.promote_lo::<u64>().shl_vec(inb_u.promote_lo::<u64>())
                | ib_u.promote_lo::<u64>();
            let hi = cb_u.promote_hi::<u64>().shl_vec(inb_u.promote_hi::<u64>())
                | ib_u.promote_hi::<u64>();
            lo.store(&mut bufs.iac_bits[base..]);
            hi.store(&mut bufs.iac_bits[base + step / 2..]);

            let (ic_u, cc_u) = (ic.bitcast::<u32>(), cc.bitcast::<u32>());
            let bits64 = (cc_u & mask7) | (ic_u & mask7).shl::<3>();
            let idx = (one + cc_u.shr::<3>()) | ic_u.shr::<3>().shl::<2>();
            let offset = table
                .table_lookup_bytes_or_zero(idx.bitcast::<u8>())
                .bitcast::<u32>()
                .shl::<6>();
            (bits64 | offset).store(&mut bufs.iac_sym[base..]);
        }
    });
}

#[inline(always)]
pub(crate) fn distance_to_sym_and_bits_chunk<D: SimdDescriptor>(
    d: D,
    [d0, d1, d2, d3]: [U32Vec<D>; 4],
    raw: U32Vec<D>,
    npostfix: u8,
    ndirect: u8,
    sym_out: &mut [u32],
    bits_out: &mut [u32],
) {
    let raw_i = raw.bitcast::<i32>();
    let is_dict = raw_i.lt_zero();
    let (zero, one, two) = (I32Vec::zero(d), I32Vec::splat(d, 1), I32Vec::splat(d, 2));
    let (d0, d1, d2, d3) = (
        d0.bitcast::<i32>(),
        d1.bitcast::<i32>(),
        d2.bitcast::<i32>(),
        d3.bitcast::<i32>(),
    );
    let distance = (raw_i & I32Vec::splat(d, 0x7FFF_FFFF)).max(one);

    let ndirect_p1 = I32Vec::splat(d, ndirect as i32 + 1);
    let is_direct = distance.lt(ndirect_p1);
    let direct_code = distance + I32Vec::splat(d, 15);

    let d_minus = (distance - ndirect_p1).max(zero);
    let v_npostfix = U32Vec::splat(d, npostfix as u32);
    let postfix = d_minus & I32Vec::splat(d, (1i32 << npostfix) - 1);
    let u = d_minus
        .bitcast::<u32>()
        .shr_vec(v_npostfix)
        .bitcast::<i32>()
        + I32Vec::splat(d, 4);
    // Masking low 7 bits for `u >= 128` keeps `<= 24` significant bits so `as_f32`
    // never rounds across a power of two for any `4 <= u < 2^31`.
    let mask_low = u
        .gt(I32Vec::splat(d, 127))
        .if_then_else_zero(I32Vec::splat(d, 0x7F));
    let float_u = mask_low.andnot(u).as_f32().bitcast::<u32>();
    let nbits = float_u.shr::<23>().bitcast::<i32>() - I32Vec::splat(d, 128);
    let hcode = one
        & u.bitcast::<u32>()
            .shr_vec(nbits.bitcast::<u32>())
            .bitcast::<i32>();
    let raw_bits = u - (two + hcode).shl_vec(nbits);
    let prefix_idx = nbits.shl::<1>() + (hcode - two);
    let raw_code = (I32Vec::splat(d, 16 + ndirect as i32) + postfix)
        + prefix_idx.shl_vec(v_npostfix.bitcast::<i32>());

    let non_cache_code = is_direct.if_then_else(direct_code, raw_code);
    let non_cache_bits = is_direct.if_then_zero_else(raw_bits);

    // Lookup table from `(distance - d_k) + 4` in `1..=7` (`-3..=+3`) to short code:
    // upper nibble = `d0` `[8, 6, 4, 0, 5, 7, 9]`, lower nibble = `d1` `[14, 12, 10, 1, 11, 13, 15]`.
    let lut = U8Vec::load_dup128_array(
        d,
        &[
            0x00u8, 0x8e, 0x6c, 0x4a, 0x01, 0x5b, 0x7d, 0x9f, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    let (four, eight) = (I32Vec::splat(d, 4), I32Vec::splat(d, 8));
    let diff0 = (distance - d0) + four;
    let diff1 = (distance - d1) + four;
    let near0 = diff0.gt(zero) & diff0.lt(eight);
    let near1 = diff1.gt(zero) & diff1.lt(eight);
    let eq0 = distance.eq(d0);
    let eq1 = distance.eq(d1);
    let eq2 = distance.eq(d2);
    let eq3 = distance.eq(d3);

    // Ascending priority (`near1 < near0 < eq3 < eq2 < eq1 < eq0`) matches scalar tie-breaking.
    let s1 = I32Vec::splat(d, 0x0F)
        & lut
            .table_lookup_bytes_or_zero(diff1.bitcast::<u8>())
            .bitcast::<i32>();
    let s0 = lut
        .table_lookup_bytes_or_zero(diff0.bitcast::<u8>())
        .bitcast::<u32>()
        .shr::<4>()
        .bitcast::<i32>();
    let mut code = near1.if_then_else(s1, non_cache_code);
    code = near0.if_then_else(s0, code);
    code = eq3.if_then_else(I32Vec::splat(d, 3), code);
    code = eq2.if_then_else(two, code);
    code = eq1.if_then_else(one, code);
    code = eq0.if_then_else(zero, code);
    code = is_dict.if_then_else(non_cache_code, code);

    let any_short = is_dict.andnot((near0 | near1) | (eq2 | eq3));
    let bits = any_short.if_then_zero_else(non_cache_bits);

    code.bitcast::<u32>().store(sym_out);
    bits.bitcast::<u32>().store(bits_out);
}

/// Matches `d` (`1..=2^30`) against `ring` slots enabled in `valid_mask` (`bit k` = `ring[k]` valid).
#[inline(always)]
pub(crate) fn match_short_dist_code_masked(d: u32, ring: [u32; 4], valid_mask: u8) -> Option<u8> {
    for (sc, &rk) in ring.iter().enumerate() {
        if (valid_mask & (1u8 << sc)) != 0 && d == rk {
            return Some(sc as u8);
        }
    }
    let r0 = if (valid_mask & 1) != 0 {
        ring[0]
    } else {
        0xFFFF_FFF0
    };
    let r1 = if (valid_mask & 2) != 0 {
        ring[1]
    } else {
        0xFFFF_FFF0
    };
    Some(match_short_dist_d01(d, r0, r1)?.get())
}

/// Matches `d` (`1..=2^30`) against `ring = [d0, d1, d2, d3]`, returning an RFC 7932 short code `0..15`.
#[inline(always)]
pub(crate) fn match_short_dist_code(d: u32, ring: [u32; 4]) -> Option<u8> {
    match_short_dist_code_masked(d, ring, 0x0F)
}

/// Unpacks 16 interleaved `(even, odd)` `HuffmanCodeEntry::to_u32()` lanes and packs them into
/// 4 bounded `(nbits, bits)` quadwords (`16 -> 32 -> 64` variable shifts).
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
pub(crate) fn pack_even_odd_16<D: SimdDescriptor>(
    d: D,
    even: [u32; 8],
    odd: [u32; 8],
) -> ([BoundedUsize<64>; 4], [u64; 4]) {
    crate::constants::simd_step!(d.maybe_downgrade_256bit(), |d| {
        let step = U32Vec::<D::Descriptor256>::LEN;
        let mask16 = U32Vec::splat(d, 0x0000_FFFF);
        let mask32 = U64Vec::splat(d, 0x0000_0000_FFFF_FFFF);
        let (mut n, mut ba) = ([0u64; 4], [0u64; 4]);
        for (h, (e_c, o_c)) in even
            .chunks_exact(step)
            .zip(odd.chunks_exact(step))
            .enumerate()
        {
            let (h_even, h_odd) = (U32Vec::load(d, e_c), U32Vec::load(d, o_c));
            let nbits = h_odd.shl::<16>() | (mask16 & h_even);
            let bits = h_even.shr::<16>() | mask16.andnot(h_odd);

            let nbits_lo = mask16 & nbits;
            let nbits32 = nbits.shr::<16>() + nbits_lo;
            let bits32 = (mask16 & bits) | bits.shr::<16>().shl_vec(nbits_lo);

            let (nb32_64, b32_64) = (nbits32.bitcast::<u64>(), bits32.bitcast::<u64>());
            let nbits32_lo = mask32 & nb32_64;
            let nbits64 = nb32_64.shr::<32>() + nbits32_lo;
            let bits64 = (mask32 & b32_64) | b32_64.shr::<32>().shl_vec(nbits32_lo);
            nbits64.store(&mut n[h * (step / 2)..]);
            bits64.store(&mut ba[h * (step / 2)..]);
        }
        let [n0, n1, n2, n3] = n;
        (
            [
                bound64_from_u63(n0 as usize),
                bound64_from_u63(n1 as usize),
                bound64_from_u63(n2 as usize),
                bound64_from_u63(n3 as usize),
            ],
            ba,
        )
    })
}

#[inline(always)]
pub(crate) fn bound64_from_u63(nb: usize) -> BoundedUsize<64> {
    debug_assert!(nb <= 63);
    BoundedUsize::<63>::new_masked(nb).widen::<64>()
}

#[inline(always)]
pub(crate) fn pack_huff_extra(h: HuffmanCodeEntry, eb_len: u8, eb: u64) -> (usize, u64) {
    (
        usize::from(h.len + u16::from(eb_len)),
        u64::from(h.bits) | (eb << h.len),
    )
}

#[inline(always)]
pub(crate) fn pack_huff_extra_bounded(
    h: HuffmanCodeEntry,
    eb_len: u8,
    eb: u64,
) -> (BoundedUsize<64>, u64) {
    let (nb, b) = pack_huff_extra(h, eb_len, eb);
    (bound64_from_u63(nb), b)
}

#[inline(always)]
pub(crate) fn pack_entries_quad_bounded(
    [e0, e1, e2, e3]: [HuffmanCodeEntry; 4],
) -> (BoundedUsize<64>, u64) {
    let (l0, l1, l2, l3) = (
        e0.len as usize,
        e1.len as usize,
        e2.len as usize,
        e3.len as usize,
    );
    let l01 = l0 + l1;
    let l012 = l01 + l2;
    let bits = (e0.bits as u64)
        | ((e1.bits as u64) << l0)
        | ((e2.bits as u64) << l01)
        | ((e3.bits as u64) << l012);
    (bound64_from_u63(l012 + l3), bits)
}

#[inline(always)]
fn pack_quad_bounded(
    &[b0, b1, b2, b3]: &[u8; 4],
    lut: &[HuffmanCodeEntry; 256],
) -> (BoundedUsize<64>, u64) {
    pack_entries_quad_bounded([
        lut[b0 as usize],
        lut[b1 as usize],
        lut[b2 as usize],
        lut[b3 as usize],
    ])
}

#[inline(always)]
pub(crate) fn mask_huff_entry(e: HuffmanCodeEntry, keep: bool) -> HuffmanCodeEntry {
    let m = u16::MAX.wrapping_mul(u16::from(keep));
    HuffmanCodeEntry {
        len: e.len & m,
        bits: e.bits & m,
    }
}

#[inline(always)]
fn pack_quad_prefix_bounded(
    &[b0, b1, b2, b3]: &[u8; 4],
    len: usize,
    lut: &[HuffmanCodeEntry; 256],
) -> (BoundedUsize<64>, u64) {
    debug_assert!((1..=4).contains(&len));
    pack_entries_quad_bounded([
        lut[b0 as usize],
        mask_huff_entry(lut[b1 as usize], len >= 2),
        mask_huff_entry(lut[b2 as usize], len >= 3),
        mask_huff_entry(lut[b3 as usize], len >= 4),
    ])
}

#[inline(always)]
fn pack_lits_1_to_4_bounded(s: &[u8], lut: &[HuffmanCodeEntry; 256]) -> (BoundedUsize<64>, u64) {
    let Some((&b0, rest)) = s.split_first() else {
        return (BoundedUsize::constant::<0>(), 0);
    };
    let e0 = lut[b0 as usize];
    let (mut nb, mut b) = (e0.len as usize, e0.bits as u64);
    for &byte in rest {
        let e = lut[byte as usize];
        b |= (e.bits as u64) << nb;
        nb += e.len as usize;
    }
    (bound64_from_u63(nb), b)
}

#[inline(always)]
pub(crate) fn emit_batch1_slice<'c, T>(
    cur: &mut BitStreamCursor<'_, '_>,
    items: &'c [T],
    mut f: impl FnMut(&'c T) -> (BoundedUsize<64>, u64),
) {
    match cur.try_batch_iter::<1, _>(items.iter()) {
        Ok(mut batch) => {
            while let Some((item, slot)) = batch.next_slot() {
                let (nb, b) = f(item);
                slot.put([nb], [b]);
            }
        }
        Err(iter) => {
            for item in iter {
                let (nb, b) = f(item);
                cur.put_bounded(nb, b);
            }
        }
    }
}

macro_rules! with_detached {
    ($cur:expr, |$d:ident| $body:expr) => {{
        let mut $d = ($cur).detach();
        $body;
    }};
}
pub(crate) use with_detached;

#[inline(always)]
fn emit_literals_scalar(
    slice: &[u8],
    lut: &[HuffmanCodeEntry; 256],
    cur: &mut BitStreamCursor<'_, '_>,
) {
    let (quads, rem) = slice.as_chunks::<4>();
    emit_batch1_slice(cur, quads, |q| pack_quad_bounded(q, lut));
    if !rem.is_empty() {
        let (nb, b) = pack_lits_1_to_4_bounded(rem, lut);
        cur.put_bounded(nb, b);
    }
}

#[cold]
#[inline(never)]
fn emit_literals_slow(
    slice: &[u8],
    lut: &[HuffmanCodeEntry; 256],
    cur: &mut BitStreamCursor<'_, '_>,
) {
    emit_literals_scalar(slice, lut, cur);
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn emit_literals_simd_core<D: SimdDescriptor>(
    d: D,
    slice: &[u8],
    lut: &[HuffmanCodeEntry; 256],
    cur: &mut BitStreamCursor<'_, '_>,
) {
    crate::constants::simd_step!(d, |d| {
        let mut local = cur.detach();
        let rem = if slice.len() >= 16 {
            let (chunks, rem) = slice.as_chunks::<16>();
            let Ok(mut batch) = local.try_batch_iter::<4, _>(chunks.iter()) else {
                drop(local);
                emit_literals_slow(slice, lut, cur);
                return;
            };
            while let Some((c16, slot)) = batch.next_slot() {
                let (na, ba) = pack_even_odd_16(
                    d,
                    [
                        lut[c16[0] as usize].to_u32(),
                        lut[c16[2] as usize].to_u32(),
                        lut[c16[4] as usize].to_u32(),
                        lut[c16[6] as usize].to_u32(),
                        lut[c16[8] as usize].to_u32(),
                        lut[c16[10] as usize].to_u32(),
                        lut[c16[12] as usize].to_u32(),
                        lut[c16[14] as usize].to_u32(),
                    ],
                    [
                        lut[c16[1] as usize].to_u32(),
                        lut[c16[3] as usize].to_u32(),
                        lut[c16[5] as usize].to_u32(),
                        lut[c16[7] as usize].to_u32(),
                        lut[c16[9] as usize].to_u32(),
                        lut[c16[11] as usize].to_u32(),
                        lut[c16[13] as usize].to_u32(),
                        lut[c16[15] as usize].to_u32(),
                    ],
                );
                slot.put::<4>(na, ba);
            }
            rem
        } else {
            slice
        };
        if !rem.is_empty() {
            let Some(slot) = local.try_slot::<4>() else {
                drop(local);
                emit_literals_slow(rem, lut, cur);
                return;
            };
            let (quads, tail) = rem.as_chunks::<4>();
            let (nt, bt) = pack_lits_1_to_4_bounded(tail, lut);
            match quads {
                [] => slot.put([nt], [bt]),
                [q0] => {
                    let (n0, b0) = pack_quad_bounded(q0, lut);
                    slot.put([n0, nt], [b0, bt]);
                }
                [q0, q1] => {
                    let ((n0, b0), (n1, b1)) =
                        (pack_quad_bounded(q0, lut), pack_quad_bounded(q1, lut));
                    slot.put([n0, n1, nt], [b0, b1, bt]);
                }
                [q0, q1, q2, ..] => {
                    let ((n0, b0), (n1, b1), (n2, b2)) = (
                        pack_quad_bounded(q0, lut),
                        pack_quad_bounded(q1, lut),
                        pack_quad_bounded(q2, lut),
                    );
                    slot.put([n0, n1, n2, nt], [b0, b1, b2, bt]);
                }
            }
        }
    });
}

#[inline(always)]
pub(crate) fn emit_literals_mode<D: SimdDescriptor, const DETACH: bool>(
    d: D,
    slice: &[u8],
    lut: &[HuffmanCodeEntry; 256],
    cur: &mut BitStreamCursor<'_, '_>,
) {
    if D::IS_EMULATED {
        if DETACH {
            with_detached!(cur, |dc| emit_literals_scalar(slice, lut, &mut dc));
        } else {
            emit_literals_scalar(slice, lut, cur);
        }
    } else if DETACH {
        with_detached!(cur, |dc| emit_literals_simd_core(d, slice, lut, &mut dc));
    } else {
        emit_literals_simd_core(d, slice, lut, cur);
    }
}

#[inline(always)]
pub(crate) fn emit_literals<D: SimdDescriptor>(
    d: D,
    slice: &[u8],
    lut: &[HuffmanCodeEntry; 256],
    cur: &mut BitStreamCursor<'_, '_>,
) {
    emit_literals_mode::<D, false>(d, slice, lut, cur);
}

#[inline(always)]
pub(crate) fn emit_cmd_no_lits(
    cur: &mut BitStreamCursor<'_, '_>,
    (iac_nb, iac_b): (BoundedUsize<64>, u64),
    opt_dist: Option<(BoundedUsize<64>, u64)>,
) {
    match opt_dist {
        Some((d_nb, d_b)) => cur.put_batch([iac_nb, d_nb], [iac_b, d_b]),
        None => cur.put_bounded(iac_nb, iac_b),
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_cmd_and_lits<const DETACH: bool, const N: usize, D: SimdDescriptor>(
    d: D,
    cur: &mut BitStreamCursor<'_, '_>,
    prefix: &[u8],
    pfx: Option<BoundedPrefix<'_, u8, N>>,
    (lit_start, lit_len): (usize, usize),
    lit_lut: &[HuffmanCodeEntry; 256],
    (iac_nb, iac_b): (BoundedUsize<64>, u64),
    opt_dist: Option<(BoundedUsize<64>, u64)>,
) {
    const { assert!(N >= 8) };
    macro_rules! emit_q {
        ([$(($ln:expr, $lb:expr)),+]) => {
            match opt_dist {
                Some((dn, db)) => cur.put_batch([iac_nb, $($ln),+, dn], [iac_b, $($lb),+, db]),
                None => cur.put_batch([iac_nb, $($ln),+], [iac_b, $($lb),+]),
            }
        };
    }
    if lit_len == 0 {
        return emit_cmd_no_lits(cur, (iac_nb, iac_b), opt_dist);
    }
    if lit_len <= 8 {
        if let Some(p) = pfx {
            if let Some(at_s) = p.cursor_at(lit_start) {
                if lit_len <= 4 {
                    let q0 = pack_quad_prefix_bounded(at_s.sub_array::<4, 0>(), lit_len, lit_lut);
                    emit_q!([(q0.0, q0.1)]);
                } else {
                    let q0 = pack_quad_bounded(at_s.sub_array::<4, 0>(), lit_lut);
                    let q1 =
                        pack_quad_prefix_bounded(at_s.sub_array::<4, 4>(), lit_len - 4, lit_lut);
                    emit_q!([(q0.0, q0.1), (q1.0, q1.1)]);
                }
                return;
            }
        }
        if lit_len <= 4 {
            debug_assert!(lit_start
                .checked_add(lit_len)
                .is_some_and(|end| end <= prefix.len()));
            if let Some(ls) = prefix.get(lit_start..lit_start + lit_len) {
                let q0 = pack_lits_1_to_4_bounded(ls, lit_lut);
                emit_q!([(q0.0, q0.1)]);
            }
            return;
        }
    }
    debug_assert!(lit_start
        .checked_add(lit_len)
        .is_some_and(|end| end <= prefix.len()));
    if let Some(ls) = prefix.get(lit_start..lit_start + lit_len) {
        cur.put_bounded(iac_nb, iac_b);
        emit_literals_mode::<D, DETACH>(d, ls, lit_lut, cur);
        if let Some((d_nb, d_b)) = opt_dist {
            cur.put_bounded(d_nb, d_b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact port of `BrotliCalculateDistanceCodeLimit` from C `libbrotli` (`common/constants.h`).
    fn c_brotli_distance_code_limit(max_distance: u32, npostfix: u32, ndirect: u32) -> (u32, u32) {
        let forbidden_distance = max_distance + 1;
        let offset = ((forbidden_distance - ndirect - 1) >> npostfix) + 4;
        let mut ndistbits = 0u32;
        let mut tmp = offset / 2;
        while tmp != 0 {
            ndistbits += 1;
            tmp >>= 1;
        }
        ndistbits -= 1;
        let half = (offset >> ndistbits) & 1;
        let group = (((ndistbits - 1) << 1) | half) - 1;
        let ndistbits = (group >> 1) + 1;
        let extra = (1u32 << ndistbits) - 1;
        let start = ((1u32 << (ndistbits + 1)) - 4) + ((group & 1) << ndistbits);
        let postfix = (1u32 << npostfix) - 1;
        let max_alphabet_size = ((group << npostfix) | postfix) + ndirect + 16 + 1;
        let limit_max_distance = ((start + extra) << npostfix) + postfix + ndirect + 1;
        (max_alphabet_size, limit_max_distance)
    }

    #[test]
    fn test_max_dist_symbol_matches_c_libbrotlidec_across_all_64_pairs() {
        assert_eq!(max_dist_symbol(3, 32, true), 456);
        for np in 0..=3u8 {
            for k in 0..=15u8 {
                let nd = k << np;
                let (c_alpha, c_max_d) =
                    c_brotli_distance_code_limit(MAX_ALLOWED_DISTANCE as u32, np as u32, nd as u32);
                assert_eq!(
                    max_dist_symbol(np, nd, true),
                    c_alpha as usize,
                    "mismatch at (np={np}, nd={nd})"
                );
                let sym_ok = encode_raw_distance_params(c_max_d, np, nd).0 as u32;
                assert!(sym_ok < c_alpha, "(np={np}, nd={nd}) d={c_max_d:#x}");
                if c_max_d < MAX_ALLOWED_DISTANCE as u32 {
                    let sym_hi = encode_raw_distance_params(c_max_d + 1, np, nd).0 as u32;
                    assert!(sym_hi >= c_alpha, "(np={np}, nd={nd}) d={:#x}", c_max_d + 1);
                }
            }
        }
    }
}

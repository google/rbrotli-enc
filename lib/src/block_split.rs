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

//! 3-stage MDL block splitter and joint context clustering for `Q8..=Q12`:
//! 1. Micro-block JSD min-heap neighbor merge (`<= 384` macro-segments).
//! 2. Farthest-first JSD prototype seeding + Lloyd EM Huffman refinement (`<= K` types).
//! 3. $O(N_w \cdot K)$ Viterbi DP (`min1`/`min2` transition trick) + symbol-exact boundary polish,
//!    guarded against a bit-exact 1-block baseline (`HuffmanCode::bit_cost` + `ContextMap::bit_cost`).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::constants::{MAX_IAC, MAX_LIT};
use crate::context;
use crate::huffman::{ContextMap, HuffmanCode, HuffmanCodeEntry, MAX_HUFFMAN_ALPHABET};
use crate::map_to_sym::{
    copy_code_only, dist_alphabet_size, encode_iac, encode_raw_distance_params, max_dist_symbol,
};
use crate::metablock::{
    block_count_to_sym_and_bits, header_count_bit_cost, step_block_type_mtf, ContextMode,
    OptimalCommand, NUM_BLOCK_LEN_SYMBOLS,
};
use hugepage_buffer::HugePageBuf;

#[derive(Clone, Debug)]
pub(crate) struct BlockSplit {
    pub(crate) num_types: usize,
    pub(crate) types: Vec<u8>,
    pub(crate) lengths: Vec<usize>,
    pub(crate) type_counts: Vec<u32>,
    pub(crate) len_counts: [u32; NUM_BLOCK_LEN_SYMBOLS],
}

impl BlockSplit {
    pub(crate) fn single_block(total_len: usize) -> Self {
        let (types, lengths) = if total_len > 0 {
            (vec![0], vec![total_len])
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            num_types: 1,
            types,
            lengths,
            type_counts: Vec::new(),
            len_counts: [0; NUM_BLOCK_LEN_SYMBOLS],
        }
    }
}

/// Complete planned header & block-switch layout for one Brotli metablock.
pub(crate) struct MetablockPlan {
    pub(crate) npostfix: u8,
    pub(crate) ndirect: u8,
    pub(crate) lit_split: BlockSplit,
    pub(crate) iac_split: BlockSplit,
    pub(crate) dist_split: BlockSplit,
    pub(crate) context_modes: Vec<ContextMode>,
    pub(crate) lit_cmap: Vec<u8>,
    pub(crate) lit_tree_counts: Vec<[u32; MAX_LIT]>,
    pub(crate) iac_tree_counts: Vec<[u32; MAX_IAC]>,
    pub(crate) dist_cmap: Vec<u8>,
    pub(crate) dist_alpha: usize,
    pub(crate) dist_tree_counts: Vec<Vec<u32>>,
    pub(crate) exact_compressed_bits: u64,
}

impl MetablockPlan {
    pub(crate) fn uncompressed_sentinel(chunk_len: usize) -> Self {
        Self {
            npostfix: 0,
            ndirect: 0,
            lit_split: BlockSplit::single_block(chunk_len),
            iac_split: BlockSplit::single_block(0),
            dist_split: BlockSplit::single_block(0),
            context_modes: Vec::new(),
            lit_cmap: Vec::new(),
            lit_tree_counts: Vec::new(),
            iac_tree_counts: Vec::new(),
            dist_cmap: Vec::new(),
            dist_alpha: 64,
            dist_tree_counts: Vec::new(),
            exact_compressed_bits: (chunk_len as u64) * 8 + 1024,
        }
    }
}

/// Computes `type_counts`, `len_counts`, and the **exact** total bit cost of `BlockTypeInfo`.
fn populate_and_price_block_switches(split: &mut BlockSplit, hbuf: &mut [HuffmanCodeEntry]) -> u64 {
    if split.num_types <= 1 {
        split.type_counts.clear();
        split.len_counts = [0; NUM_BLOCK_LEN_SYMBOLS];
        return 1;
    }
    debug_assert!(split.types.len() >= split.num_types && split.types[0] == 0);
    split.type_counts.clear();
    split.type_counts.resize(split.num_types + 2, 0);
    split.len_counts = [0; NUM_BLOCK_LEN_SYMBOLS];

    let (first_sym, first_eb, _) = block_count_to_sym_and_bits(split.lengths[0]);
    split.len_counts[first_sym] += 1;
    let mut extra_bits = first_eb as u64;
    let (mut prev, mut second_prev) = (0usize, 1usize);
    for idx in 1..split.types.len() {
        let t = split.types[idx] as usize;
        debug_assert_ne!(t, prev);
        split.type_counts[step_block_type_mtf(t, split.num_types, &mut prev, &mut second_prev)] +=
            1;
        let (lsym, leb, _) = block_count_to_sym_and_bits(split.lengths[idx]);
        split.len_counts[lsym] += 1;
        extra_bits += leb as u64;
    }

    let type_bits = HuffmanCode::from_counts(&split.type_counts, 15, hbuf)
        .1
        .bit_cost(&split.type_counts);
    let count_bits = HuffmanCode::from_counts(&split.len_counts, 15, hbuf)
        .1
        .bit_cost(&split.len_counts);
    header_count_bit_cost(split.num_types as u64) as u64 + type_bits + count_bits + extra_bits
}

/// Runs $O(N_w \cdot K)$ 1D Viterbi DP (`min1`/`min2` transition trick) followed by
/// symbol-exact boundary polish (`±viterbi_win`).
fn viterbi_and_polish(
    total_len: usize,
    k_num: usize,
    viterbi_win: usize,
    hbuf: &mut [HuffmanCodeEntry],
    sym_cost_q4: impl Fn(usize, usize) -> u16,
) -> (BlockSplit, u64) {
    const SWITCH_PEN_Q4: u64 = 11 * 16;
    let num_win = total_len.div_ceil(viterbi_win);
    if k_num <= 1 || num_win <= 1 {
        return (BlockSplit::single_block(total_len), 1);
    }

    let mut emit = vec![0u64; k_num];
    let mut backptr = vec![0u8; num_win * k_num];
    let (mut dp_prev, mut dp_cur) = (vec![0u64; k_num], vec![0u64; k_num]);

    for w in 0..num_win {
        let (ws, we) = (w * viterbi_win, ((w + 1) * viterbi_win).min(total_len));
        for (k, slot) in emit.iter_mut().enumerate() {
            *slot = (ws..we).map(|i| sym_cost_q4(k, i) as u64).sum();
        }

        if w == 0 {
            dp_cur.copy_from_slice(&emit);
        } else {
            let (mut min1, mut min2, mut k_min1, mut k_min2) = (u64::MAX, u64::MAX, 0usize, 0usize);
            for (k, &v) in dp_prev.iter().enumerate() {
                if v < min1 {
                    (min2, k_min2, min1, k_min1) = (min1, k_min1, v, k);
                } else if v < min2 {
                    (min2, k_min2) = (v, k);
                }
            }
            for k in 0..k_num {
                let stay = dp_prev[k];
                let (best_other, src_k) = if k != k_min1 {
                    (min1, k_min1)
                } else {
                    (min2, k_min2)
                };
                let sw = best_other.saturating_add(SWITCH_PEN_Q4);
                let (base, prev_k) = if stay <= sw { (stay, k) } else { (sw, src_k) };
                dp_cur[k] = base + emit[k];
                backptr[w * k_num + k] = prev_k as u8;
            }
        }
        std::mem::swap(&mut dp_prev, &mut dp_cur);
    }

    let mut win_labels = vec![0u8; num_win];
    let mut cur_k = (0..k_num).min_by_key(|&k| dp_prev[k]).unwrap_or(0);
    for w in (0..num_win).rev() {
        win_labels[w] = cur_k as u8;
        cur_k = backptr[w * k_num + cur_k] as usize;
    }

    let mut runs: Vec<(u8, usize, usize)> = Vec::new();
    for (w, &lbl) in win_labels.iter().enumerate() {
        let (ws, we) = (w * viterbi_win, ((w + 1) * viterbi_win).min(total_len));
        if let Some(last) = runs.last_mut().filter(|last| last.0 == lbl) {
            last.2 = we;
        } else {
            runs.push((lbl, ws, we));
        }
    }
    if runs.len() <= 1 {
        return (BlockSplit::single_block(total_len), 1);
    }

    for r_idx in 0..(runs.len() - 1) {
        let (k_l, k_r) = (runs[r_idx].0 as usize, runs[r_idx + 1].0 as usize);
        let b0 = runs[r_idx].2;
        let min_b = (runs[r_idx].1 + 1).max(b0.saturating_sub(viterbi_win));
        let max_b = (runs[r_idx + 1].2 - 1).min(b0 + viterbi_win);
        if min_b > max_b {
            continue;
        }
        let (mut cur_delta, mut best_delta, mut best_b) = (0i64, 0i64, min_b);
        for p in min_b..max_b {
            cur_delta += (sym_cost_q4(k_l, p) as i64) - (sym_cost_q4(k_r, p) as i64);
            if cur_delta < best_delta {
                (best_delta, best_b) = (cur_delta, p + 1);
            }
        }
        runs[r_idx].2 = best_b;
        runs[r_idx + 1].1 = best_b;
    }

    let (mut types, lengths): (Vec<u8>, Vec<usize>) =
        runs.into_iter().map(|(l, s, e)| (l, e - s)).unzip();
    let actual_types = context::canonicalize_cmap_ids(&mut types, None);
    if actual_types <= 1 {
        return (BlockSplit::single_block(total_len), 1);
    }
    let mut out_split = BlockSplit {
        num_types: actual_types,
        types,
        lengths,
        type_counts: Vec::new(),
        len_counts: [0; NUM_BLOCK_LEN_SYMBOLS],
    };
    let sw = populate_and_price_block_switches(&mut out_split, hbuf);
    (out_split, sw)
}

fn fill_symbol_cost_q4(
    counts: &[u32],
    floor_q4: u16,
    out_q4: &mut [u16],
    hbuf: &mut [HuffmanCodeEntry],
) {
    crate::huffman::fill_smoothed_symbol_costs::<4>(
        counts,
        (floor_q4, 4, 8),
        out_q4,
        hbuf,
        |c, total| {
            let p = (c as f32) * (1.0f32 / (total as f32));
            (((127i32 << 4) - ((p.to_bits() >> 19) as i32)).max(4)) as u32
        },
    );
}

fn build_cost_tables_q4(
    flat: &[u32],
    alpha: usize,
    hbuf: &mut [HuffmanCodeEntry],
) -> Vec<Vec<u16>> {
    flat.chunks_exact(alpha)
        .map(|c| {
            let mut tbl = vec![14 * 16u16; alpha];
            fill_symbol_cost_q4(c, 14 * 16, &mut tbl, hbuf);
            tbl
        })
        .collect()
}

#[inline]
fn nearest_cost_table(nz: &[(u16, u32)], tbls: &[Vec<u16>]) -> usize {
    tbls.iter()
        .enumerate()
        .min_by_key(|(_, t)| {
            nz.iter()
                .map(|&(s, cnt)| (cnt as u64) * (t[s as usize] as u64))
                .sum::<u64>()
        })
        .map_or(0, |(k, _)| k)
}

fn price_flat_trees(flat: &[u32], alpha: usize, hbuf: &mut [HuffmanCodeEntry]) -> u64 {
    flat.chunks_exact(alpha)
        .map(|s| HuffmanCode::from_counts(s, 15, hbuf).1.bit_cost(s))
        .sum()
}

fn price_cmap_and_flat(
    cmap: &[u8],
    flat: &[u32],
    alpha: usize,
    hbuf: &mut [HuffmanCodeEntry],
) -> u64 {
    let nt = flat.len() / alpha;
    let tree_bits = price_flat_trees(flat, alpha, hbuf);
    if nt == 1 {
        1 + tree_bits
    } else {
        header_count_bit_cost(nt as u64) as u64
            + ContextMap::new(cmap).bit_cost(nt) as u64
            + tree_bits
    }
}

fn count_split_syms_flat(split: &BlockSplit, syms: &[u16], alpha: usize, out_flat: &mut [u32]) {
    let mut idx = 0usize;
    for (&bt, &blen) in split.types.iter().zip(split.lengths.iter()) {
        let dst = &mut out_flat[(bt as usize) * alpha..(bt as usize + 1) * alpha];
        for &s in &syms[idx..idx + blen] {
            dst[s as usize] += 1;
        }
        idx += blen;
    }
    debug_assert_eq!(idx, syms.len());
}

use context::add_hist_slice as add_hist_row;

/// Propagates empty rows in `cmap`, canonicalizes IDs in order of first appearance, and rebuilds
/// flat-stride cluster histograms `(cl_h, cl_t)`.
fn rebuild_clusters_from_cmap(
    hists: &[u32],
    totals: &[u32],
    alpha: usize,
    cmap: &mut [u8],
) -> (Vec<u32>, Vec<u32>) {
    for i in 0..totals.len() {
        if totals[i] == 0 {
            cmap[i] = if i > 0 { cmap[i - 1] } else { 0 };
        }
    }
    let num_c = context::canonicalize_cmap_ids(cmap, totals.iter().position(|&t| t > 0));
    let (mut cl_h, mut cl_t) = (vec![0u32; num_c * alpha], vec![0u32; num_c]);
    for (i, (&t, &cid)) in totals.iter().zip(cmap.iter()).enumerate() {
        if t > 0 {
            let c = cid as usize;
            cl_t[c] += t;
            add_hist_row(
                &mut cl_h[c * alpha..(c + 1) * alpha],
                &hists[i * alpha..(i + 1) * alpha],
            );
        }
    }
    (cl_h, cl_t)
}

/// Shared Lloyd / EM refinement over flat-stride histograms using Q4 Huffman code-length tables.
#[allow(clippy::too_many_arguments)]
fn lloyd_refine_flat(
    hists: &[u32],
    totals: &[u32],
    alpha: usize,
    rounds: usize,
    mut cl_h: Vec<u32>,
    mut cl_t: Vec<u32>,
    mut cmap: Vec<u8>,
    hbuf: &mut [HuffmanCodeEntry],
    mut on_step: impl FnMut(&[u32], &[u8], &mut [HuffmanCodeEntry]),
) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
    let mut nz_buf = vec![(0u16, 0u32); alpha];
    for _ in 0..rounds {
        if cl_t.len() < 2 {
            break;
        }
        let tbls = build_cost_tables_q4(&cl_h, alpha, hbuf);
        let mut raw_map = vec![0u8; totals.len()];
        for (hi, &tot) in totals.iter().enumerate() {
            if tot == 0 {
                continue;
            }
            let mut nz_len = 0usize;
            for (b, &cnt) in hists[hi * alpha..(hi + 1) * alpha].iter().enumerate() {
                if cnt != 0 {
                    nz_buf[nz_len] = (b as u16, cnt);
                    nz_len += 1;
                }
            }
            raw_map[hi] = nearest_cost_table(&nz_buf[..nz_len], &tbls) as u8;
        }
        let (next_h, next_t) = rebuild_clusters_from_cmap(hists, totals, alpha, &mut raw_map);
        let unchanged = raw_map == cmap;
        (cl_h, cl_t, cmap) = (next_h, next_t, raw_map);
        if cl_t.len() < 2 {
            break;
        }
        on_step(&cl_h, &cmap, hbuf);
        if unchanged {
            break;
        }
    }
    (cl_h, cl_t, cmap)
}

#[derive(Clone, Copy)]
struct SplitSpec(usize, usize, usize, i32);

fn split_symbol_stream(syms: &[u16], spec: SplitSpec, hbuf: &mut [HuffmanCodeEntry]) -> BlockSplit {
    let SplitSpec(alpha, max_types, micro_size, mdl_gain) = spec;
    let (n, viterbi_win) = (syms.len(), micro_size / 4);
    if n < micro_size * 2 || max_types <= 1 || alpha == 0 {
        return BlockSplit::single_block(n);
    }

    // --- Stage 1: Micro-block partition & JSD min-heap neighbor merge ---
    let num_micro = n.div_ceil(micro_size);
    let mut seg_hists = vec![0u32; num_micro * alpha];
    let mut seg_totals = vec![0u32; num_micro];
    let mut prev_seg: Vec<usize> = (0..num_micro).map(|m| m.wrapping_sub(1)).collect();
    let mut next_seg: Vec<usize> = (0..num_micro)
        .map(|m| if m + 1 < num_micro { m + 1 } else { usize::MAX })
        .collect();
    let mut ver = vec![0u32; num_micro];

    for m in 0..num_micro {
        let (s, e) = (m * micro_size, ((m + 1) * micro_size).min(n));
        let h = &mut seg_hists[m * alpha..(m + 1) * alpha];
        for &sym in &syms[s..e] {
            h[sym as usize] += 1;
        }
        seg_totals[m] = (e - s) as u32;
    }

    let make_edge = |l: usize, r: usize, sh: &[u32], st: &[u32], v: &[u32]| {
        let cost = context::excess_jsd_slice(
            &sh[l * alpha..(l + 1) * alpha],
            st[l],
            &sh[r * alpha..(r + 1) * alpha],
            st[r],
        );
        Reverse((cost, l, r, v[l], v[r]))
    };

    let mut heap = BinaryHeap::with_capacity(num_micro * 2);
    for m in 0..(num_micro - 1) {
        heap.push(make_edge(m, m + 1, &seg_hists, &seg_totals, &ver));
    }

    let mut active_segs = num_micro;
    while let Some(Reverse((cost, l, r, vl, vr))) = heap.pop() {
        if ver[l] != vl || ver[r] != vr {
            continue;
        }
        if cost > 24 && active_segs <= 384 {
            break;
        }
        let (left_part, right_part) = seg_hists.split_at_mut(r * alpha);
        add_hist_row(
            &mut left_part[l * alpha..(l + 1) * alpha],
            &right_part[..alpha],
        );
        seg_totals[l] += seg_totals[r];
        ver[r] = u32::MAX;
        ver[l] += 1;
        active_segs -= 1;

        let nr = next_seg[r];
        next_seg[l] = nr;
        if nr != usize::MAX {
            prev_seg[nr] = l;
        }
        if prev_seg[l] != usize::MAX {
            heap.push(make_edge(prev_seg[l], l, &seg_hists, &seg_totals, &ver));
        }
        if nr != usize::MAX {
            heap.push(make_edge(l, nr, &seg_hists, &seg_totals, &ver));
        }
    }
    if active_segs <= 1 {
        return BlockSplit::single_block(n);
    }

    // --- Stage 2: Farthest-first JSD prototype seeding + Lloyd EM refinement ---
    let mut macro_flat = Vec::with_capacity(active_segs * alpha);
    let mut macro_tots = Vec::with_capacity(active_segs);
    let mut cur = 0usize;
    while cur != usize::MAX {
        macro_flat.extend_from_slice(&seg_hists[cur * alpha..(cur + 1) * alpha]);
        macro_tots.push(seg_totals[cur]);
        cur = next_seg[cur];
    }
    let m_cnt = macro_tots.len();

    let (proto_flat, proto_tots, proto_cm) = context::cluster_flat::<false>(
        &macro_flat,
        &macro_tots,
        alpha,
        max_types.min(m_cnt),
        mdl_gain,
        context::excess_jsd_slice,
        context::excess_jsd_slice,
    );
    if proto_tots.len() <= 1 {
        return BlockSplit::single_block(n);
    }
    let (proto_flat, proto_tots, _) = lloyd_refine_flat(
        &macro_flat,
        &macro_tots,
        alpha,
        2,
        proto_flat,
        proto_tots,
        proto_cm,
        hbuf,
        |_, _, _| {},
    );
    let k_num = proto_tots.len();
    if k_num <= 1 || n.div_ceil(viterbi_win) <= 1 {
        return BlockSplit::single_block(n);
    }
    let cost_tables_q4 = build_cost_tables_q4(&proto_flat, alpha, hbuf);

    // --- Stage 3: Global O(N_w * K) Viterbi DP + symbol-exact boundary polish ---
    viterbi_and_polish(n, k_num, viterbi_win, hbuf, |k, i| {
        cost_tables_q4[k][syms[i] as usize]
    })
    .0
}

#[inline]
fn rank_pos_ctx_modes_with(
    scratch: &mut context::CtxRankScratch,
    data: &[u8],
    pos: &[u32],
) -> [(ContextMode, u64); 4] {
    if pos.len() < 32 {
        context::ALL_CONTEXT_MODES.map(|m| (m, u64::MAX))
    } else {
        context::rank_sampled_ctx_modes_with::<8>(
            scratch,
            &context::ALL_CONTEXT_MODES,
            data,
            pos.len(),
            |i| pos[i] as usize,
        )
    }
}

#[inline]
fn rank_pos_ctx_modes(data: &[u8], pos: &[u32]) -> [(ContextMode, u64); 4] {
    let mut scratch = context::CtxRankScratch::new();
    rank_pos_ctx_modes_with(&mut scratch, data, pos)
}

#[inline]
fn fill_block_ctx_histograms_flat(
    data: &[u8],
    positions: &[u32],
    mode: ContextMode,
    out_flat: &mut [u32],
    out_totals: &mut [u32],
) {
    out_flat.fill(0);
    out_totals.fill(0);
    let (lut0, lut1) = context::context_luts(mode);
    for &sp_u32 in positions {
        let sp = sp_u32 as usize;
        let ctx = context::stream_byte_ctx(lut0, lut1, data, sp);
        out_flat[ctx * MAX_LIT + (data[sp] as usize)] += 1;
        out_totals[ctx] += 1;
    }
}

fn mdl_slice_gain(a: &[u32], ta: u32, b: &[u32], tb: u32) -> i32 {
    let raw = context::histogram_distance_slice(a, ta, b, tb);
    if raw <= 0 {
        return 0;
    }
    let (mut ka, mut kb) = (0u32, 0u32);
    for (&ca, &cb) in a.iter().zip(b) {
        ka += u32::from(ca != 0);
        kb += u32::from(cb != 0);
    }
    (raw - context::jsd_null_bias(a, b) - (ka.min(kb) as i32) * 2).max(0)
}

fn cluster_flat_mdl(
    hists: &[u32],
    totals: &[u32],
    max_clusters: usize,
    min_gain: i32,
) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
    context::cluster_flat::<true>(
        hists,
        totals,
        MAX_LIT,
        max_clusters,
        min_gain,
        mdl_slice_gain,
        context::excess_jsd_slice,
    )
}

/// Unified flat-stride histogram clusterer for both `64 * num_lit_types` literal contexts
/// (`is_lit_64ctx = true`, `effort in 8..=12`) and `4 * num_dist_types` distance contexts
/// (`is_lit_64ctx = false`, arbitrary `alpha`), pricing every candidate with exact
/// `ContextMap::bit_cost + HuffmanCode::bit_cost`.
fn optimize_flat_clustering(
    hists: &[u32],
    totals: &[u32],
    alpha: usize,
    max_trees: usize,
    effort: u8,
    (is_lit_64ctx, has_dict): (bool, bool),
    hbuf: &mut [HuffmanCodeEntry],
) -> (Vec<u32>, Vec<u8>, u64) {
    let n = totals.len();
    let mut single = vec![0u32; alpha];
    let mut grand_total = 0u64;
    for (i, &t) in totals.iter().enumerate() {
        if t > 0 {
            grand_total += t as u64;
            add_hist_row(&mut single, &hists[i * alpha..(i + 1) * alpha]);
        }
    }
    if grand_total == 0 {
        single[0] = 1;
    }
    let mut best_bits = price_cmap_and_flat(&[0], &single, alpha, hbuf);
    let (mut best_flat, mut best_cmap) = (single, vec![0u8; n]);
    if grand_total == 0 || max_trees <= 1 || n <= 1 {
        return (best_flat, best_cmap, best_bits);
    }

    let (thresholds, lloyd_rounds): (&[i32], usize) = if !is_lit_64ctx {
        (&[20, 40, 72, 120], 0)
    } else {
        match effort {
            12.. => (&[14, 28, 52, 88, 140, 210], 3),
            11 => (&[24, 52, 104, 180], 2),
            10 => (&[40, 80, 140], 0),
            9 => (&[48], 1),
            ..=8 => (&[32], 0),
        }
    };

    let stage1 = (is_lit_64ctx
        && n.is_multiple_of(64)
        && ((effort <= 8 && n > 64) || n > 1024 || (has_dict && effort <= 11 && n > 256)))
        .then(|| {
            let (cap, g) = if effort <= 8 {
                ((max_trees.div_ceil(n / 64) + 3).clamp(6, 12), 24)
            } else {
                (12, 20)
            };
            let (mut mh, mut mt, mut s1) = (Vec::new(), Vec::new(), vec![0usize; n]);
            for bt in 0..(n / 64) {
                let (lh, lt, lcm) = cluster_flat_mdl(
                    &hists[bt * 64 * MAX_LIT..(bt + 1) * 64 * MAX_LIT],
                    &totals[bt * 64..(bt + 1) * 64],
                    cap,
                    g,
                );
                let base = mt.len();
                for (c, &lc) in lcm.iter().enumerate() {
                    s1[bt * 64 + c] = base + (lc as usize);
                }
                mh.extend_from_slice(&lh);
                mt.extend_from_slice(&lt);
            }
            (mh, mt, s1)
        });
    let run_stage2 = |h: &[u32], t: &[u32], g: i32| {
        if is_lit_64ctx && effort <= 8 {
            cluster_flat_mdl(h, t, max_trees, g)
        } else {
            context::cluster_flat_jsd(h, t, alpha, max_trees, g)
        }
    };

    let mut best_seed: Option<(Vec<u32>, Vec<u32>, Vec<u8>)> = None;
    for &min_gain in thresholds {
        let (cl_h, cl_t, cm) = if let Some((mh, mt, s1)) = &stage1 {
            let (_, _, s2_cm) = run_stage2(mh, mt, min_gain);
            let mut cm: Vec<u8> = s1.iter().map(|&idx| s2_cm[idx]).collect();
            let (cl_h, cl_t) = rebuild_clusters_from_cmap(hists, totals, alpha, &mut cm);
            (cl_h, cl_t, cm)
        } else {
            run_stage2(hists, totals, min_gain)
        };
        if cl_t.len() > 1 && !cl_t.contains(&0) {
            let bits = price_cmap_and_flat(&cm, &cl_h, alpha, hbuf);
            if bits < best_bits {
                best_bits = bits;
                best_flat.clone_from(&cl_h);
                best_cmap.clone_from(&cm);
                if lloyd_rounds > 0 {
                    best_seed = Some((cl_h, cl_t, cm));
                }
            }
        }
    }

    if let Some((cl_h, cl_t, cmap)) = best_seed {
        lloyd_refine_flat(
            hists,
            totals,
            alpha,
            lloyd_rounds,
            cl_h,
            cl_t,
            cmap,
            hbuf,
            |ch, cm, hb| {
                let bits = price_cmap_and_flat(cm, ch, alpha, hb);
                if bits < best_bits {
                    best_bits = bits;
                    best_flat.clear();
                    best_flat.extend_from_slice(ch);
                    best_cmap.copy_from_slice(cm);
                }
            },
        );
    }

    (best_flat, best_cmap, best_bits)
}

fn prescreen_dist_params(
    raw_dists: &[(u8, u32)],
    raw_seen: usize,
    large_window: bool,
    two_ctx: bool,
    np: u8,
    nd: u8,
    counts: &mut [[u32; MAX_HUFFMAN_ALPHABET]; 2],
) -> u64 {
    let alpha = dist_alphabet_size(np, nd, large_window);
    let sym_limit = max_dist_symbol(np, nd, large_window);
    counts[0][16..alpha].fill(0);
    if two_ctx {
        counts[1][16..alpha].fill(0);
    }
    let (mut n0, mut n1, mut extra) = (0u32, 0u32, 0u64);
    for &(ctx, d) in raw_dists {
        let (s, nb, _) = encode_raw_distance_params(d, np, nd);
        if (s as usize) >= sym_limit {
            return u64::MAX;
        }
        let ci = usize::from(two_ctx && ctx != 0);
        counts[ci][s as usize] += 1;
        (n0, n1, extra) = (n0 + (1 - ci as u32), n1 + ci as u32, extra + nb as u64);
    }
    let mut entropy_fp16 = extra << 16;
    let (mut used_tot, mut span_hdr) = (0u64, 0u64);
    for (ci, n) in [(0, n0), (1, n1)] {
        if n == 0 {
            continue;
        }
        let (mut sym_fp16, mut max_sym) = (0u64, 16usize);
        for (s, &c) in counts[ci][16..alpha].iter().enumerate() {
            if c > 0 {
                used_tot += 1;
                max_sym = 16 + s;
                sym_fp16 += context::xlog2x_fp16(c);
            }
        }
        entropy_fp16 += context::xlog2x_fp16(n).saturating_sub(sym_fp16);
        span_hdr += ((max_sym - 16) as u64) / 4;
    }
    if raw_seen > raw_dists.len() {
        entropy_fp16 =
            (entropy_fp16 + used_tot * 47_274) * (raw_seen as u64) / (raw_dists.len() as u64);
    }
    let hdr_bits = if two_ctx {
        used_tot * 4 + span_hdr
    } else {
        used_tot * 6
    };
    entropy_fp16 + (hdr_bits << 16)
}

/// Fast 15-candidate sampled entropy selector for `Q6..=Q9` unsplit metablocks using caller scratch.
pub(crate) fn select_distance_params_from_samples_with_scratch(
    samples: &[(u8, u32)],
    raw_seen: usize,
    max_raw_d: u32,
    large_window: bool,
    counts: &mut [[u32; MAX_HUFFMAN_ALPHABET]; 2],
) -> (u8, u8) {
    if raw_seen < 48 || samples.len() < 24 {
        return (0, 0);
    }
    #[rustfmt::skip]
    const CANDIDATES: [(u8, u8); 15] = [
        (0, 0), (0, 4), (0, 8), (0, 12), (0, 15),
        (1, 0), (1, 4), (1, 8), (1, 16), (1, 30),
        (2, 0), (2, 8), (2, 16), (2, 32), (2, 60),
    ];
    // Evaluating `encode_raw_distance_params` only at `max_raw_d` relies on `np <= 2`
    // (at `np == 3`, symbol indices are non-monotonic near `2^30`, e.g. `(3, 32)`).
    const {
        let mut i = 0;
        while i < CANDIDATES.len() {
            assert!(CANDIDATES[i].0 <= 2);
            i += 1;
        }
    };
    let base_cost = prescreen_dist_params(samples, raw_seen, large_window, true, 0, 0, counts);
    let (mut best_cost, mut best_pair) = (base_cost, (0u8, 0u8));
    for &(np, nd) in &CANDIDATES[1..] {
        if large_window
            && max_raw_d > 0
            && (encode_raw_distance_params(max_raw_d, np, nd).0 as usize)
                >= max_dist_symbol(np, nd, true)
        {
            continue;
        }
        let c = prescreen_dist_params(samples, raw_seen, large_window, true, np, nd, counts);
        if c < best_cost {
            (best_cost, best_pair) = (c, (np, nd));
        }
    }
    if best_pair != (0, 0) && best_cost + (64 << 16) < base_cost {
        best_pair
    } else {
        (0, 0)
    }
}

/// Fast 15-candidate sampled entropy selector for `Q6..=Q9` unsplit metablocks.
#[cfg(test)]
pub(crate) fn select_distance_params_from_samples(
    samples: &[(u8, u32)],
    raw_seen: usize,
    max_raw_d: u32,
    large_window: bool,
) -> (u8, u8) {
    if raw_seen < 48 || samples.len() < 24 {
        return (0, 0);
    }
    let mut counts_buf = HugePageBuf::<[[u32; MAX_HUFFMAN_ALPHABET]; 2]>::new_zeroed(1);
    select_distance_params_from_samples_with_scratch(
        samples,
        raw_seen,
        max_raw_d,
        large_window,
        &mut counts_buf[0],
    )
}

/// Full-grid prescreen -> top-K exact 4-context pricing for `Q10..=Q12` metablocks.
fn select_optimal_distance_params(
    cmds: &[OptimalCommand],
    large_window: bool,
    effort: u8,
    has_dict: bool,
    hbuf: &mut [HuffmanCodeEntry],
) -> (u8, u8) {
    let mut raw_dists: Vec<(u8, u32)> = Vec::new();
    let mut short_counts = [[0u32; 16]; 4];
    for c in cmds {
        if c.emits_dist_sym() {
            let d_ctx = copy_code_only(c.copy_len).min(3) as u8;
            if c.dist_mode < 16 {
                short_counts[d_ctx as usize][c.dist_mode as usize] += 1;
            } else {
                raw_dists.push((d_ctx, c.dist));
            }
        }
    }
    if raw_dists.len() < 16 {
        return (0, 0);
    }
    let mut counts_buf = HugePageBuf::<[[u32; MAX_HUFFMAN_ALPHABET]; 2]>::new_zeroed(1);
    let counts = &mut counts_buf[0];
    let (mut cands, mut n_cands) = ([(0u64, 0u8, 0u8); 64], 0usize);
    let (max_np, k_step) = if effort >= 11 || has_dict {
        (3u8, 1usize)
    } else {
        (2u8, 2usize)
    };
    for np in 0..=max_np {
        for k in (0..15u8).step_by(k_step).chain([15]) {
            let nd = k << np;
            let score = prescreen_dist_params(
                &raw_dists,
                raw_dists.len(),
                large_window,
                false,
                np,
                nd,
                counts,
            );
            let mut j = n_cands;
            while j > 0 && cands[j - 1].0 > score {
                cands[j] = cands[j - 1];
                j -= 1;
            }
            cands[j] = (score, np, nd);
            n_cands += 1;
        }
    }
    let top_n = n_cands.min(match (effort, has_dict) {
        (12.., _) => 24,
        (11, _) => 10,
        (_, true) => 10,
        _ => 4,
    });
    if !cands[..top_n].iter().any(|&(_, np, nd)| np == 0 && nd == 0) {
        cands[top_n - 1] = (0, 0, 0);
    }

    let (mut best_pair, mut best_exact_bits) = ((0u8, 0u8), u64::MAX);
    let mut ctx_flat = Vec::with_capacity(4 * MAX_HUFFMAN_ALPHABET);
    'cand: for &(_, np, nd) in &cands[..top_n] {
        let alpha = dist_alphabet_size(np, nd, large_window);
        let sym_limit = max_dist_symbol(np, nd, large_window);
        ctx_flat.clear();
        ctx_flat.resize(4 * alpha, 0);
        let mut ctx_tots = [0u32; 4];
        for ctx in 0..4 {
            ctx_flat[ctx * alpha..ctx * alpha + 16].copy_from_slice(&short_counts[ctx]);
            ctx_tots[ctx] = short_counts[ctx].iter().sum();
        }
        let mut extra = 0u64;
        for &(d_ctx, d) in &raw_dists {
            let (s, eb, _) = encode_raw_distance_params(d, np, nd);
            if (s as usize) >= sym_limit {
                continue 'cand;
            }
            ctx_flat[(d_ctx as usize) * alpha + (s as usize)] += 1;
            ctx_tots[d_ctx as usize] += 1;
            extra += eb as u64;
        }
        let (_, _, tree_and_cmap_bits) =
            optimize_flat_clustering(&ctx_flat, &ctx_tots, alpha, 4, effort, (false, false), hbuf);
        if tree_and_cmap_bits + extra < best_exact_bits {
            (best_exact_bits, best_pair) = (tree_and_cmap_bits + extra, (np, nd));
        }
    }
    best_pair
}

#[derive(Clone, Copy)]
struct LitStream<'a> {
    data: &'a [u8],
    syms: &'a [u16],
    pos: &'a [u32],
}

fn unpack_lit_and_iac_streams(
    data: &[u8],
    mb_start: usize,
    mb_end: usize,
    commands: &[OptimalCommand],
    trailing_literals: u32,
) -> (Vec<u16>, Vec<u32>, Vec<u16>, u64) {
    let total_lits = commands
        .iter()
        .map(|c| c.insert_len as usize)
        .sum::<usize>()
        + (trailing_literals as usize);
    let mut lit_syms = Vec::with_capacity(total_lits);
    let mut lit_stream_pos = Vec::with_capacity(total_lits);
    let mut iac_syms = Vec::with_capacity(commands.len() + usize::from(trailing_literals > 0));
    let (mut iac_extra_bits_total, mut stream_pos) = (0u64, mb_start);

    let mut push_cmd = |ins_len: u32, copy_len: u32, implicit_d0: bool, adv_len: usize| {
        let ins_end = stream_pos + (ins_len as usize);
        if stream_pos < ins_end {
            lit_syms.extend(data[stream_pos..ins_end].iter().map(|&b| b as u16));
            lit_stream_pos.extend(stream_pos as u32..ins_end as u32);
        }
        let (iac_sym, iac_eb, _) = encode_iac(ins_len, copy_len, implicit_d0);
        iac_syms.push(iac_sym);
        iac_extra_bits_total += iac_eb as u64;
        stream_pos = ins_end + adv_len;
    };
    for &c in commands {
        push_cmd(
            c.insert_len,
            c.copy_len,
            c.is_implicit_d0(),
            c.out_len() as usize,
        );
    }
    if trailing_literals > 0 {
        push_cmd(trailing_literals, 4, false, 0);
    }
    debug_assert_eq!(stream_pos, mb_end);
    (lit_syms, lit_stream_pos, iac_syms, iac_extra_bits_total)
}

fn unpack_dist_streams(
    commands: &[OptimalCommand],
    npostfix: u8,
    ndirect: u8,
) -> (Vec<u16>, Vec<u8>, u64) {
    let mut dist_syms = Vec::with_capacity(commands.len());
    let mut dist_ctxs = Vec::with_capacity(commands.len());
    let mut dist_extra_bits_total = 0u64;
    for &cmd in commands {
        if cmd.emits_dist_sym() {
            let d_ctx = copy_code_only(cmd.copy_len).min(3) as u8;
            dist_ctxs.push(d_ctx);
            dist_syms.push(if cmd.dist_mode < 16 {
                cmd.dist_mode as u16
            } else {
                let (s, eb, _) = encode_raw_distance_params(cmd.dist, npostfix, ndirect);
                dist_extra_bits_total += eb as u64;
                s
            });
        }
    }
    (dist_syms, dist_ctxs, dist_extra_bits_total)
}

fn encode_iac_split(
    split: &BlockSplit,
    iac_syms: &[u16],
    hb: &mut [HuffmanCodeEntry],
) -> (Vec<[u32; MAX_IAC]>, u64) {
    let mut flat = vec![0u32; split.num_types * MAX_IAC];
    count_split_syms_flat(split, iac_syms, MAX_IAC, &mut flat);
    let bits = price_flat_trees(&flat, MAX_IAC, hb);
    (flat.as_chunks::<MAX_IAC>().0.to_vec(), bits)
}

fn encode_dist_split(
    split: &BlockSplit,
    dist_syms: &[u16],
    dist_ctxs: &[u8],
    dist_alpha: usize,
    max_dist_trees: usize,
    hb: &mut [HuffmanCodeEntry],
) -> ((Vec<u8>, Vec<Vec<u32>>), u64) {
    if dist_syms.is_empty() {
        let mut dummy = vec![0u32; dist_alpha];
        dummy[0] = 1;
        let bits = price_cmap_and_flat(&[0], &dummy, dist_alpha, hb);
        return ((vec![0u8; 4], vec![dummy]), bits);
    }
    let n_slots = split.num_types * 4;
    let (mut d_flat, mut d_tots, mut idx) =
        (vec![0u32; n_slots * dist_alpha], vec![0u32; n_slots], 0);
    for (&bt, &blen) in split.types.iter().zip(split.lengths.iter()) {
        for k in idx..(idx + blen) {
            let slot = (bt as usize) * 4 + (dist_ctxs[k] as usize);
            d_flat[slot * dist_alpha + (dist_syms[k] as usize)] += 1;
            d_tots[slot] += 1;
        }
        idx += blen;
    }
    let (best_flat, cmap, bits) = optimize_flat_clustering(
        &d_flat,
        &d_tots,
        dist_alpha,
        max_dist_trees,
        10,
        (false, false),
        hb,
    );
    let trees = best_flat
        .chunks_exact(dist_alpha)
        .map(<[u32]>::to_vec)
        .collect();
    ((cmap, trees), bits)
}

struct LitEnc {
    context_modes: Vec<ContextMode>,
    cmap: Vec<u8>,
    tree_counts: Vec<[u32; MAX_LIT]>,
}

fn encode_lit_split(
    lits: LitStream<'_>,
    split: &BlockSplit,
    max_lit_trees: usize,
    effort: u8,
    has_dict: bool,
    hb: &mut [HuffmanCodeEntry],
) -> (LitEnc, u64) {
    if lits.syms.is_empty() {
        let mut dummy = [0u32; MAX_LIT];
        dummy[0] = 1;
        return (
            LitEnc {
                context_modes: vec![ContextMode::UTF8],
                cmap: vec![0u8; 64],
                tree_counts: vec![dummy],
            },
            2 + price_cmap_and_flat(&[0], &dummy, MAX_LIT, hb),
        );
    }

    let num_bt = split.num_types;
    let (mut pos_by_bt, mut idx) = (vec![Vec::new(); num_bt], 0usize);
    for (&bt, &blen) in split.types.iter().zip(split.lengths.iter()) {
        pos_by_bt[bt as usize].extend_from_slice(&lits.pos[idx..idx + blen]);
        idx += blen;
    }

    let mut cmodes = Vec::with_capacity(num_bt);
    let mut ranked_by_bt = Vec::with_capacity(if effort >= 10 { num_bt } else { 0 });
    let mut ctx_flat = vec![0u32; num_bt * 64 * MAX_LIT];
    let mut ctx_tots = vec![0u32; num_bt * 64];
    let mut rank_scratch = context::CtxRankScratch::new();
    for (bt, pos) in pos_by_bt.iter().enumerate() {
        let ranked = rank_pos_ctx_modes_with(&mut rank_scratch, lits.data, pos);
        if effort >= 10 {
            ranked_by_bt.push(ranked);
        }
        cmodes.push(ranked[0].0);
        fill_block_ctx_histograms_flat(
            lits.data,
            pos,
            ranked[0].0,
            &mut ctx_flat[bt * 64 * MAX_LIT..(bt + 1) * MAX_LIT * 64],
            &mut ctx_tots[bt * 64..(bt + 1) * 64],
        );
    }

    let (mut best_flat, mut best_cmap, mut best_cbits) = optimize_flat_clustering(
        &ctx_flat,
        &ctx_tots,
        MAX_LIT,
        max_lit_trees,
        effort,
        (true, has_dict),
        hb,
    );

    if effort >= 10 {
        let is_q12 = effort >= 12;
        let pct = if is_q12 { 14 } else { 7 };
        let mut probes: Vec<(usize, ContextMode, u8)> = Vec::new();
        if num_bt == 1 && pos_by_bt[0].len() >= 128 {
            let r = &ranked_by_bt[0];
            let lim = r[0]
                .1
                .saturating_add((r[0].1 / 100).saturating_mul(pct))
                .saturating_add(64 << 16);
            let n_alt = if is_q12 { 4 } else { 2 };
            for &(m, sc) in r.iter().take(n_alt).skip(1) {
                if sc <= lim {
                    probes.push((0, m, effort));
                }
            }
        } else if num_bt > 1 && effort >= 11 {
            let mut bts: Vec<usize> = (0..num_bt)
                .filter(|&bt| {
                    let r = &ranked_by_bt[bt];
                    pos_by_bt[bt].len() >= 160
                        && r[1].1
                            <= r[0]
                                .1
                                .saturating_add((r[0].1 / 100).saturating_mul(pct))
                                .saturating_add(48 << 16)
                })
                .collect();
            bts.sort_by_key(|&bt| Reverse(pos_by_bt[bt].len()));
            let p_eff = if is_q12 { 11 } else { 9 };
            for &bt in bts.iter().take(if is_q12 { 6 } else { 3 }) {
                probes.push((bt, ranked_by_bt[bt][1].0, p_eff));
            }
        }
        if !probes.is_empty() {
            let (mut saved_h, mut saved_t) = (vec![0u32; 64 * MAX_LIT], [0u32; 64]);
            for (bt, alt_mode, p_eff) in probes {
                let (hr, tr) = (
                    bt * 64 * MAX_LIT..(bt + 1) * 64 * MAX_LIT,
                    bt * 64..(bt + 1) * 64,
                );
                saved_h.copy_from_slice(&ctx_flat[hr.clone()]);
                saved_t.copy_from_slice(&ctx_tots[tr.clone()]);
                fill_block_ctx_histograms_flat(
                    lits.data,
                    &pos_by_bt[bt],
                    alt_mode,
                    &mut ctx_flat[hr.clone()],
                    &mut ctx_tots[tr.clone()],
                );
                let (f, cm, cb) = optimize_flat_clustering(
                    &ctx_flat,
                    &ctx_tots,
                    MAX_LIT,
                    max_lit_trees,
                    p_eff,
                    (true, has_dict),
                    hb,
                );
                if cb < best_cbits {
                    (best_cbits, best_flat, best_cmap, cmodes[bt]) = (cb, f, cm, alt_mode);
                } else {
                    ctx_flat[hr].copy_from_slice(&saved_h);
                    ctx_tots[tr].copy_from_slice(&saved_t);
                }
            }
        }
    }

    (
        LitEnc {
            context_modes: cmodes,
            cmap: best_cmap,
            tree_counts: best_flat.as_chunks::<MAX_LIT>().0.to_vec(),
        },
        (2 * num_bt as u64) + best_cbits,
    )
}

struct StreamPlan<E> {
    split: BlockSplit,
    switch_bits: u64,
    content_bits: u64,
    enc: E,
}

impl<E> StreamPlan<E> {
    fn from_split(
        mut split: BlockSplit,
        hb: &mut [HuffmanCodeEntry],
        encode: impl FnOnce(&BlockSplit, &mut [HuffmanCodeEntry]) -> (E, u64),
    ) -> Self {
        let switch_bits = populate_and_price_block_switches(&mut split, hb);
        let (enc, content_bits) = encode(&split, hb);
        Self {
            split,
            switch_bits,
            content_bits,
            enc,
        }
    }

    fn eval_multi(
        cand: BlockSplit,
        hb: &mut [HuffmanCodeEntry],
        encode: impl FnOnce(&BlockSplit, &mut [HuffmanCodeEntry]) -> (E, u64),
    ) -> Option<Self> {
        (cand.num_types >= 2).then(|| Self::from_split(cand, hb, encode))
    }

    #[inline]
    fn total_bits(&self) -> u64 {
        self.switch_bits + self.content_bits
    }

    fn try_replace(&mut self, cand: Option<Self>) {
        if let Some(c) = cand.filter(|c| c.total_bits() < self.total_bits()) {
            *self = c;
        }
    }

    fn plan_aux(
        syms: &[u16],
        pre: Option<BlockSplit>,
        spec: SplitSpec,
        hb: &mut [HuffmanCodeEntry],
        mut encode: impl FnMut(&BlockSplit, &mut [HuffmanCodeEntry]) -> (E, u64),
    ) -> (Self, u64) {
        let mut plan = Self::from_split(BlockSplit::single_block(syms.len()), hb, &mut encode);
        let b1 = plan.total_bits();
        let c1 = pre.unwrap_or_else(|| split_symbol_stream(syms, spec, hb));
        plan.try_replace(Self::eval_multi(c1, hb, encode));
        (plan, b1)
    }
}

fn maybe_par4<A: Send, B: Send, C: Send, D: Send>(
    parallel: bool,
    hb: &mut [HuffmanCodeEntry],
    fa: impl FnOnce(&mut [HuffmanCodeEntry]) -> A,
    fb: impl FnOnce(&mut [HuffmanCodeEntry]) -> B + Send,
    fc: impl FnOnce(&mut [HuffmanCodeEntry]) -> C + Send,
    fd: impl FnOnce(&mut [HuffmanCodeEntry]) -> D + Send,
) -> (A, B, C, D) {
    if parallel && !cfg!(target_family = "wasm") {
        use std::sync::Mutex;
        let mb = Mutex::new(Some(fb));
        let mc = Mutex::new(Some(fc));
        let md = Mutex::new(Some(fd));
        std::thread::scope(|s| {
            macro_rules! try_spawn {
                ($slot:ident) => {
                    std::thread::Builder::new()
                        .spawn_scoped(s, || {
                            let f = $slot.lock().unwrap().take().unwrap();
                            f(&mut vec![HuffmanCodeEntry::default(); MAX_HUFFMAN_ALPHABET])
                        })
                        .ok()
                };
            }
            let hb_b = try_spawn!(mb);
            let hb_c = try_spawn!(mc);
            let hb_d = try_spawn!(md);
            let a = fa(hb);
            macro_rules! finish {
                ($handle:ident, $slot:ident) => {
                    match $handle {
                        Some(h) => h.join().unwrap(),
                        None => ($slot.lock().unwrap().take().unwrap())(hb),
                    }
                };
            }
            let b = finish!(hb_b, mb);
            let c = finish!(hb_c, mc);
            let d = finish!(hb_d, md);
            (a, b, c, d)
        })
    } else {
        (fa(hb), fb(hb), fc(hb), fd(hb))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PlanOpts {
    pub(crate) large_window: bool,
    pub(crate) fixed_dist: Option<(u8, u8)>,
    pub(crate) base_max_lit_trees: usize,
    pub(crate) effort: u8,
    pub(crate) num_threads: usize,
    pub(crate) has_dict: bool,
}

impl PlanOpts {
    #[cfg(test)]
    #[inline]
    pub(crate) const fn q11(large_window: bool, effort: u8, num_threads: usize) -> Self {
        Self::q11_with_dict(large_window, effort, num_threads, false)
    }

    #[inline]
    pub(crate) const fn q11_with_dict(
        large_window: bool,
        effort: u8,
        num_threads: usize,
        has_dict: bool,
    ) -> Self {
        Self {
            large_window,
            fixed_dist: None,
            base_max_lit_trees: 0,
            effort,
            num_threads,
            has_dict,
        }
    }
}

/// Unified `MetablockPlan` engine for both `Q8–Q9` (`fixed_dist = Some(..)`) and `Q10–Q12`
/// (`fixed_dist = None`, `1T == MT` deterministic).
pub(crate) fn try_plan_metablock(
    data: &[u8],
    mb_start: usize,
    mb_end: usize,
    commands: &[OptimalCommand],
    trailing_literals: u32,
    opts: PlanOpts,
) -> Option<MetablockPlan> {
    let PlanOpts {
        large_window,
        fixed_dist,
        base_max_lit_trees,
        effort,
        num_threads,
        has_dict,
    } = opts;
    let mb_len = mb_end - mb_start;
    let fast_only = fixed_dist.is_some();
    if fast_only && mb_len < 32_768 {
        return None;
    }
    assert!(mb_len >= 1);

    let (is_q11, is_q12) = (effort >= 11, effort >= 12);
    let mut hbuf = vec![HuffmanCodeEntry::default(); MAX_HUFFMAN_ALPHABET];

    // Rebase `data` to `mb_start.saturating_sub(2)` so literal positions fit in `u32`
    // (`<= 16 MiB + 2 << u32::MAX`) while preserving the 2-byte literal context lookbehind
    // `(p1, p2)` across arbitrary 64-bit `>= 4 GiB` stream offsets.
    let ctx_base = mb_start.saturating_sub(2);
    let mb_data = &data[ctx_base..mb_end];
    let (lit_syms, lit_stream_pos, iac_syms, iac_extra_bits) = unpack_lit_and_iac_streams(
        mb_data,
        mb_start - ctx_base,
        mb_end - ctx_base,
        commands,
        trailing_literals,
    );
    let lits = LitStream {
        data: mb_data,
        syms: &lit_syms,
        pos: &lit_stream_pos,
    };
    let (npostfix, ndirect) = fixed_dist.unwrap_or_else(|| {
        select_optimal_distance_params(commands, large_window, effort, has_dict, &mut hbuf)
    });
    let dist_alpha = dist_alphabet_size(npostfix, ndirect, large_window);
    let (dist_syms, dist_ctxs, dist_extra_bits) = unpack_dist_streams(commands, npostfix, ndirect);

    let (lit_max_t, lit_micro, lit_gain) = if fast_only {
        let s = (lit_syms.len() / if effort == 9 { 8_192 } else { 16_384 }).clamp(6, 36);
        (
            if effort == 9 { s.max(12) } else { s.min(32) },
            if effort == 9 { 512 } else { 1024 },
            if effort == 9 { 80 } else { 112 },
        )
    } else if is_q11 {
        (
            (lit_syms.len() / 2048).clamp(2, if is_q12 { 36 } else { 24 }),
            256,
            68,
        )
    } else if has_dict {
        ((lit_syms.len() / 2048).clamp(8, 20), 256, 72)
    } else {
        (8, 256, 72)
    };
    let lit_spec = SplitSpec(MAX_LIT, lit_max_t, lit_micro, lit_gain);
    let (iac_max_t, iac_micro, iac_gain) = if fast_only {
        (
            if effort == 9 { 8 } else { 4 },
            if effort == 9 { 256 } else { 512 },
            if effort == 9 { 120 } else { 144 },
        )
    } else if is_q11 {
        (if is_q12 { 32 } else { 24 }, 128, 112)
    } else if has_dict {
        (16, 128, 112)
    } else {
        (6, 128, 112)
    };
    let iac_spec = SplitSpec(MAX_IAC, iac_max_t, iac_micro, iac_gain);
    let dist_fine_cap = if is_q12 {
        24
    } else if is_q11 {
        16
    } else if has_dict {
        12
    } else {
        4
    };
    let dist_spec = if fast_only {
        if effort == 9 {
            SplitSpec(dist_alpha, 6, 256, 96)
        } else {
            SplitSpec(dist_alpha, 4, 512, 112)
        }
    } else {
        SplitSpec(dist_alpha, dist_fine_cap, 128, 68)
    };

    let (pre_lf, pre_ic, pre_dc) = if fast_only {
        let lf = split_symbol_stream(&lit_syms, lit_spec, &mut hbuf);
        let ic = split_symbol_stream(&iac_syms, iac_spec, &mut hbuf);
        let dc = split_symbol_stream(&dist_syms, dist_spec, &mut hbuf);
        if lf.num_types == 1 && ic.num_types == 1 && dc.num_types == 1 {
            return None;
        }
        (Some(lf), Some(ic), Some(dc))
    } else {
        (None, None, None)
    };

    let enc_lit = |sp: &BlockSplit, hb: &mut [HuffmanCodeEntry]| {
        let max_t = if fast_only {
            (base_max_lit_trees * sp.num_types).min(if effort == 9 { 160 } else { 144 })
        } else if is_q11 {
            64
        } else if has_dict {
            48
        } else {
            16
        };
        encode_lit_split(
            lits,
            sp,
            max_t,
            if fast_only { 8 } else { effort },
            has_dict,
            hb,
        )
    };
    let eval_lit_cand =
        |cand: BlockSplit, hb: &mut [HuffmanCodeEntry]| StreamPlan::eval_multi(cand, hb, enc_lit);

    let (mut lit_plan, fine_eval, ctx_eval, ((iac_plan, iac_1b), (dist_plan, dist_1b))) =
        maybe_par4(
            !fast_only && num_threads >= 2 && iac_syms.len() >= 512,
            &mut hbuf,
            |hb| StreamPlan::from_split(BlockSplit::single_block(lit_syms.len()), hb, enc_lit),
            |hb| {
                let cand = pre_lf.unwrap_or_else(|| split_symbol_stream(&lit_syms, lit_spec, hb));
                eval_lit_cand(cand, hb)
            },
            |hb| {
                if !fast_only && is_q11 && lit_syms.len() >= 1024 {
                    let mode = rank_pos_ctx_modes(lits.data, &lit_stream_pos)[0].0;
                    let (lut0, lut1) = context::context_luts(mode);
                    let ctx_syms: Vec<u16> = lits
                        .pos
                        .iter()
                        .zip(lits.syms)
                        .map(|(&sp, &b)| {
                            ((context::stream_byte_ctx(lut0, lut1, lits.data, sp as usize) >> 4)
                                as u16)
                                << 8
                                | b
                        })
                        .collect();
                    let max_t = (lit_syms.len() / 2048).clamp(2, if is_q12 { 24 } else { 16 });
                    let cand = split_symbol_stream(&ctx_syms, SplitSpec(1024, max_t, 512, 136), hb);
                    eval_lit_cand(cand, hb)
                } else {
                    None
                }
            },
            |hb| {
                let enc_iac =
                    |s: &BlockSplit, h: &mut [HuffmanCodeEntry]| encode_iac_split(s, &iac_syms, h);
                let iac = StreamPlan::plan_aux(&iac_syms, pre_ic, iac_spec, hb, enc_iac);

                let enc_dist = |s: &BlockSplit, h: &mut [HuffmanCodeEntry]| {
                    let nt = s.num_types;
                    let d_cap = if fast_only {
                        if nt == 1 {
                            2
                        } else {
                            (2 * nt).clamp(2, 6)
                        }
                    } else if is_q12 {
                        32
                    } else if is_q11 || has_dict {
                        16
                    } else {
                        8
                    };
                    encode_dist_split(s, &dist_syms, &dist_ctxs, dist_alpha, d_cap, h)
                };
                let dist = StreamPlan::plan_aux(&dist_syms, pre_dc, dist_spec, hb, enc_dist);
                (iac, dist)
            },
        );

    let single_total = lit_plan.total_bits() + iac_1b + dist_1b;
    lit_plan.try_replace(fine_eval);
    lit_plan.try_replace(ctx_eval);

    if !fast_only && is_q11 {
        let win = if is_q12 { 16 } else { 32 };
        for _ in 0..if is_q12 { 2 } else { 1 } {
            let num_bt = lit_plan.split.num_types;
            if num_bt < 2 || lit_syms.len() < win * 2 || lit_plan.enc.tree_counts.is_empty() {
                break;
            }
            let tcost =
                build_cost_tables_q4(lit_plan.enc.tree_counts.as_flattened(), MAX_LIT, &mut hbuf);
            use ContextMode::{Signed, LSB6, MSB6, UTF8};
            let luts = [LSB6, MSB6, UTF8, Signed].map(context::context_luts);
            let mode_mask = lit_plan.enc.context_modes[..num_bt]
                .iter()
                .fold(0u8, |m, &cm| m | (1 << (cm as u8)));
            let ctx_pos: Vec<[u8; 4]> = lits
                .pos
                .iter()
                .map(|&sp| {
                    std::array::from_fn(|m| {
                        if (mode_mask & (1 << m)) != 0 {
                            context::stream_byte_ctx(luts[m].0, luts[m].1, lits.data, sp as usize)
                                as u8
                        } else {
                            0
                        }
                    })
                })
                .collect();
            let (modes, cmap) = (&lit_plan.enc.context_modes, &lit_plan.enc.cmap);
            let (p_sp, p_sw) =
                viterbi_and_polish(lit_syms.len(), num_bt, win, &mut hbuf, |bt, i| {
                    let tid = cmap[bt * 64 + (ctx_pos[i][modes[bt] as usize] as usize)] as usize;
                    tcost[tid][lit_syms[i] as usize]
                });
            if p_sp.num_types < 2 {
                break;
            }
            let (p_enc, p_cbits) = enc_lit(&p_sp, &mut hbuf);
            if p_sw + p_cbits < lit_plan.total_bits() {
                lit_plan = StreamPlan {
                    split: p_sp,
                    switch_bits: p_sw,
                    content_bits: p_cbits,
                    enc: p_enc,
                };
            } else {
                break;
            }
        }
    }

    if fast_only {
        let multi_total = lit_plan.total_bits() + iac_plan.total_bits() + dist_plan.total_bits();
        if (lit_plan.split.num_types == 1
            && iac_plan.split.num_types == 1
            && dist_plan.split.num_types == 1)
            || multi_total + 128 >= single_total
        {
            return None;
        }
    }

    let mnibbles = u64::from(mb_len > (1 << 16)) + u64::from(mb_len > (1 << 20));
    let exact_compressed_bits = (26 + 4 * mnibbles)
        + lit_plan.total_bits()
        + iac_plan.total_bits()
        + iac_extra_bits
        + dist_plan.total_bits()
        + dist_extra_bits;
    Some(MetablockPlan {
        npostfix,
        ndirect,
        lit_split: lit_plan.split,
        iac_split: iac_plan.split,
        dist_split: dist_plan.split,
        context_modes: lit_plan.enc.context_modes,
        lit_cmap: lit_plan.enc.cmap,
        lit_tree_counts: lit_plan.enc.tree_counts,
        iac_tree_counts: iac_plan.enc,
        dist_cmap: dist_plan.enc.0,
        dist_alpha,
        dist_tree_counts: dist_plan.enc.1,
        exact_compressed_bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_symbol_stream_homogeneous_and_multi() {
        let mut hbuf = vec![HuffmanCodeEntry::default(); MAX_HUFFMAN_ALPHABET];
        let (homo_n, seg_n, spec) = if cfg!(miri) {
            (512, 256, SplitSpec(256, 16, 64, 32))
        } else {
            (4096, 2048, SplitSpec(256, 16, 256, 64))
        };
        let homo: Vec<u16> = (0..homo_n).map(|i| ((i * 13 + 7) & 15) as u16).collect();
        assert_eq!(split_symbol_stream(&homo, spec, &mut hbuf).num_types, 1);

        let mut multi = Vec::with_capacity(seg_n * 4);
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for base in [0u16, 128, 0, 200] {
            for _ in 0..seg_n {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                multi.push(base + (((rng >> 58) as u16) & 7));
            }
        }
        let s_multi = split_symbol_stream(&multi, spec, &mut hbuf);
        assert_eq!((s_multi.num_types, s_multi.types[0]), (3, 0));
        assert_eq!(s_multi.lengths.iter().sum::<usize>(), multi.len());
        assert!(s_multi.types.windows(2).all(|w| w[0] != w[1]));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_large_window_distance_params_respect_max_dist_symbol() {
        let mut hbuf = vec![HuffmanCodeEntry::default(); MAX_HUFFMAN_ALPHABET];
        for base_stride in [4u32, 8] {
            for extreme_d in [
                0x4000_0026u32,
                0x6000_0001,
                0x6000_0021,
                0x7FFF_FFF1,
                0x7FFF_FFFC,
            ] {
                let mut cmds: Vec<OptimalCommand> = (0..600u32)
                    .map(|i| {
                        let d = if base_stride == 8 {
                            if i % 2 == 0 {
                                25 + ((i / 2) % 8)
                            } else {
                                609 + ((i / 2) % 8) * 8
                            }
                        } else {
                            4 + (i % 16) * 4
                        };
                        OptimalCommand::new(
                            1,
                            if (i & 1) == 0 { 4 } else { 6 },
                            5,
                            d,
                            crate::metablock::DIST_MODE_RAW,
                        )
                    })
                    .collect();
                let to_samples = |cs: &[OptimalCommand]| -> (Vec<(u8, u32)>, u32) {
                    let s: Vec<_> = cs
                        .iter()
                        .map(|c| (u8::from(c.copy_len > 4), c.dist))
                        .collect();
                    let m = cs.iter().map(|c| c.dist).max().unwrap_or(0);
                    (s, m)
                };
                let (s0, m0) = to_samples(&cmds);
                assert_ne!(
                    select_distance_params_from_samples(&s0, s0.len(), m0, true),
                    (0, 0)
                );
                if base_stride == 8 {
                    assert_eq!(
                        select_optimal_distance_params(&cmds, true, 12, false, &mut hbuf),
                        (3, 32)
                    );
                }

                cmds.push(OptimalCommand::new(
                    1,
                    5,
                    5,
                    extreme_d,
                    crate::metablock::DIST_MODE_STATIC_DICT,
                ));
                let (s1, m1) = to_samples(&cmds);
                for effort in [6u8, 10, 11, 12] {
                    let (np, nd) = if effort < 10 {
                        select_distance_params_from_samples(&s1, s1.len(), m1, true)
                    } else {
                        select_optimal_distance_params(&cmds, true, effort, false, &mut hbuf)
                    };
                    if extreme_d > 0x6000_0000 {
                        assert_ne!((np, nd), (3, 32));
                    }
                    for c in &cmds {
                        let s = encode_raw_distance_params(c.dist, np, nd).0 as usize;
                        assert!(
                            s < max_dist_symbol(np, nd, true),
                            "stride={base_stride} effort={effort} d={:#x} selected ({np}, {nd}) -> sym={s} >= {}",
                            c.dist,
                            max_dist_symbol(np, nd, true)
                        );
                    }
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
    #[test]
    fn test_metablock_plan_and_emit_across_4gib_boundary() {
        use crate::metablock::{self, test_helpers::decompress_brotli, write_compressed_metablock};
        use lsb_bitwriter::BitWriter;

        const TWO_32: usize = 1usize << 32;
        // Demand-zeroed virtual mapping (`calloc` / `MAP_ANONYMOUS`) faults only the touched 16 KiB
        // around `2^32` while exercising true 64-bit `mb_start..mb_end` straddling and `>= 2^32`.
        let mut data = vec![0u8; TWO_32 + 8192];
        for (i, slot) in data[(TWO_32 - 4096)..(TWO_32 + 8192)]
            .iter_mut()
            .enumerate()
        {
            let idx = (TWO_32 - 4096) + i;
            *slot =
                b"High64BitOffsetBrotliMetablockContextTest! "[idx % 43] ^ ((idx >> 8) as u8 & 7);
        }

        for (mb_start, mb_end) in [(TWO_32 - 2048, TWO_32 + 2048), (TWO_32, TWO_32 + 4096)] {
            let mb_len = (mb_end - mb_start) as u32;
            let plan = try_plan_metablock(
                &data,
                mb_start,
                mb_end,
                &[],
                mb_len,
                PlanOpts::q11(false, 12, 2),
            )
            .unwrap();
            // Compare against an identical metablock placed at low offset `2..2 + mb_len` with the
            // same 2-byte literal context prefix `(data[mb_start - 2], data[mb_start - 1])`.
            let low_slice = &data[mb_start - 2..mb_end];
            let low_plan = try_plan_metablock(
                low_slice,
                2,
                2 + mb_len as usize,
                &[],
                mb_len,
                PlanOpts::q11(false, 12, 1),
            )
            .unwrap();
            assert_eq!(plan.exact_compressed_bits, low_plan.exact_compressed_bits);

            let mut out = vec![0u8; 16_384];
            let mut bw = BitWriter::new(&mut out);
            metablock::write_window_bits(24, false, &mut bw);
            // Prepend a 2-byte uncompressed metablock carrying the exact 2-byte context prefix so
            // standalone decompression verifies every literal tree & context ID at `>= 2^32`.
            metablock::write_uncompressed_metablock(&data[mb_start - 2..mb_start], &mut bw);
            write_compressed_metablock(&data, mb_start, mb_end, &[], mb_len, &plan, true, &mut bw);
            let encoded = bw.finalize();
            assert_eq!(decompress_brotli(encoded), &data[mb_start - 2..mb_end]);
        }
    }
}

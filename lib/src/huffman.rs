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

use std::{cmp::Reverse, collections::HashSet};

use lsb_bitwriter::BitWriter;
use zerocopy::{AsBytes, FromZeroes};

const MAX_BITS: usize = 15;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, AsBytes, FromZeroes)]
pub struct HuffmanCodeEntry {
    pub(crate) len: u16,
    pub(crate) bits: u16,
}

#[derive(Default)]
pub struct HuffmanScratch {
    parent: Vec<u16>,
    raw_counts: Vec<u64>,
    additional_nodes: Vec<u64>,
    rle_lengths: Vec<(u8, u8)>,
}

#[derive(Debug, Default)]
pub struct HuffmanCode<'a> {
    pub(crate) code: &'a [HuffmanCodeEntry],
    pub(crate) singleton: Option<u16>,
}

fn reverse_bits(num: usize, mut bits: u16) -> u16 {
    const LUT: [u16; 16] = [
        // Pre-reversed 4-bit values.
        0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf,
    ];
    let mut ret = LUT[(bits & 0xf) as usize];
    for _ in (4..num).step_by(4) {
        ret <<= 4;
        bits >>= 4;
        ret |= LUT[(bits & 0xf) as usize];
    }
    // 32 is just large enough for the difference to never underflow.
    ret >> ((32 - num) & 0x3)
}

fn compute_bits_from_lengths(buf: &mut [HuffmanCodeEntry]) {
    // In Brotli, all bit depths are [1..15]
    const MAX_BITS: usize = 16;
    let mut len_counts = [0; MAX_BITS];
    for HuffmanCodeEntry { len: d, .. } in buf.iter() {
        len_counts[*d as usize] += 1;
    }
    len_counts[0] = 0;
    let mut next_code = [0; MAX_BITS];
    let mut code = 0;
    for i in 1..MAX_BITS {
        code = (code + len_counts[i - 1]) << 1;
        next_code[i] = code;
    }
    for i in 0..buf.len() {
        if buf[i].len != 0 {
            buf[i].bits = reverse_bits(buf[i].len as usize, next_code[buf[i].len as usize]);
            next_code[buf[i].len as usize] += 1;
        }
    }
}

impl<'a> HuffmanCode<'a> {
    pub fn from_counts(
        counts: &[u32],
        max_len: usize,
        buf: &'a mut [HuffmanCodeEntry],
    ) -> (&'a mut [HuffmanCodeEntry], HuffmanCode<'a>) {
        let mut scratch = HuffmanScratch::default();
        Self::from_counts_with_scratch(counts, max_len, buf, &mut scratch)
    }

    pub fn from_counts_with_scratch(
        counts: &[u32],
        max_len: usize,
        buf: &'a mut [HuffmanCodeEntry],
        scratch: &mut HuffmanScratch,
    ) -> (&'a mut [HuffmanCodeEntry], HuffmanCode<'a>) {
        assert!(max_len < 16);
        assert!(counts.len() <= (1 << max_len));

        let n = counts.len();
        assert!(n < (1 << 16));
        assert!(buf.len() >= 2 * n);

        // Single pass: validate counts, compute total, and pack (count << 16) | sym_idx.
        // Because max_len <= 15, n <= 32768 and 2*n - 1 <= 65535; in practice Brotli alphabets
        // have n <= 704 so 2*n - 1 < u16::MAX. For n == 32768, total nodes <= 65535 and
        // NO_PARENT == u16::MAX could collide only if all 32768 symbols are non-zero; guard with
        // assertion on non-zero node count < u16::MAX.
        scratch.raw_counts.clear();
        let mut total = 0u64;
        for (i, &c) in counts.iter().enumerate() {
            assert!(c < (1u32 << 30));
            if c != 0 {
                total += c as u64;
                scratch.raw_counts.push(((c as u64) << 16) | (i as u64));
            }
        }
        assert_ne!(total, 0);

        let singleton = if scratch.raw_counts.len() == 1 {
            Some((scratch.raw_counts[0] & 0xFFFF) as u16)
        } else {
            None
        };

        if n <= 1 || singleton.is_some() {
            let (b, remainder) = buf.split_at_mut(n);
            if singleton.is_some() {
                b.fill(HuffmanCodeEntry { len: 0, bits: 0 });
            }
            return (remainder, HuffmanCode { code: b, singleton });
        }

        const NO_PARENT: u16 = u16::MAX;
        assert!(n + scratch.raw_counts.len() - 1 <= u16::MAX as usize);
        let mut min_count = 1u64;
        let mut first_attempt = true;
        'retry: loop {
            scratch.parent.clear();
            scratch.parent.resize(n, NO_PARENT);
            if !first_attempt {
                scratch.raw_counts.clear();
                for (i, &count) in counts.iter().enumerate() {
                    if count != 0 {
                        scratch
                            .raw_counts
                            .push((min_count.max(count as u64) << 16) | (i as u64));
                    }
                }
            }
            first_attempt = false;
            scratch.raw_counts.sort_unstable_by_key(|&f| Reverse(f));
            scratch.additional_nodes.clear();
            let mut first_addn_node = 0;
            while scratch.raw_counts.len() + scratch.additional_nodes.len() - first_addn_node > 1 {
                let left = if first_addn_node < scratch.additional_nodes.len()
                    && scratch
                        .raw_counts
                        .last()
                        .is_none_or(|&r| scratch.additional_nodes[first_addn_node] < r)
                {
                    let v = scratch.additional_nodes[first_addn_node];
                    first_addn_node += 1;
                    v
                } else {
                    scratch.raw_counts.pop().unwrap()
                };
                let right = if first_addn_node < scratch.additional_nodes.len()
                    && scratch
                        .raw_counts
                        .last()
                        .is_none_or(|&r| scratch.additional_nodes[first_addn_node] < r)
                {
                    let v = scratch.additional_nodes[first_addn_node];
                    first_addn_node += 1;
                    v
                } else {
                    scratch.raw_counts.pop().unwrap()
                };
                let new = scratch.parent.len() as u16;
                scratch.parent[(left & 0xFFFF) as usize] = new;
                scratch.parent[(right & 0xFFFF) as usize] = new;
                scratch.parent.push(NO_PARENT);
                let sum_count = (left >> 16) + (right >> 16);
                scratch
                    .additional_nodes
                    .push((sum_count << 16) | (new as u64));
            }
            for i in (0..scratch.parent.len()).rev() {
                let p = scratch.parent[i];
                let depth = if p != NO_PARENT {
                    debug_assert!(p as usize > i);
                    buf[p as usize].len + 1
                } else {
                    0
                };
                if depth as usize > max_len {
                    min_count *= 2;
                    continue 'retry;
                }
                buf[i].len = depth;
            }
            break;
        }
        compute_bits_from_lengths(&mut buf[0..n]);
        let (b, remainder) = buf.split_at_mut(n);
        (remainder, HuffmanCode { code: b, singleton })
    }

    fn bit_width(&self) -> usize {
        debug_assert_ne!(self.code.len(), 0);
        let lenm1 = self.code.len() - 1;
        lenm1.checked_ilog2().map(|x| x + 1).unwrap_or(0) as usize
    }

    fn write_simple(&self, nonzero_syms: &mut [u16], bw: &mut BitWriter) {
        if nonzero_syms.len() <= 1 {
            bw.write(4, 0b0001);
            bw.write(self.bit_width(), nonzero_syms[0] as u64);
            return;
        }
        bw.write(2, 0b01);
        bw.write(2, nonzero_syms.len() as u64 - 1);
        nonzero_syms.sort_by_key(|x| (self.code[*x as usize].len, *x));

        for sym in nonzero_syms.iter() {
            bw.write(self.bit_width(), *sym as u64);
        }
        if nonzero_syms.len() == 4 {
            bw.write(
                1,
                if self.code[nonzero_syms[0] as usize].len == 1 {
                    1
                } else {
                    0
                },
            );
        }
    }

    pub fn write(&self, bw: &mut BitWriter) {
        let mut scratch = HuffmanScratch::default();
        self.write_with_scratch(bw, &mut scratch);
    }

    pub fn write_with_scratch(&self, bw: &mut BitWriter, scratch: &mut HuffmanScratch) {
        if let Some(s) = self.singleton {
            self.write_simple(&mut [s], bw);
            return;
        }

        let mut nonzero_syms = [0u16; 5];
        let mut nonzero_len = 0usize;
        for (s, entry) in self.code.iter().enumerate() {
            if entry.len != 0 {
                nonzero_syms[nonzero_len] = s as u16;
                nonzero_len += 1;
                if nonzero_len == 5 {
                    break;
                }
            }
        }
        debug_assert_ne!(nonzero_len, 0);
        if nonzero_len <= 4 {
            self.write_simple(&mut nonzero_syms[..nonzero_len], bw);
            return;
        }
        // non-simple codes
        // TODO: do this better.
        bw.write(2, 0b00); // no skipped symbols
        let mut code_length_counts = [0u32; 18];

        scratch.rle_lengths.clear();
        let mut last_nonzero = 8u8;
        let mut idx = 0usize;
        let code_len = self.code.len();
        while idx < code_len {
            let v = self.code[idx].len as u8;
            let start_idx = idx;
            idx += 1;
            while idx < code_len && self.code[idx].len as u8 == v {
                idx += 1;
            }
            let mut count = (idx - start_idx) as u64;
            if v == 0 {
                if idx == code_len {
                    break;
                }
            } else if v != last_nonzero {
                scratch.rle_lengths.push((v, 0));
                code_length_counts[v as usize] += 1;
                last_nonzero = v;
                count -= 1;
            }

            if count < 3 {
                for _ in 0..count {
                    scratch.rle_lengths.push((v, 0));
                }
                code_length_counts[v as usize] += count as u32;
            } else {
                let rle_symbol = if v == 0 { 17u8 } else { 16u8 };
                let rle_base = if v == 0 { 8u64 } else { 4u64 };
                let mut digits = [0u8; 16];
                let mut ndigits = 0usize;
                loop {
                    if count <= rle_base + 2 {
                        digits[ndigits] = (count - 3) as u8;
                        ndigits += 1;
                        break;
                    } else {
                        count -= 3;
                        digits[ndigits] = (count % rle_base) as u8;
                        ndigits += 1;
                        count = count / rle_base + 2;
                    }
                }
                for &d in digits[..ndigits].iter().rev() {
                    scratch.rle_lengths.push((rle_symbol, d));
                }
                code_length_counts[rle_symbol as usize] += ndigits as u32;
            }
        }

        let mut huffman_buf = [HuffmanCodeEntry::default(); 36];

        let code_length_code = HuffmanCode::from_counts_with_scratch(
            &code_length_counts,
            5,
            &mut huffman_buf,
            scratch,
        )
        .1;

        let code_length_order = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let code_length_length_nbits = [2, 4, 3, 2, 2, 4];
        let code_length_length_bits = [0, 7, 3, 2, 1, 15];

        if let Some(s) = code_length_code.singleton {
            for cl in &code_length_order {
                let sym = if s == *cl as u16 { 3 } else { 0 };
                bw.write(code_length_length_nbits[sym], code_length_length_bits[sym]);
            }
        } else {
            let mut num_code_length = 18;
            while code_length_code.code[code_length_order[num_code_length - 1]].len == 0 {
                num_code_length -= 1;
            }
            for ord in code_length_order.iter().take(num_code_length) {
                let sym = code_length_code.code[*ord].len as usize;
                bw.write(code_length_length_nbits[sym], code_length_length_bits[sym]);
            }
        }

        for &(sym, extra) in &scratch.rle_lengths {
            bw.write(
                code_length_code.code[sym as usize].len as usize,
                code_length_code.code[sym as usize].bits as u64,
            );
            if sym == 17 {
                bw.write(3, extra as u64);
            } else if sym == 16 {
                bw.write(2, extra as u64);
            } else {
                debug_assert!(extra == 0);
            }
        }
    }
    pub fn symbol_info(&self, sym: usize) -> (usize, u64) {
        (self.code[sym].len as usize, self.code[sym].bits as u64)
    }
}

#[derive(Debug, Default)]
pub struct ContextMap {
    tree_idx: Vec<u8>,
}

impl ContextMap {
    #[allow(dead_code)]
    pub fn new(tree_idx: &[u8]) -> ContextMap {
        ContextMap {
            tree_idx: tree_idx.to_owned(),
        }
    }
    pub fn check(&self, num: usize) {
        let set: HashSet<_> = self.tree_idx.iter().cloned().collect();
        assert_eq!(set.len(), num);
        assert!(self.tree_idx.iter().all(|x| (*x as usize) < num));
    }
    pub fn write(&self, bw: &mut BitWriter, ntrees: usize) {
        // TODO: RLE, MTF.
        bw.write(1, 0b0); // no RLE.

        let mut counts = vec![0; ntrees];
        for i in self.tree_idx.iter() {
            counts[*i as usize] += 1;
        }

        let mut huffman_buf = vec![HuffmanCodeEntry::default(); 2 * ntrees];
        let cmap_code = HuffmanCode::from_counts(&counts, MAX_BITS, &mut huffman_buf).1;
        cmap_code.write(bw);
        for i in self.tree_idx.iter() {
            let sym = *i as usize;
            bw.write(
                cmap_code.code[sym].len as usize,
                cmap_code.code[sym].bits as u64,
            );
        }
        bw.write(1, 0b0); // no MTF.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_counts_large_sum_no_u32_overflow() {
        // Large counts whose sum exceeds u32::MAX.
        let large_counts = [(1u32 << 29); 16];
        let mut buf = vec![HuffmanCodeEntry::default(); 32];
        let (_, code) = HuffmanCode::from_counts(&large_counts, 15, &mut buf);
        assert!(code.singleton.is_none());
        assert_eq!(code.code.len(), 16);
        for entry in code.code {
            assert_eq!(entry.len, 4);
        }
    }

    #[test]
    fn test_from_counts_with_scratch_reuse_and_retry() {
        let mut scratch = HuffmanScratch::default();

        // 1. Singleton in a large alphabet (exercises early-return singleton fast path).
        let mut singleton_counts = [0u32; 64];
        singleton_counts[37] = 123;
        let mut buf1 = [HuffmanCodeEntry::default(); 128];
        let mut buf2 = [HuffmanCodeEntry::default(); 128];
        let (_, c1) = HuffmanCode::from_counts(&singleton_counts, 15, &mut buf1);
        let (_, c2) =
            HuffmanCode::from_counts_with_scratch(&singleton_counts, 15, &mut buf2, &mut scratch);
        assert_eq!(c1.singleton, Some(37));
        assert_eq!(c2.singleton, Some(37));
        assert!(
            (c1.code.len() == c2.code.len())
                && c1
                    .code
                    .iter()
                    .zip(c2.code.iter())
                    .all(|(a, b)| a.len == b.len && a.bits == b.bits)
        );

        // 2. Skewed Fibonacci-like counts forcing min_count *= 2 retries (max_len = 5).
        let skewed = [
            1u32, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987,
        ];
        let mut sbuf1 = [HuffmanCodeEntry::default(); 32];
        let mut sbuf2 = [HuffmanCodeEntry::default(); 32];
        let (_, sc1) = HuffmanCode::from_counts(&skewed, 5, &mut sbuf1);
        let (_, sc2) = HuffmanCode::from_counts_with_scratch(&skewed, 5, &mut sbuf2, &mut scratch);
        assert_eq!(sc1.singleton, sc2.singleton);
        assert!(
            (sc1.code.len() == sc2.code.len())
                && sc1
                    .code
                    .iter()
                    .zip(sc2.code.iter())
                    .all(|(a, b)| a.len == b.len && a.bits == b.bits)
        );
        assert!(sc2.code.iter().all(|e| e.len <= 5));

        // 3. Full 704-symbol Brotli IAC alphabet with sparse non-zero entries.
        let mut iac = [0u32; 704];
        for i in (0..704).step_by(7) {
            iac[i] = ((i * 13) % 97 + 1) as u32;
        }
        let mut ibuf1 = vec![HuffmanCodeEntry::default(); 1408];
        let mut ibuf2 = vec![HuffmanCodeEntry::default(); 1408];
        let (_, ic1) = HuffmanCode::from_counts(&iac, 15, &mut ibuf1);
        let (_, ic2) = HuffmanCode::from_counts_with_scratch(&iac, 15, &mut ibuf2, &mut scratch);
        assert_eq!(ic1.singleton, ic2.singleton);
        assert!(
            (ic1.code.len() == ic2.code.len())
                && ic1
                    .code
                    .iter()
                    .zip(ic2.code.iter())
                    .all(|(a, b)| a.len == b.len && a.bits == b.bits)
        );
    }

    #[test]
    fn test_write_with_scratch_matches_write() {
        let mut scratch = HuffmanScratch::default();
        let mut iac = [0u32; 704];
        // Long runs of zeros and repeated non-zero counts to exercise RLE symbols 16 and 17.
        for i in [
            0usize, 1, 2, 3, 40, 41, 42, 43, 44, 45, 200, 201, 202, 500, 699,
        ] {
            iac[i] = ((i % 11) + 1) as u32 * 5;
        }
        let mut buf = vec![HuffmanCodeEntry::default(); 1408];
        let (_, code) = HuffmanCode::from_counts_with_scratch(&iac, 15, &mut buf, &mut scratch);

        let mut out1 = [0u8; 512];
        let mut bw1 = BitWriter::new(&mut out1);
        code.write(&mut bw1);
        let b1 = bw1.finalize().to_vec();

        let mut out2 = [0u8; 512];
        let mut bw2 = BitWriter::new(&mut out2);
        code.write_with_scratch(&mut bw2, &mut scratch);
        let b2 = bw2.finalize().to_vec();

        assert_eq!(b1, b2);
    }
}

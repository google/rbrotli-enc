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

use crate::huffman::{ContextMap, HuffmanCode, HuffmanScratch};
use lsb_bitwriter::BitWriter;

#[derive(Debug)]
pub struct BlockTypeInfo<'a> {
    pub num: u64,
    pub block_type_code: HuffmanCode<'a>,
    pub block_count_code: HuffmanCode<'a>,
    pub first_num: usize,
}

impl<'a> Default for BlockTypeInfo<'a> {
    fn default() -> Self {
        BlockTypeInfo {
            num: 1,
            block_type_code: HuffmanCode::default(),
            block_count_code: HuffmanCode::default(),
            first_num: 0,
        }
    }
}

#[inline]
fn write_header_count(count: u64, bw: &mut BitWriter) {
    match count {
        0 => panic!("invalid block type count"),
        1 => bw.write(1, 0b0),
        2 => bw.write(4, 0b0001),
        x if x <= 4 => {
            bw.write(4, 0b0011);
            bw.write(1, x - 3);
        }
        x if x <= 8 => {
            bw.write(4, 0b0101);
            bw.write(2, x - 5);
        }
        x if x <= 16 => {
            bw.write(4, 0b0111);
            bw.write(3, x - 9);
        }
        x if x <= 32 => {
            bw.write(4, 0b1001);
            bw.write(4, x - 17);
        }
        x if x <= 64 => {
            bw.write(4, 0b1011);
            bw.write(5, x - 33);
        }
        x if x <= 128 => {
            bw.write(4, 0b1101);
            bw.write(6, x - 65);
        }
        x if x <= 256 => {
            bw.write(4, 0b1111);
            bw.write(7, x - 129);
        }
        _ => panic!("invalid count: {}", count),
    }
}

const SYM_EB_COUNT: [u8; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];
const SYM_OFFSET: [u64; 26] = [
    1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209, 241, 305, 369, 497, 753, 1265,
    2289, 4337, 8433, 16625,
];

const SYM_CACHE: usize = 16625;

impl<'a> BlockTypeInfo<'a> {
    const fn low_sym_table() -> [u8; SYM_CACHE] {
        let mut low_sym_table = [0u8; SYM_CACHE];
        let mut pos = 1;
        let mut i = 0;
        while i < 25 {
            let mut j = 0;
            while j < (1 << SYM_EB_COUNT[i as usize]) {
                low_sym_table[pos] = i;
                pos += 1;
                j += 1;
            }
            i += 1;
        }
        low_sym_table
    }

    const LOW_SYM_TABLE: [u8; SYM_CACHE] = Self::low_sym_table();

    pub fn encode_block_count(&self, count: usize) -> (usize, u64) {
        debug_assert!((1..=16793840).contains(&count));
        let sym = if count < SYM_CACHE {
            Self::LOW_SYM_TABLE[count]
        } else {
            25
        } as usize;
        let eb = count as u64 - SYM_OFFSET[sym];
        let (hufn, hufb) = self.block_count_code.symbol_info(sym);
        (hufn + SYM_EB_COUNT[sym] as usize, (eb << hufn) | hufb)
    }

    #[inline]
    pub(crate) fn write(&self, bw: &mut BitWriter, scratch: &mut HuffmanScratch) {
        write_header_count(self.num, bw);
        if self.num >= 2 {
            self.block_type_code.write(bw, scratch);
            self.block_count_code.write(bw, scratch);
            let (bcn, bcb) = self.encode_block_count(self.first_num);
            bw.write(bcn, bcb);
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[allow(unused)]
pub enum ContextMode {
    LSB6,
    MSB6,
    UTF8,
    Signed,
}

impl ContextMode {
    #[inline]
    fn write(&self, bw: &mut BitWriter) {
        match self {
            ContextMode::LSB6 => bw.write(2, 0b00),
            ContextMode::MSB6 => bw.write(2, 0b01),
            ContextMode::UTF8 => bw.write(2, 0b10),
            ContextMode::Signed => bw.write(2, 0b11),
        }
    }
}

#[derive(Default, Debug)]
pub struct Header<'a> {
    pub islast: bool,
    pub islastempty: bool,
    pub len: usize,
    pub isuncompressed: bool,
    pub literals: BlockTypeInfo<'a>,
    pub insert_and_copy: BlockTypeInfo<'a>,
    pub distance: BlockTypeInfo<'a>,
    pub npostfix: u8,
    pub ndirect: u8,
    pub context_mode: &'a [ContextMode],
    pub literals_codes: &'a [HuffmanCode<'a>],
    pub literals_cmap: ContextMap<'a>,
    pub insert_and_copy_codes: &'a [HuffmanCode<'a>],
    pub distance_codes: &'a [HuffmanCode<'a>],
    pub distance_cmap: ContextMap<'a>,
}

impl<'a> Header<'a> {
    #[inline]
    pub(crate) fn write(&self, bw: &mut BitWriter, scratch: &mut HuffmanScratch) {
        bw.write(1, self.islast as u64);
        if self.islast {
            bw.write(1, self.islastempty as u64);
            if self.islastempty {
                bw.zero_pad_to_byte();
                return;
            }
        } else {
            assert!(!self.islastempty);
        }
        match self.len {
            0 => panic!("invalid 0 len"),
            x if x <= (1 << 16) => {
                bw.write(2, 0b00);
                bw.write(16, (self.len - 1) as u64);
            }
            x if x <= (1 << 20) => {
                bw.write(2, 0b01);
                bw.write(20, (self.len - 1) as u64);
            }
            x if x <= (1 << 24) => {
                bw.write(2, 0b10);
                bw.write(24, (self.len - 1) as u64);
            }
            _ => panic!("invalid len {}", self.len),
        }
        if !self.islast {
            bw.write(1, self.isuncompressed as u64);
            if self.isuncompressed {
                bw.zero_pad_to_byte();
                return;
            }
        } else {
            assert!(!self.isuncompressed);
        }
        self.literals.write(bw, scratch);
        self.insert_and_copy.write(bw, scratch);
        self.distance.write(bw, scratch);
        bw.write(2, self.npostfix as u64);
        assert!(self.ndirect & ((1 << self.npostfix) - 1) == 0);
        bw.write(4, (self.ndirect >> self.npostfix) as u64);
        assert_eq!(self.context_mode.len(), self.literals.num as usize);
        for cm in self.context_mode {
            cm.write(bw);
        }
        write_header_count(self.literals_codes.len() as u64, bw);
        if self.literals_codes.len() >= 2 {
            self.literals_cmap.check(self.literals_codes.len());
            self.literals_cmap
                .write(bw, self.literals_codes.len(), scratch);
        }
        write_header_count(self.distance_codes.len() as u64, bw);
        if self.distance_codes.len() >= 2 {
            self.distance_cmap.check(self.distance_codes.len());
            self.distance_cmap
                .write(bw, self.distance_codes.len(), scratch);
        }
        for code in self.literals_codes.iter() {
            code.write(bw, scratch);
        }
        debug_assert_eq!(
            self.insert_and_copy_codes.len() as u64,
            self.insert_and_copy.num
        );
        for code in self.insert_and_copy_codes.iter() {
            code.write(bw, scratch);
        }
        for code in self.distance_codes.iter() {
            code.write(bw, scratch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::huffman::HuffmanCodeEntry;

    #[test]
    fn test_encode_block_count_range() {
        let mut counts = [0u32; 26];
        counts[0] = 100;
        let mut hbuf = [HuffmanCodeEntry::default(); 52];
        let mut scratch = HuffmanScratch::default();
        let (_, code) = HuffmanCode::from_counts(&counts, 15, &mut hbuf, &mut scratch.tree);
        let bti = BlockTypeInfo {
            num: 2,
            block_count_code: code,
            ..Default::default()
        };

        for count in 1..=16630usize {
            let sym = if count < SYM_CACHE {
                BlockTypeInfo::LOW_SYM_TABLE[count] as usize
            } else {
                25
            };
            let (nbits, bits) = bti.encode_block_count(count);
            let eb_len = SYM_EB_COUNT[sym] as usize;
            assert_eq!(nbits, eb_len);
            assert!(bits < (1u64 << eb_len));
            assert_eq!(SYM_OFFSET[sym] + bits, count as u64);
        }
    }

    #[test]
    fn test_header_write_islast_non_empty_omits_isuncompressed() {
        let mut iac_buf = [HuffmanCodeEntry::default(); 2];
        let mut lit_buf = [HuffmanCodeEntry::default(); 2];
        let mut dist_buf = [HuffmanCodeEntry::default(); 2];
        let mut scratch = HuffmanScratch::default();
        let lit_codes = [HuffmanCode::from_counts(&[1], 15, &mut lit_buf, &mut scratch.tree).1];
        let iac_codes = [HuffmanCode::from_counts(&[1], 15, &mut iac_buf, &mut scratch.tree).1];
        let dist_codes = [HuffmanCode::from_counts(&[1], 15, &mut dist_buf, &mut scratch.tree).1];
        let header = Header {
            islast: true,
            islastempty: false,
            len: 1,
            isuncompressed: false,
            context_mode: &[ContextMode::LSB6],
            literals_codes: &lit_codes,
            insert_and_copy_codes: &iac_codes,
            distance_codes: &dist_codes,
            ..Default::default()
        };
        let mut out = [0u8; 32];
        let mut bw = BitWriter::new(&mut out);
        header.write(&mut bw, &mut scratch);
        let bytes = bw.finalize();
        // Bitstream for islast=1, islastempty=0, len=1 (mnibbles=00, len-1=0 in 16 bits),
        // NO isuncompressed bit, followed by 3 singleton block counts (0, 0, 0),
        // npostfix=0 (2b), ndirect=0 (4b), context_mode=LSB6 (2b),
        // ntrees_l=1 (1b), ntrees_d=1 (1b), 3 singleton Huffman codes (0b0001 + 0).
        // Total = 1 + 1 + 2 + 16 + 3 + 2 + 4 + 2 + 1 + 1 + 12 = 45 bits (6 bytes).
        // If an extra `isuncompressed` bit had been emitted at bit 20, the codes would shift
        // left by 1 bit (`[0x01, 0x00, 0x00, 0x00, 0x44, 0x04]`).
        assert_eq!(bytes, &[0x01, 0x00, 0x00, 0x00, 0x22, 0x02]);
    }
}

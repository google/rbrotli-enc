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

//! This library implements an efficient LSB-first bit-writer, i.e. a BitWriter that interprets
//! bytes as arrays of 8 bits in order starting from the least significant bit.
use core::slice;
use std::{mem::MaybeUninit, ptr::copy_nonoverlapping};

/// Iterators for which `len()` is *guaranteed* to be the the number of elements that will be yielded.
///
/// # Safety
/// An implementation that violates this contract may cause UB.
pub unsafe trait GuaranteedSizeIterator: ExactSizeIterator {}

/// A BitWriter allows to efficiently pack bits into bytes in the way specified
/// for most common compression formats, including at least Deflate, Brotli, JPEG,
/// PNG and JPEG XL.
// Invariant: the first `bytes_written` bytes in `buf` are always initialized.
// Moreover, bits_in_buffer < 64; this invariant can be broken by calls to `unsafe` methods, and
// must be restored or checked before calling other methods.
pub struct BitWriter<'a> {
    buf: &'a mut [MaybeUninit<u8>],
    bit_buffer: u64,
    bits_in_buffer: usize,
    bytes_written: usize,
}

impl<'a> BitWriter<'a> {
    pub fn new_uninit(mem: &'_ mut [MaybeUninit<u8>]) -> BitWriter<'_> {
        BitWriter {
            buf: mem,
            bit_buffer: 0,
            bits_in_buffer: 0,
            bytes_written: 0,
        }
    }

    pub fn new(mem: &'_ mut [u8]) -> BitWriter<'_> {
        // SAFETY: MaybeUninit<u8> and u8 are guaranteed to have the same ABI, layout and
        // alignment. Moreover, we never write uninit data to the resulting internal buf.
        Self::new_uninit(unsafe {
            slice::from_raw_parts_mut(mem.as_mut_ptr() as *mut _, mem.len())
        })
    }

    /// Writes up to 56 bits of data to this BitWriter.
    /// Any bits in `bits` in positions greater or equal to `count` must be 0.
    #[inline]
    pub fn write(&mut self, count: usize, bits: u64) {
        debug_assert!(count <= 56);
        debug_assert!(bits & !((1u64 << count) - 1) == 0);
        let new_bit_buffer = self.bit_buffer | (bits << self.bits_in_buffer);
        let new_bits_in_buffer = (self.bits_in_buffer + count) & 0x3F;
        let le_bit_buffer = &new_bit_buffer.to_le_bytes();
        // SAFETY: MaybeUninit<u8> and of u8 have the same size, layout and ABI. Moreover, all
        // valid u8 bit patterns are also valid MaybeUninit<u8> bit patterns.
        self.buf[self.bytes_written..self.bytes_written + 8].copy_from_slice(unsafe {
            slice::from_raw_parts(
                le_bit_buffer.as_ptr() as *const MaybeUninit<u8>,
                le_bit_buffer.len(),
            )
        });
        let bytes_in_buffer = new_bits_in_buffer / 8;
        self.bits_in_buffer = new_bits_in_buffer - bytes_in_buffer * 8;
        self.bit_buffer = new_bit_buffer >> (bytes_in_buffer * 8);
        // bytes_written increments by at most 8.
        self.bytes_written += bytes_in_buffer;
    }

    /// Writes up to 63 bits of data to this BitWriter.
    /// Any bits in `bits` in positions greater or equal to `count` must be 0.
    ///
    /// For correctness, the caller must guarantee that the call to write(count, bits)
    /// immediately following any number of calls to `write_unchecked_upto63` is such that
    /// `self.bits_in_buffer + count < 64`. This can be done for example by calling
    /// `self.write(0, 0)` after verifying that `self.bits_in_buffer < 64`.
    ///
    /// Note that failing to do so does not produce unsafety risks, as long as the safety
    /// guarantees of this method are respected.
    ///
    /// # Safety
    /// At least 8 bytes must be available in the buffer of this BitWriter (`self.bytes_written + 8
    /// <= self.buf.len()`). Before calling any method other than `write_unchecked_upto63` on this
    /// BitWriter, the caller must ensure that `self.bits_in_buffer < 64` (which is automatic if
    /// `self.bits_in_buffer < 64` on entry and `count <= 63`).
    #[inline]
    pub unsafe fn write_unchecked_upto63(&mut self, count: usize, bits: u64) {
        debug_assert!(self.bits_in_buffer < 64);
        debug_assert!(count <= 63);
        debug_assert!(bits & !((1u64 << count) - 1) == 0);
        self.bit_buffer |= bits << self.bits_in_buffer;
        let shift = 64 - self.bits_in_buffer;
        self.bits_in_buffer += count;
        // SAFETY: It is always safe to bit-copy `u8`s to `MaybeUninit<u8>`s. `src` points to an
        // 8-byte local buffer (as returned by `to_le_bytes`), and `dst` points to the buffer
        // provided by the user when creating the BitWriter, which for sure does not overlap it.
        // The caller guarantees at least `8` bytes are available in `self.buf` after
        // `self.bytes_written`.
        unsafe {
            copy_nonoverlapping(
                self.bit_buffer.to_le_bytes().as_ptr(),
                self.buf.as_mut_ptr().add(self.bytes_written).cast(),
                8,
            );
        }
        if self.bits_in_buffer >= 64 {
            self.bit_buffer = bits >> shift;
            self.bits_in_buffer -= 64;
            // Due to the copy_nonoverlapping above, the invariant keeps being satisfied.
            self.bytes_written += 8;
        }
    }

    /// Remaining space (in bits) in this BitWriter.
    pub fn remaining_bits(&self) -> u64 {
        (self
            .buf
            .len()
            .saturating_sub(self.bytes_written)
            .saturating_sub(8) as u64)
            .saturating_mul(8)
            .saturating_sub(self.bits_in_buffer as u64)
    }

    /// Calls `f` for each element of `iter`. `f` returns a pair of array of `ELEMENTS` elements,
    /// interpreted as `ELEMENTS` (count, bits) pairs which are written into the BitWriter.
    /// This function might panic if the BitWriter is not guaranteed to have enough space
    /// for writing `64*ELEMENTS*iter.len()` bits, or if the `count` values returned are
    /// above 63.
    #[inline(always)]
    pub fn write_foreach<const ELEMENTS: usize, F, ITER, T, C, B>(&mut self, iter: ITER, f: F)
    where
        F: Fn(T) -> ([C; ELEMENTS], [B; ELEMENTS]),
        ITER: Iterator<Item = T> + GuaranteedSizeIterator,
        C: Into<u64>,
        B: Into<u64>,
    {
        assert!(self.bits_in_buffer < 64);
        let required_len = iter
            .len()
            .checked_mul(ELEMENTS.checked_mul(8).unwrap())
            .unwrap()
            .checked_add(8)
            .unwrap();
        assert!(
            self.buf.len()
                >= required_len.checked_add(self.bytes_written).unwrap()
        );

        struct DropGuard<'a, 'b>(&'b mut BitWriter<'a>);
        impl<'a, 'b> Drop for DropGuard<'a, 'b> {
            fn drop(&mut self) {
                if self.0.bits_in_buffer >= 64 {
                    self.0.bits_in_buffer = 0;
                    self.0.bit_buffer = 0;
                    if !std::thread::panicking() {
                        panic!("BitWriter bits_in_buffer exceeded 63");
                    }
                } else {
                    self.0.write(0, 0);
                }
            }
        }

        let drop_guard = DropGuard(self);

        for t in iter {
            let (count, bits) = f(t);
            for (c, b) in count.into_iter().zip(bits.into_iter()) {
                // SAFETY: `ITER: GuaranteedSizeIterator` guarantees the outer loop yields exactly
                // `iter.len()` items, so `write_unchecked_upto63` is called `iter.len() * ELEMENTS`
                // times. Each call writes 8 bytes at `bytes_written` and advances `bytes_written` by
                // at most 8 regardless of `c` (even if `c > 63` in release builds), so the assert
                // above (`self.buf.len() >= iter.len() * ELEMENTS * 8 + 8 + self.bytes_written`)
                // ensures at least 8 bytes remain available for every call and for `DropGuard`.
                // Even if `f` returns `c > 63` in release mode and leaves `bits_in_buffer >= 64`
                // between iterations, `DropGuard` restores `bits_in_buffer < 64` on normal exit or
                // unwind before any other `BitWriter` method can be called.
                unsafe {
                    drop_guard
                        .0
                        .write_unchecked_upto63(c.into() as usize, b.into());
                }
            }
        }
    }

    /// Fills the last partially-written byte with 0 bits.
    pub fn zero_pad_to_byte(&mut self) {
        if self.bits_in_buffer >= 8 {
            self.write(0, 0);
        }
        if self.bits_in_buffer != 0 {
            self.write(8 - self.bits_in_buffer, 0);
        }
    }

    /// Consumes the BitWriter, filling the last byte with 0 bits and returning a slice containing
    /// the bytes written so far.
    pub fn finalize(mut self) -> &'a [u8] {
        self.zero_pad_to_byte();
        let (written, _) = self.buf.split_at_mut(self.bytes_written);
        // SAFETY: the first `self.bytes_written` bytes of `self.buf` are always initialized,
        // and `MaybeUninit<u8>` has the same layout and ABI as `u8`.
        unsafe { slice::from_raw_parts(written.as_ptr().cast::<u8>(), written.len()) }
    }
}

#[cfg(feature = "bounded-utils")]
use bounded_utils::{BoundedIterable, BoundedIterator};
#[cfg(feature = "bounded-utils")]
// SAFETY: BoundedIterator always knows its exact length.
unsafe impl<T: BoundedIterable> GuaranteedSizeIterator for BoundedIterator<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    struct SliceIter<'a, T>(slice::Iter<'a, T>);

    impl<'a, T> Iterator for SliceIter<'a, T> {
        type Item = &'a T;

        fn next(&mut self) -> Option<Self::Item> {
            self.0.next()
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            self.0.size_hint()
        }
    }

    impl<T> ExactSizeIterator for SliceIter<'_, T> {
        fn len(&self) -> usize {
            self.0.len()
        }
    }

    // SAFETY: `slice::Iter` always yields exactly `len()` items.
    unsafe impl<T> GuaranteedSizeIterator for SliceIter<'_, T> {}

    fn oracle_encode<'a>(ops: &[(usize, u64)], out: &'a mut [u8]) -> &'a [u8] {
        let mut len = 0usize;
        let mut acc = 0u128;
        let mut bits_in_acc = 0usize;
        for &(count, bits) in ops {
            assert!(count <= 63);
            assert_eq!(bits >> count, 0);
            acc |= (bits as u128) << bits_in_acc;
            bits_in_acc += count;
            while bits_in_acc >= 8 {
                out[len] = acc as u8;
                len += 1;
                acc >>= 8;
                bits_in_acc -= 8;
            }
        }
        if bits_in_acc != 0 {
            out[len] = acc as u8;
            len += 1;
        }
        &out[..len]
    }

    #[test]
    fn test_write_unchecked_upto63_exhaustive() {
        let patterns = [0u64, u64::MAX, 0x0123_4567_89ab_cdef];
        let mut expected_buf = [0u8; 32];
        let mut buf = [0u8; 32];

        for init_bits in 0..64usize {
            let prefix_mask = (1u64 << init_bits) - 1;
            let prefix_bits = 0xdead_beef_cafe_babe & prefix_mask;
            for count in 0..=63usize {
                let mask = (1u64 << count) - 1;
                for &pat in &patterns {
                    let test_bits = pat & mask;
                    let tail_bits = 0xa5u64;

                    let expected = if init_bits > 0 {
                        oracle_encode(
                            &[(init_bits, prefix_bits), (count, test_bits), (8, tail_bits)],
                            &mut expected_buf,
                        )
                    } else {
                        oracle_encode(&[(count, test_bits), (8, tail_bits)], &mut expected_buf)
                    };

                    let mut bw = BitWriter::new(&mut buf);
                    if init_bits > 0 {
                        // SAFETY: `buf` has 32 >= 8 bytes available, and `init_bits < 64` keeps
                        // `bits_in_buffer < 64`.
                        unsafe { bw.write_unchecked_upto63(init_bits, prefix_bits) };
                    }
                    // SAFETY: `buf` has 32 - 8 = 24 >= 8 bytes remaining, and `count <= 63` keeps
                    // `bits_in_buffer < 64`.
                    unsafe { bw.write_unchecked_upto63(count, test_bits) };
                    bw.write(0, 0);
                    bw.write(8, tail_bits);
                    assert_eq!(
                        bw.finalize(),
                        expected,
                        "mismatch for init_bits={init_bits}, count={count}, pat={pat:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_write_foreach_upto63() {
        let chunks: &[([u64; 4], [u64; 4])] = &[
            (
                [63, 63, 63, 63],
                [
                    0x0123_4567_89ab_cdef & ((1 << 63) - 1),
                    (1 << 63) - 1,
                    0,
                    0x7edc_ba98_7654_3210,
                ],
            ),
            ([0, 1, 63, 17], [0, 1, 0x5555_5555_5555_5555, 0x1_5555]),
        ];

        for &(pre_c, pre_b) in &[(0usize, 0u64), (3, 0b101)] {
            let mut ops = Vec::new();
            if pre_c > 0 {
                ops.push((pre_c, pre_b));
            }
            for &(cs, bs) in chunks {
                for i in 0..4 {
                    ops.push((cs[i] as usize, bs[i]));
                }
            }
            ops.push((8, 0x3c));
            let mut expected_buf = [0u8; 128];
            let expected = oracle_encode(&ops, &mut expected_buf);

            let mut buf = [0u8; 128];
            let mut bw = BitWriter::new(&mut buf);
            if pre_c > 0 {
                bw.write(pre_c, pre_b);
            }
            bw.write_foreach(SliceIter(chunks.iter()), |&x| x);
            bw.write(8, 0x3c);
            assert_eq!(bw.finalize(), expected);
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "count <= 63")]
    fn test_write_unchecked_upto63_panics_on_64() {
        let mut buf = [0u8; 32];
        let mut bw = BitWriter::new(&mut buf);
        // SAFETY: Buffer has 32 >= 8 bytes; testing that debug builds reject `count == 64`.
        unsafe { bw.write_unchecked_upto63(64, 0) };
    }

    #[test]
    #[should_panic]
    fn test_write_foreach_undersized_buf_panics_cleanly() {
        let mut buf = [0u8; 4];
        let mut bw = BitWriter::new(&mut buf);
        let items: &[([u64; 1], [u64; 1])] = &[([1], [1])];
        bw.write_foreach(SliceIter(items.iter()), |&x| x);
    }

    #[test]
    fn test_zero_pad_after_write_unchecked_upto63() {
        let mut expected_buf = [0u8; 16];
        for count in 1..=63usize {
            let val = 0xdead_beef_cafe_babe & ((1u64 << count) - 1);
            let expected = oracle_encode(&[(count, val)], &mut expected_buf);
            let mut buf = [MaybeUninit::<u8>::uninit(); 16];
            let mut bw = BitWriter::new_uninit(&mut buf);
            // SAFETY: `buf` has 16 >= 8 bytes available and `count <= 63`.
            unsafe { bw.write_unchecked_upto63(count, val) };
            assert_eq!(bw.finalize(), expected, "mismatch for count={count}");
        }
    }

    #[test]
    fn test_remaining_bits() {
        let mut buf = [0u8; 16];
        let mut bw = BitWriter::new(&mut buf);
        assert_eq!(bw.remaining_bits(), 64);
        bw.write(5, 0b10101);
        assert_eq!(bw.remaining_bits(), 59);
        bw.write(4, 0b1100);
        assert_eq!(bw.remaining_bits(), 55);
    }
}

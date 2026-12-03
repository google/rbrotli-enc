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

use std::{mem::MaybeUninit, slice};

/// cbindgen:ignore
type RBrotliEncoder = rbrotli_enc_lib::Encoder;

/// Creates a new encoder for a given quality.
#[no_mangle]
pub extern "C" fn RBrotliEncMakeEncoder(quality: u32) -> Box<RBrotliEncoder> {
    Box::new(RBrotliEncoder::new(quality))
}

/// Compresses `len` bytes of data starting at `*data` using `encoder`, writing the result to
/// `**out_data` if `*out_data` is not a null pointer. Otherwise, `*out_data` is modified to point
/// to an internal buffer containing the encoded bytes, which will be valid at least until the
/// next call to any `RBrotliEnc*` function on the same encoder.
///
/// `*out_data` is always read before checking for null and must be initialized (either null or a
/// valid pointer). `*out_len` is overwritten with the total size of the encoded data; when
/// `*out_data` is null, `*out_len` is only written and never read (so it may point to
/// uninitialized memory when called from C, per UCG#414).
///
/// If this function returns `true`, the first `*out_len` bytes pointed at by `*out_data` will be
/// initialized.
///
/// From C/C++, non-null `encoder`, `out_data`, and `out_len` pointers must be properly aligned,
/// valid for their respective accesses within live allocations for the duration of the call, and
/// mutually non-aliasing (with `encoder` exclusively accessed).
///
/// # Safety
/// - If `len > 0`, `data` must be valid for reads of `len` initialized bytes within a single live
///   allocation, and the memory must not be mutated for the duration of the call.
/// - `*out_data` must be initialized (either null or a valid pointer).
/// - If `*out_data` is not a null pointer, `*out_len` must be initialized, `*out_data` must be
///   valid for writes of at least `*out_len` bytes within a single live allocation, and that memory
///   must be exclusively accessed during the call (no overlap with `data`, `out_data`, `out_len`,
///   `encoder`, or concurrent accesses).
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncCompress(
    encoder: Option<&mut RBrotliEncoder>,
    data: *const u8,
    len: usize,
    out_data: Option<&mut *mut MaybeUninit<u8>>,
    out_len: Option<&mut usize>,
) -> bool {
    let (Some(encoder), Some(out_data), Some(out_len)) = (encoder, out_data, out_len) else {
        return false;
    };
    if len > isize::MAX as usize {
        return false;
    }
    let data = if len == 0 {
        &[]
    } else if data.is_null() {
        return false;
    } else {
        // SAFETY: `data` was checked non-null above, alignment of `u8` is 1, `len <= isize::MAX`
        // was checked above, and the caller guarantees under `# Safety` that `data` points to a
        // single live allocation of `len` initialized bytes not mutated during the call.
        unsafe { slice::from_raw_parts(data, len) }
    };

    let out_ptr = *out_data;
    let out_buf = if out_ptr.is_null() {
        None
    } else {
        let cap = *out_len;
        if cap > isize::MAX as usize {
            return false;
        }
        // SAFETY: `out_ptr` was checked non-null above, alignment of `MaybeUninit<u8>` is 1,
        // `cap <= isize::MAX` was checked above, and the caller guarantees under `# Safety` that
        // `*out_data` points to a single live allocation valid for writes of at least `*out_len`
        // bytes with exclusive access during the call.
        Some(unsafe { slice::from_raw_parts_mut(out_ptr, cap) })
    };
    let Some(out) = encoder.compress(data, out_buf) else {
        return false;
    };
    if out_ptr.is_null() {
        *out_data = out.as_ptr() as *mut MaybeUninit<u8>;
    }
    *out_len = out.len();
    true
}

/// Returns an upper bound on the number of bytes needed to encode `in_size` bytes of data with the
/// given encoder, or `0` if `encoder` is null.
#[no_mangle]
pub extern "C" fn RBrotliEncMaxRequiredSize(
    encoder: Option<&RBrotliEncoder>,
    in_size: usize,
) -> usize {
    encoder.map_or(0, |encoder| encoder.max_required_size(in_size))
}

/// Frees `encoder`. Does nothing if `encoder` is null.
#[no_mangle]
pub extern "C" fn RBrotliEncFreeEncoder(encoder: Option<Box<RBrotliEncoder>>) {
    drop(encoder);
}

/// Returns true if this machine is supported by the encoder.
#[no_mangle]
pub extern "C" fn RBrotliEncIsSupported() -> bool {
    RBrotliEncoder::is_supported()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn test_null_arguments_are_safe() {
        RBrotliEncFreeEncoder(None);
        assert_eq!(RBrotliEncMaxRequiredSize(None, 123), 0);

        let mut out_ptr: *mut MaybeUninit<u8> = ptr::null_mut();
        let mut out_len: usize = 0;
        // SAFETY: `encoder` is `None`, so `RBrotliEncCompress` returns `false` before reading
        // `data` or writing output buffers.
        assert!(!unsafe {
            RBrotliEncCompress(None, ptr::null(), 0, Some(&mut out_ptr), Some(&mut out_len))
        });
    }

    #[cfg(not(miri))]
    #[test]
    fn test_compress_and_validation_with_encoder() {
        if !RBrotliEncIsSupported() {
            return;
        }
        let mut encoder = RBrotliEncMakeEncoder(0);
        assert!(RBrotliEncMaxRequiredSize(Some(&encoder), 0) > 0);

        let mut out_ptr: *mut MaybeUninit<u8> = ptr::null_mut();
        let mut out_len: usize = usize::MAX;

        // SAFETY: Validation checks reject `None` output pointers, `len > isize::MAX`, and
        // `data == null` with `len > 0` before dereferencing `data` or `*out_data`.
        unsafe {
            assert!(!RBrotliEncCompress(
                Some(&mut encoder),
                ptr::null(),
                0,
                None,
                Some(&mut out_len),
            ));
            assert!(!RBrotliEncCompress(
                Some(&mut encoder),
                ptr::null(),
                0,
                Some(&mut out_ptr),
                None,
            ));
            assert!(!RBrotliEncCompress(
                Some(&mut encoder),
                ptr::null(),
                (isize::MAX as usize) + 1,
                Some(&mut out_ptr),
                Some(&mut out_len),
            ));
            assert!(!RBrotliEncCompress(
                Some(&mut encoder),
                ptr::null(),
                1,
                Some(&mut out_ptr),
                Some(&mut out_len),
            ));
        }

        // Internal buffer with data == null, len == 0, and uninitialized-like out_len == usize::MAX.
        // SAFETY: `encoder` is valid, `len == 0`, and `*out_data` is initialized to null.
        let ok = unsafe {
            RBrotliEncCompress(
                Some(&mut encoder),
                ptr::null(),
                0,
                Some(&mut out_ptr),
                Some(&mut out_len),
            )
        };
        assert!(ok);
        assert!(!out_ptr.is_null());
        assert!(out_len > 0);

        // Non-null `*out_data` with `*out_len > isize::MAX` fails cleanly before slicing.
        let mut dummy = MaybeUninit::<u8>::uninit();
        let mut bad_out_ptr: *mut MaybeUninit<u8> = &mut dummy;
        let mut bad_out_len: usize = (isize::MAX as usize) + 1;
        // SAFETY: `len == 0` and `cap > isize::MAX` returns early without dereferencing
        // `bad_out_ptr`.
        let ok_bad = unsafe {
            RBrotliEncCompress(
                Some(&mut encoder),
                ptr::null(),
                0,
                Some(&mut bad_out_ptr),
                Some(&mut bad_out_len),
            )
        };
        assert!(!ok_bad);

        RBrotliEncFreeEncoder(Some(encoder));
    }
}

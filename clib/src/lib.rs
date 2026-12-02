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
pub extern "C" fn RBrotliEncMakeEncoder(quality: u32) -> *mut RBrotliEncoder {
    let encoder = Box::new(RBrotliEncoder::new(quality));
    Box::into_raw(encoder)
}

/// Compresses `len` bytes of data starting at `*data` using `encoder`, writing the result to
/// `**out_data` if `*out_data` is not a null pointer. Otherwise, `*out_data` is modified to point
/// to an internal buffer containing the encoded bytes, which will be valid at least until the
/// next call to any `RBrotliEnc*` function on the same encoder.
///
/// `*out_len` is overwritten with the total size of the encoded data.
///
/// If this function returns `true`, the first `*out_len` bytes pointed at by `*out_data` will be
/// initialized.
///
/// # Safety
/// `encoder` must be a valid Encoder created by RBrotliEncMakeEncoder that has not been freed yet,
/// and that encoder must not be used elsewhere during the call to `RBrotliEncCompress`.
/// The `len` bytes of memory starting at `data` must be initialized.
/// `out_len` must not be a null pointer, and `*out_len` must be initialized.
/// `out_data` must not be a null pointer.
/// If `*out_data` is not a null pointer, the `*out_len` bytes of memory starting at `*out_data`
/// must be accessible.

#[no_mangle]
pub unsafe extern "C" fn RBrotliEncCompress(
    encoder: *mut RBrotliEncoder,
    data: *const u8,
    len: usize,
    out_data: *mut *mut MaybeUninit<u8>,
    out_len: *mut usize,
) -> bool {
    if encoder.is_null() || out_data.is_null() || out_len.is_null() {
        return false;
    }
    if len > isize::MAX as usize {
        return false;
    }
    // SAFETY: caller guarantees the pointer to be dereferenceable, that the pointer points to a
    // valid encoder created with RBrotliEncMakeEncoder, and that the encoder will not be
    // read or written through other pointers during the function call.
    let encoder = unsafe { &mut *encoder };
    let data = if len == 0 {
        &[]
    } else if data.is_null() {
        return false;
    } else {
        // SAFETY: caller guarantees `data` to point at `len` bytes of initialized memory, and
        // `len <= isize::MAX` was checked above.
        unsafe { slice::from_raw_parts(data, len) }
    };

    // SAFETY: `out_data` is checked non-null above and caller guarantees it is dereferenceable.
    let out_ptr = unsafe { *out_data };
    let out_buf = if out_ptr.is_null() {
        None
    } else {
        // SAFETY: `out_len` is checked non-null above and caller guarantees it is initialized.
        let cap = unsafe { *out_len };
        if cap > isize::MAX as usize {
            return false;
        }
        // SAFETY: caller guarantees `*out_data` points at a memory region of at least `*out_len`
        // bytes, and `cap <= isize::MAX` was checked above.
        Some(unsafe { slice::from_raw_parts_mut(out_ptr, cap) })
    };
    let Some(out) = encoder.compress(data, out_buf) else {
        return false;
    };
    // SAFETY: caller guarantees that `out_data` and `out_len` are dereferenceable.
    unsafe {
        if out_ptr.is_null() {
            out_data.write(out.as_ptr() as *mut MaybeUninit<u8>);
        }
        out_len.write(out.len());
    }
    true
}

/// Returns an upper bound on the number of bytes needed to encode `in_size` bytes of data with the
/// given encoder.
///
/// # Safety
/// `encoder` must be a valid Encoder created by RBrotliEncMakeEncoder that has not been
/// freed yet. During the call to `RBrotliEncMaxRequiredSize`, the referenced encoder must not be
/// mutated.
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncMaxRequiredSize(
    encoder: *const RBrotliEncoder,
    in_size: usize,
) -> usize {
    // SAFETY: caller guarantees the pointer to be dereferenceable, that the pointer points to a
    // valid encoder created with RBrotliEncMakeEncoder, and that the encoder will not be
    // mutated during the call.
    let encoder = unsafe { &*encoder };
    encoder.max_required_size(in_size)
}

/// Frees `encoder`.
///
/// # Safety
/// `encoder` must be a valid Encoder created by RBrotliEncMakeEncoder that has not been
/// freed yet; the encoder must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncFreeEncoder(encoder: *mut RBrotliEncoder) {
    if encoder.is_null() {
        return;
    }
    // SAFETY: caller guarantees the pointer to be returned by RBrotliEncMakeEncoder, which uses
    // Box::into_raw, and `RBrotliEncFreeEncoder` not to have been called yet.
    drop(unsafe { Box::from_raw(encoder) });
}

/// Returns true if this machine is supported by the encoder.
#[no_mangle]
pub extern "C" fn RBrotliEncIsSupported() -> bool {
    RBrotliEncoder::is_supported()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{self, NonNull};

    #[test]
    fn test_free_null_encoder() {
        // SAFETY: `RBrotliEncFreeEncoder` handles null pointers as a no-op.
        unsafe { RBrotliEncFreeEncoder(ptr::null_mut()) };
    }

    #[test]
    fn test_compress_invalid_args_before_deref() {
        let mut out_ptr: *mut MaybeUninit<u8> = ptr::null_mut();
        let mut out_len: usize = 0;
        let dummy_encoder = NonNull::<RBrotliEncoder>::dangling().as_ptr();

        // SAFETY: Early argument checks reject null `encoder`/`out_data`/`out_len` and
        // `len > isize::MAX` before dereferencing `encoder`.
        unsafe {
            assert!(!RBrotliEncCompress(
                ptr::null_mut(),
                ptr::null(),
                0,
                &mut out_ptr,
                &mut out_len,
            ));
            assert!(!RBrotliEncCompress(
                dummy_encoder,
                ptr::null(),
                0,
                ptr::null_mut(),
                &mut out_len,
            ));
            assert!(!RBrotliEncCompress(
                dummy_encoder,
                ptr::null(),
                0,
                &mut out_ptr,
                ptr::null_mut(),
            ));
            assert!(!RBrotliEncCompress(
                dummy_encoder,
                ptr::null(),
                (isize::MAX as usize) + 1,
                &mut out_ptr,
                &mut out_len,
            ));
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn test_compress_ffi_empty_input_and_invalid_out_len() {
        if !RBrotliEncIsSupported() {
            return;
        }
        let encoder = RBrotliEncMakeEncoder(0);
        assert!(!encoder.is_null());

        // Internal buffer with data == null, len == 0, and uninitialized-like out_len == usize::MAX.
        let mut out_ptr: *mut MaybeUninit<u8> = ptr::null_mut();
        let mut out_len: usize = usize::MAX;
        // SAFETY: `encoder` is valid, `len == 0`, `out_data` and `out_len` are valid.
        let ok = unsafe {
            RBrotliEncCompress(encoder, ptr::null(), 0, &mut out_ptr, &mut out_len)
        };
        assert!(ok);
        assert!(!out_ptr.is_null());
        assert!(out_len > 0);

        // Non-null `*out_data` with `*out_len > isize::MAX` fails cleanly before slicing.
        let mut dummy = MaybeUninit::<u8>::uninit();
        let mut bad_out_ptr: *mut MaybeUninit<u8> = &mut dummy;
        let mut bad_out_len: usize = (isize::MAX as usize) + 1;
        // SAFETY: `encoder`, `out_data`, `out_len` are valid; `cap > isize::MAX` returns early
        // without dereferencing `bad_out_ptr`.
        let ok_bad = unsafe {
            RBrotliEncCompress(encoder, ptr::null(), 0, &mut bad_out_ptr, &mut bad_out_len)
        };
        assert!(!ok_bad);

        // SAFETY: `encoder` was created with `RBrotliEncMakeEncoder` and has not been freed.
        unsafe { RBrotliEncFreeEncoder(encoder) };
    }
}

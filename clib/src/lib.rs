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

use std::{
    mem::MaybeUninit,
    ptr::{null, null_mut},
    slice::{from_raw_parts, from_raw_parts_mut},
};

/// cbindgen:ignore
#[repr(transparent)]
pub struct RBrotliEncoder(rbrotli_enc_lib::Encoder);

/// cbindgen:ignore
#[repr(transparent)]
pub struct RBrotliDictionary(rbrotli_enc_lib::PreparedDictionary);

/// cbindgen:ignore
#[repr(transparent)]
pub struct RBrotliStreamingEncoder(rbrotli_enc_lib::StreamingEncoder);

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RBrotliEncoder>();
    assert_send_sync::<RBrotliDictionary>();
    assert_send_sync::<RBrotliStreamingEncoder>();
};

/// Converts `(ptr, len)` into `Some(&[u8])` (`Some(&[])` when `len == 0`, `None` if `ptr` is null
/// or `len > isize::MAX`).
///
/// # Safety
/// If `len > 0` and `ptr` is non-null, `ptr` must reference `len` initialized `u8` valid for `'a`.
#[inline]
unsafe fn raw_slice<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        Some(&[])
    } else if ptr.is_null() || len > isize::MAX as usize {
        None
    } else {
        // SAFETY: `ptr` is non-null, `len <= isize::MAX`, and caller guarantees `len` valid bytes.
        Some(unsafe { from_raw_parts(ptr, len) })
    }
}

/// Converts `(ptr, len)` into `Some(&mut [MaybeUninit<u8>])` (`Some(&mut [])` when `len == 0`,
/// `None` if `ptr` is null or `len > isize::MAX`).
///
/// # Safety
/// If `len > 0` and `ptr` is non-null, `ptr` must reference `len` writable bytes valid for `'a`.
#[inline]
unsafe fn raw_mut_slice_strict<'a>(
    ptr: *mut MaybeUninit<u8>,
    len: usize,
) -> Option<&'a mut [MaybeUninit<u8>]> {
    if len == 0 {
        Some(&mut [])
    } else if ptr.is_null() || len > isize::MAX as usize {
        None
    } else {
        // SAFETY: `ptr` is non-null, `len <= isize::MAX`, and caller guarantees `len` writable bytes.
        Some(unsafe { from_raw_parts_mut(ptr, len) })
    }
}

/// Converts `(ptr, len)` into `Some(&mut [MaybeUninit<u8>])` (`Some(&mut [])` when `len == 0`,
/// `None` if null, clamping `len` to `isize::MAX`).
///
/// # Safety
/// If `len > 0` and `ptr` is non-null, `ptr` must reference `len` writable bytes valid for `'a`.
#[inline]
unsafe fn raw_mut_slice_clamped<'a>(
    ptr: *mut MaybeUninit<u8>,
    len: usize,
) -> Option<&'a mut [MaybeUninit<u8>]> {
    if len == 0 {
        Some(&mut [])
    } else if ptr.is_null() {
        None
    } else {
        // SAFETY: `ptr` is non-null and caller guarantees `len.min(isize::MAX)` writable bytes.
        Some(unsafe { from_raw_parts_mut(ptr, len.min(isize::MAX as usize)) })
    }
}

#[cfg(windows)]
type RawStreamOp = std::ffi::c_int;
#[cfg(not(windows))]
type RawStreamOp = std::ffi::c_uint;

/// Operation code for [`RBrotliEncCompressStream`].
///
/// Represented as a `#[repr(transparent)]` C-enum-width integer wrapper so out-of-range integer
/// values passed across the C ABI return `false` cleanly instead of causing Rust discriminant UB.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RBrotliEncStreamOp(pub RawStreamOp);

impl RBrotliEncStreamOp {
    /// Ingest input and emit compressed bytes opportunistically as internal chunks fill.
    pub const RBROTLI_ENC_STREAM_PROCESS: Self = Self(0);
    /// Flush buffered input and emit a byte-aligned sync-flush block for immediate prefix recovery.
    pub const RBROTLI_ENC_STREAM_FLUSH: Self = Self(1);
    /// Emit all remaining input and close the Brotli stream (`ISLAST = 1`).
    pub const RBROTLI_ENC_STREAM_FINISH: Self = Self(2);
    /// Internal sentinel ensuring 32-bit enum width even under `-fshort-enums` / bare-metal AAPCS.
    pub const RBROTLI_ENC_STREAM_FORCE_U32: Self = Self(0x7fff_ffff);

    #[inline]
    fn to_rust(self) -> Option<rbrotli_enc_lib::StreamOp> {
        match self {
            Self::RBROTLI_ENC_STREAM_PROCESS => Some(rbrotli_enc_lib::StreamOp::Process),
            Self::RBROTLI_ENC_STREAM_FLUSH => Some(rbrotli_enc_lib::StreamOp::Flush),
            Self::RBROTLI_ENC_STREAM_FINISH => Some(rbrotli_enc_lib::StreamOp::Finish),
            _ => None,
        }
    }
}

/// Creates a new encoder for `quality` (`lgwin = 24`, 1 thread).
#[no_mangle]
pub extern "C" fn RBrotliEncMakeEncoder(quality: u32) -> Box<RBrotliEncoder> {
    RBrotliEncMakeEncoderWithParams(quality, 24, 1)
}

/// Creates a new encoder configured with `(quality, lgwin, num_threads)` (`lgwin == 0` uses `24`;
/// `num_threads == 0` uses all available logical cores for `quality >= 10`).
#[no_mangle]
pub extern "C" fn RBrotliEncMakeEncoderWithParams(
    quality: u32,
    lgwin: u32,
    num_threads: usize,
) -> Box<RBrotliEncoder> {
    let lgwin = if lgwin == 0 { 24 } else { lgwin };
    Box::new(RBrotliEncoder(rbrotli_enc_lib::Encoder::with_threads(
        quality,
        lgwin,
        num_threads,
    )))
}

/// Prepares a reusable raw LZ77 Shared/Compound Dictionary for `(quality, lgwin)` (`lgwin == 0`
/// selects `24`; returns null if `len > 0` and `data` is null, or if `len` exceeds
/// `SHARED_BROTLI_MAX_RAW_DICT_SIZE` / `isize::MAX`).
///
/// Streams encoded with this dictionary follow the Brotli Shared/Compound Dictionary specification
/// (`BrotliDecoderAttachDictionary(..., BROTLI_SHARED_DICTIONARY_RAW, ...)` in C `libbrotlidec`).
///
/// # Safety
/// If `len > 0`, `data` must point to `len` initialized readable bytes for this call.
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncMakeDictionary(
    data: *const u8,
    len: usize,
    quality: u32,
    lgwin: u32,
) -> Option<Box<RBrotliDictionary>> {
    if len > rbrotli_enc_lib::PreparedDictionary::MAX_RAW_LEN {
        return None;
    }
    // SAFETY: caller guarantees `data` points to `len` initialized bytes when `len > 0`.
    let slice = unsafe { raw_slice(data, len)? };
    let lgwin = if lgwin == 0 { 24 } else { lgwin };
    Some(Box::new(RBrotliDictionary(
        rbrotli_enc_lib::PreparedDictionary::with_lgwin(slice, quality, lgwin),
    )))
}

/// Frees `dict` if non-null.
#[no_mangle]
pub extern "C" fn RBrotliEncFreeDictionary(dict: Option<Box<RBrotliDictionary>>) {
    drop(dict);
}

/// Equivalent to [`RBrotliEncCompressWithDict`] with `dict = NULL`.
///
/// # Safety
/// Same requirements as [`RBrotliEncCompressWithDict`] (without `dict`).
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncCompress(
    encoder: Option<&mut RBrotliEncoder>,
    data: *const u8,
    len: usize,
    out_data: Option<&mut *mut MaybeUninit<u8>>,
    out_len: Option<&mut MaybeUninit<usize>>,
) -> bool {
    // SAFETY: Identical caller contract to `RBrotliEncCompressWithDict` with a null dictionary.
    unsafe { RBrotliEncCompressWithDict(encoder, None, data, len, out_data, out_len) }
}

/// Compresses `len` bytes at `data` with `encoder` and optional `dict` (null = no dictionary).
/// Writes to `*out_data` when non-null (capacity `*out_len`), or points `*out_data` at `encoder`'s
/// read-only internal buffer (valid until the next mutating call or [`RBrotliEncFreeEncoder`] on
/// `encoder`; must not be modified or passed to `free`), setting `*out_len` to the encoded length.
///
/// `*out_data` is always read before checking for null and must be initialized (either null or a
/// valid pointer). `*out_len` is overwritten with the total size of the encoded data; when
/// `*out_data` is null, `*out_len` is only written and never read (so it may point to
/// uninitialized memory when called from C).
///
/// From C/C++, non-null `encoder`, `dict`, `out_data`, and `out_len` pointers must be properly
/// aligned, valid for their respective accesses within live allocations for the duration of the
/// call, and mutually non-aliasing (with `encoder` exclusively accessed).
///
/// # Safety
/// - `encoder` must be a live `RBrotliEncMakeEncoder*` pointer with exclusive access.
/// - If non-null, `dict` must be a live `RBrotliEncMakeDictionary` pointer with shared read access.
/// - If `len > 0`, `data` must point to `len` initialized bytes and must not point into internal
///   buffers owned by `encoder` (for example, a prior `*out_data == NULL` result returned from the
///   same `encoder`).
/// - `out_data` (initialized) and `out_len` must be distinct, non-null, aligned, writable, and must
///   not overlap `encoder`, `dict`, or `data`.
/// - If `*out_data` is non-null, `*out_len` must be initialized and `*out_data` must point to
///   `*out_len` writable bytes that do not overlap `encoder`, `data`, `dict`, `out_data`, or
///   `out_len`.
/// - If `*out_data` is null on entry, the returned `*out_data` buffer is owned by `encoder` and
///   read-only; callers must not mutate its contents or deallocate it.
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncCompressWithDict(
    encoder: Option<&mut RBrotliEncoder>,
    dict: Option<&RBrotliDictionary>,
    data: *const u8,
    len: usize,
    out_data: Option<&mut *mut MaybeUninit<u8>>,
    out_len: Option<&mut MaybeUninit<usize>>,
) -> bool {
    let (Some(encoder), Some(out_data), Some(out_len)) = (encoder, out_data, out_len) else {
        return false;
    };
    // SAFETY: caller guarantees initialized `data` of `len` bytes when `len > 0`.
    let Some(data) = (unsafe { raw_slice(data, len) }) else {
        return false;
    };
    let out_ptr = *out_data;
    let out_buf = if out_ptr.is_null() {
        None
    } else {
        // SAFETY: caller guarantees `*out_len` is initialized whenever `*out_data` is non-null.
        let cap = unsafe { out_len.assume_init() };
        // SAFETY: when `out_ptr` is non-null, caller guarantees `*out_len` writable elements.
        let Some(buf) = (unsafe { raw_mut_slice_strict(out_ptr, cap) }) else {
            return false;
        };
        Some(buf)
    };
    let out = match dict {
        Some(dict_ref) => encoder.0.compress_with_dict(data, &dict_ref.0, out_buf),
        None => encoder.0.compress(data, out_buf),
    };
    let Some(out) = out else {
        return false;
    };
    let (internal_ptr, written_len) = (out.as_ptr() as *mut MaybeUninit<u8>, out.len());
    if out_ptr.is_null() {
        *out_data = internal_ptr;
    }
    out_len.write(written_len);
    true
}

/// Compresses `len` bytes at `data` in one shot using a reusable thread-local encoder configured
/// for `(quality, lgwin)` and optional `dict` (`NULL` = no dictionary; `lgwin == 0` selects `24`).
///
/// Writes into caller-provided `out_data` with entry capacity `*out_len` and stores the
/// compressed byte count into `*out_len`. Returns `false` on invalid arguments or if `*out_len`
/// is smaller than the compressed output.
///
/// From C/C++, non-null `dict` and `out_len` pointers must be properly aligned, valid for their
/// respective accesses within live allocations for the duration of the call, and mutually
/// non-aliasing.
///
/// # Safety
/// - If non-null, `dict` must be a live `RBrotliEncMakeDictionary` pointer with shared read access.
/// - If `len > 0`, `data` must point to `len` initialized readable bytes for this call.
/// - `out_len` must be non-null, aligned, writable, initialized with the byte capacity `*out_len`
///   of `out_data`, and must not alias `dict` or `data`.
/// - `out_data` must be non-null and point to `*out_len` writable bytes that do not alias `dict`,
///   `data`, or `out_len`.
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncCompressOneShot(
    quality: u32,
    lgwin: u32,
    dict: Option<&RBrotliDictionary>,
    data: *const u8,
    len: usize,
    out_data: *mut MaybeUninit<u8>,
    out_len: Option<&mut usize>,
) -> bool {
    let Some(out_len) = out_len else {
        return false;
    };
    if out_data.is_null() {
        return false;
    }
    let lgwin = if lgwin == 0 { 24 } else { lgwin };
    // SAFETY: caller guarantees initialized `data` of `len` bytes when `len > 0`.
    let Some(slice) = (unsafe { raw_slice(data, len) }) else {
        return false;
    };
    let cap = *out_len;
    // SAFETY: `out_data` is non-null and caller guarantees `cap` writable bytes.
    let Some(out_buf) = (unsafe { raw_mut_slice_strict(out_data, cap) }) else {
        return false;
    };
    let Some(written) = rbrotli_enc_lib::Encoder::compress_into_tls(
        quality,
        lgwin,
        slice,
        dict.map(|d| &d.0),
        out_buf,
    )
    .map(|out| out.len()) else {
        return false;
    };
    *out_len = written;
    true
}

/// Upper bound on compressed byte count for `in_size` input bytes at `quality` (saturates to
/// `SIZE_MAX` on overflow; one-shot compression returns `false` when this bound exceeds
/// `SSIZE_MAX`).
#[no_mangle]
pub extern "C" fn RBrotliEncMaxRequiredSizeForParams(quality: u32, in_size: usize) -> usize {
    rbrotli_enc_lib::Encoder::max_required_size_for(quality, in_size)
}

/// Upper bound on compressed byte count for `in_size` input bytes (returns `0` if `encoder` is
/// null, and saturates to `SIZE_MAX` on overflow; one-shot `RBrotliEncCompress*` returns `false`
/// when this bound exceeds `SSIZE_MAX`).
#[no_mangle]
pub extern "C" fn RBrotliEncMaxRequiredSize(
    encoder: Option<&RBrotliEncoder>,
    in_size: usize,
) -> usize {
    encoder.map_or(0, |enc| enc.0.max_required_size(in_size))
}

/// Frees `encoder` if non-null.
#[no_mangle]
pub extern "C" fn RBrotliEncFreeEncoder(encoder: Option<Box<RBrotliEncoder>>) {
    drop(encoder);
}

/// Reconfigures `quality` (`0..=12`) on `encoder` while retaining allocated hash tables, scratch
/// buffers, and internal output storage across subsequent calls.
#[no_mangle]
pub extern "C" fn RBrotliEncSetQuality(encoder: Option<&mut RBrotliEncoder>, quality: u32) {
    if let Some(enc) = encoder {
        enc.0.set_quality(quality);
    }
}

/// Reconfigures the LZ77 sliding window (`lgwin` clamped to `10..=30`, `0` selects `24`) for
/// subsequent [`RBrotliEncCompress`] / [`RBrotliEncCompressWithDict`] calls while retaining
/// allocated buffers and advancing hash-table virtual positions without re-zeroing across
/// standard windows.
#[no_mangle]
pub extern "C" fn RBrotliEncSetLgwin(encoder: Option<&mut RBrotliEncoder>, lgwin: u32) {
    let lgwin = if lgwin == 0 { 24 } else { lgwin };
    if let Some(enc) = encoder {
        enc.0.set_lgwin(lgwin);
    }
}

/// Shrinks or frees `encoder`'s internal output buffer when its capacity exceeds
/// `max_retained_bytes` (`0` releases it completely), invalidating any prior `*out_data == NULL`
/// pointer returned by `encoder`.
#[no_mangle]
pub extern "C" fn RBrotliEncTrimScratch(
    encoder: Option<&mut RBrotliEncoder>,
    max_retained_bytes: usize,
) {
    if let Some(enc) = encoder {
        enc.0.trim_scratch(max_retained_bytes);
    }
}

/// Creates a new streaming encoder for `quality` (`lgwin = 24`, 1 thread).
#[no_mangle]
pub extern "C" fn RBrotliEncMakeStreamingEncoder(quality: u32) -> Box<RBrotliStreamingEncoder> {
    RBrotliEncMakeStreamingEncoderWithParams(quality, 24, 1)
}

/// Creates a new streaming encoder configured with `(quality, lgwin, num_threads)` (`lgwin == 0`
/// selects `24`).
#[no_mangle]
pub extern "C" fn RBrotliEncMakeStreamingEncoderWithParams(
    quality: u32,
    lgwin: u32,
    num_threads: usize,
) -> Box<RBrotliStreamingEncoder> {
    let lgwin = if lgwin == 0 { 24 } else { lgwin };
    Box::new(RBrotliStreamingEncoder(
        rbrotli_enc_lib::StreamingEncoder::with_threads(quality, lgwin, num_threads),
    ))
}

/// Frees `encoder` if non-null.
#[no_mangle]
pub extern "C" fn RBrotliEncFreeStreamingEncoder(encoder: Option<Box<RBrotliStreamingEncoder>>) {
    drop(encoder);
}

/// Resets `encoder` for a fresh Brotli stream (clearing buffered data, framing state, and any
/// attached dictionary) while retaining allocated buffers/threads.
#[no_mangle]
pub extern "C" fn RBrotliEncStreamingReset(encoder: Option<&mut RBrotliStreamingEncoder>) {
    if let Some(enc) = encoder {
        enc.0.reset();
    }
}

/// Attaches a prepared dictionary to `encoder` before encoding starts (`dict` may be freed right
/// after this call).
#[no_mangle]
pub extern "C" fn RBrotliEncStreamingAttachDictionary(
    encoder: Option<&mut RBrotliStreamingEncoder>,
    dict: Option<&RBrotliDictionary>,
) -> bool {
    encoder
        .zip(dict)
        .is_some_and(|(enc, dict_ref)| enc.0.set_dictionary(&dict_ref.0).is_ok())
}

/// Incrementally compresses `*next_in` (`*available_in` bytes) into `*next_out` (`*available_out`
/// bytes), advancing pointers/counts in-place (`next_out` / `*next_out` may be null when
/// `*available_out == 0`; drain via [`RBrotliEncTakeOutput`]). Writes cumulative output byte count
/// (saturating to `SIZE_MAX` on 32-bit overflow) to `*total_out` when non-null.
///
/// # Safety
/// - `encoder` must be a live streaming encoder with exclusive access.
/// - `available_in` and `available_out` must be distinct, non-null, aligned, initialized, and
///   readable/writable.
/// - When `*available_in > 0`, `next_in` must be non-null, aligned, initialized, and
///   readable/writable, and `*next_in` must point to `*available_in` initialized readable bytes
///   that do not overlap internal buffers owned by `encoder` (such as a pointer returned by
///   [`RBrotliEncTakeOutput`] on the same `encoder`).
/// - When `*available_out > 0`, `next_out` must be non-null, aligned, initialized, and
///   readable/writable, and `*next_out` must point to `*available_out` writable bytes that do not
///   overlap `encoder` (or any attached dictionary), `*next_in`, `available_in`, `next_in`,
///   `available_out`, `next_out`, or `total_out`.
/// - If non-null, `total_out` must be aligned, writable, and distinct from `*next_out`.
#[no_mangle]
pub unsafe extern "C" fn RBrotliEncCompressStream(
    encoder: Option<&mut RBrotliStreamingEncoder>,
    op: RBrotliEncStreamOp,
    available_in: *mut usize,
    next_in: *mut *const u8,
    available_out: *mut usize,
    next_out: *mut *mut MaybeUninit<u8>,
    total_out: *mut usize,
) -> bool {
    (|| {
        let req_op = op.to_rust()?;
        if available_in.is_null()
            || !available_in.is_aligned()
            || available_out.is_null()
            || !available_out.is_aligned()
            || (!total_out.is_null() && !total_out.is_aligned())
        {
            return None;
        }
        let enc = encoder?;
        // SAFETY: caller guarantees initialized `available_*` pointers.
        let (avail_in, avail_out) = unsafe { (available_in.read(), available_out.read()) };

        // Chunk `avail_in > isize::MAX` (e.g. `> 2 GiB` buffers on 32-bit targets) into `isize::MAX`
        // `Process` steps so `slice::from_raw_parts` never exceeds `isize::MAX`.
        let (step_op, step_in_len) = if avail_in > isize::MAX as usize {
            (rbrotli_enc_lib::StreamOp::Process, isize::MAX as usize)
        } else {
            (req_op, avail_in)
        };

        let (in_ptr, in_slice) = if step_in_len == 0 {
            (null(), &[][..])
        } else {
            if next_in.is_null() || !next_in.is_aligned() {
                return None;
            }
            // SAFETY: when `avail_in > 0`, caller guarantees valid `next_in` and `*next_in`.
            let p = unsafe { next_in.read() };
            // SAFETY: `p` points to `step_in_len` initialized readable bytes when non-null.
            (p, unsafe { raw_slice(p, step_in_len)? })
        };
        let (out_ptr, out_slice) = if avail_out == 0 {
            (null_mut(), &mut [][..])
        } else {
            if next_out.is_null() || !next_out.is_aligned() {
                return None;
            }
            // SAFETY: when `avail_out > 0`, caller guarantees valid `next_out` and `*next_out`.
            let p = unsafe { next_out.read() };
            // SAFETY: `p` points to `avail_out` writable non-overlapping bytes when non-null.
            (p, unsafe { raw_mut_slice_clamped(p, avail_out)? })
        };
        let res = enc
            .0
            .compress_stream_uninit(step_op, in_slice, out_slice)
            .ok()?;
        let tot_out = enc.0.total_out();
        if res.bytes_consumed > 0 {
            // SAFETY: `bytes_consumed > 0` implies non-null `in_ptr` (`bytes_consumed <= step_in_len`)
            // and aligned writable `available_in` / `next_in`.
            unsafe {
                available_in.write(avail_in - res.bytes_consumed);
                next_in.write(in_ptr.add(res.bytes_consumed));
            }
        }
        if res.bytes_written > 0 {
            // SAFETY: `bytes_written > 0` implies non-null `out_ptr` (`bytes_written <= out_slice.len()`)
            // and aligned writable `available_out` / `next_out`. Re-read `available_out` so even
            // aliased `available_in == available_out` pointers stay deterministic without UB.
            unsafe {
                available_out.write(available_out.read().saturating_sub(res.bytes_written));
                next_out.write(out_ptr.add(res.bytes_written));
            }
        }
        if !total_out.is_null() {
            let tot = usize::try_from(tot_out).unwrap_or(usize::MAX);
            // SAFETY: `total_out` is non-null, aligned, writable, and distinct from `*next_out`.
            unsafe { total_out.write(tot) };
        }
        Some(())
    })()
    .is_some()
}

/// Zero-copy drain of staged output bytes (`*size == 0` drains all, else at most `*size`), writing
/// drained length to `*size` (`0` whenever null is returned and `size` is valid) and returning a
/// pointer valid until the next mutating `encoder` call (or null when `*size == 0` or on invalid
/// `encoder`).
#[no_mangle]
pub extern "C" fn RBrotliEncTakeOutput(
    encoder: Option<&mut RBrotliStreamingEncoder>,
    size: Option<&mut usize>,
) -> *const u8 {
    let Some(size_ref) = size else {
        return null();
    };
    let raw_req = *size_ref;
    *size_ref = 0;
    let Some(enc) = encoder else {
        return null();
    };
    let req = if raw_req == 0 { usize::MAX } else { raw_req };
    let chunk = enc.0.take_output(req);
    *size_ref = chunk.len();
    if chunk.is_empty() {
        null()
    } else {
        chunk.as_ptr()
    }
}

/// Returns `true` if staged compressed output bytes remain in `encoder`.
#[no_mangle]
pub extern "C" fn RBrotliEncHasMoreOutput(encoder: Option<&RBrotliStreamingEncoder>) -> bool {
    encoder.is_some_and(|enc| enc.0.has_more_output())
}

/// Returns `true` if all input ingested so far has been flushed to a byte-aligned `SyncFlush`
/// boundary and drained from `encoder`'s internal staging buffer.
#[no_mangle]
pub extern "C" fn RBrotliEncIsFlushed(encoder: Option<&RBrotliStreamingEncoder>) -> bool {
    encoder.is_some_and(|enc| enc.0.is_flushed())
}

/// Returns `true` if `encoder` has emitted `ISLAST = 1` and drained all staged output.
#[no_mangle]
pub extern "C" fn RBrotliEncIsFinished(encoder: Option<&RBrotliStreamingEncoder>) -> bool {
    encoder.is_some_and(|enc| enc.0.is_finished())
}

/// Returns true if this machine is supported by the encoder.
#[no_mangle]
pub extern "C" fn RBrotliEncIsSupported() -> bool {
    rbrotli_enc_lib::Encoder::is_supported()
}

#[cfg(test)]
mod test {
    use super::*;
    use std::ptr;

    unsafe fn compress_len(
        enc: &mut RBrotliEncoder,
        dict: Option<&RBrotliDictionary>,
        payload: &[u8],
    ) -> usize {
        let mut out_ptr = ptr::null_mut();
        let mut out_len = MaybeUninit::<usize>::uninit();
        // SAFETY: caller passes initialized `payload` and null `out_ptr`; `*out_len` may be uninit.
        let ok = unsafe {
            RBrotliEncCompressWithDict(
                Some(enc),
                dict,
                payload.as_ptr(),
                payload.len(),
                Some(&mut out_ptr),
                Some(&mut out_len),
            )
        };
        assert!(ok && !out_ptr.is_null());
        // SAFETY: `RBrotliEncCompressWithDict` initializes `*out_len` on success.
        let out_len = unsafe { out_len.assume_init() };
        assert!(out_len > 0 && out_len < usize::MAX);
        out_len
    }

    unsafe fn pump_c_stream(
        s: &mut RBrotliStreamingEncoder,
        op: RBrotliEncStreamOp,
        slice: &[u8],
        out: &mut Vec<u8>,
    ) {
        let mut scratch = [MaybeUninit::<u8>::uninit(); 17];
        let (mut next_in, mut avail_in) = (slice.as_ptr(), slice.len());
        loop {
            let (mut next_out, mut avail_out, mut tot) = (scratch.as_mut_ptr(), scratch.len(), 0);
            // SAFETY: `next_in`/`next_out`/`tot` are valid and in-bounds for this call.
            assert!(unsafe {
                RBrotliEncCompressStream(
                    Some(s),
                    op,
                    &mut avail_in,
                    &mut next_in,
                    &mut avail_out,
                    &mut next_out,
                    &mut tot,
                )
            });
            // SAFETY: `scratch.len() - avail_out` bytes were initialized by `CompressStream`.
            out.extend((0..scratch.len() - avail_out).map(|i| unsafe { scratch[i].assume_init() }));
            if avail_in == 0 && !RBrotliEncHasMoreOutput(Some(s)) {
                break;
            }
        }
    }

    fn decompress(mut comp: &[u8], dict: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        brotli_decompressor::BrotliDecompressCustomDict(
            &mut comp,
            &mut out,
            &mut [0u8; 4096],
            &mut [0u8; 4096],
            dict.to_vec(),
        )
        .unwrap();
        out
    }

    #[test]
    fn test_c_ffi_oneshot_encoder_and_dictionary_lifecycle() {
        assert!(RBrotliEncIsSupported());
        let mut enc = if cfg!(miri) {
            RBrotliEncMakeEncoderWithParams(4, 12, 1)
        } else {
            RBrotliEncMakeEncoder(5)
        };

        let dict_bytes = b"{\"service\":\"rbrotli-enc\",\"version\":\"1.0\",\"status\":\"ok\",\"headers\":{\"content-type\":\"application/json\"}}";
        let payload = b"{\"service\":\"rbrotli-enc\",\"version\":\"1.0\",\"status\":\"ok\",\"headers\":{\"content-type\":\"application/json\"},\"id\":42}";
        let (dq, dw) = if cfg!(miri) { (4, 12) } else { (5, 22) };
        assert_eq!(RBrotliEncMaxRequiredSize(None, 64), 0);
        assert!(RBrotliEncMaxRequiredSize(Some(&enc), payload.len()) > payload.len());
        RBrotliEncFreeDictionary(None);
        RBrotliEncFreeEncoder(None);

        let (mut null_chk_ptr, mut null_chk_len) = (ptr::null_mut(), MaybeUninit::uninit());
        // SAFETY: Validation checks reject `None` encoder/output arguments and `data == null` with `len > 0`.
        unsafe {
            assert!(RBrotliEncMakeDictionary(ptr::null(), 16, 5, 22).is_none());
            assert!(!RBrotliEncCompress(None, ptr::null(), 0, None, None));
            assert!(!RBrotliEncCompress(
                Some(&mut enc),
                ptr::null(),
                0,
                None,
                Some(&mut null_chk_len),
            ));
            assert!(!RBrotliEncCompress(
                Some(&mut enc),
                ptr::null(),
                0,
                Some(&mut null_chk_ptr),
                None,
            ));
            assert!(!RBrotliEncCompress(
                Some(&mut enc),
                ptr::null(),
                1,
                Some(&mut null_chk_ptr),
                Some(&mut null_chk_len),
            ));

            let dict =
                RBrotliEncMakeDictionary(dict_bytes.as_ptr(), dict_bytes.len(), dq, dw).unwrap();
            let (dlen, nlen) = (
                compress_len(&mut enc, Some(&dict), payload),
                compress_len(&mut enc, None, payload),
            );
            assert!(dlen + 20 < nlen, "dict={dlen} vs nodict={nlen}");
            RBrotliEncFreeDictionary(Some(dict));
        }
        RBrotliEncFreeEncoder(Some(enc));

        let prose = b"Information about international government policy and university research! Information about international government policy!";
        let configs: &[(u32, u32, usize)] = if cfg!(miri) {
            &[(1, 0, 1), (4, 12, 1)]
        } else {
            &[(10, 0, 1), (11, 22, 2), (5, 28, 1)]
        };
        for &(q, lgwin, threads) in configs {
            let mut enc = RBrotliEncMakeEncoderWithParams(q, lgwin, threads);
            // SAFETY: `enc` is valid; `len == 0` permits null `data`, and `*out_data == NULL` overwrites `empty_len`.
            unsafe {
                assert!(compress_len(&mut enc, None, prose) < prose.len());
                let (mut empty_out, mut empty_len) = (ptr::null_mut(), MaybeUninit::uninit());
                assert!(RBrotliEncCompress(
                    Some(&mut enc),
                    ptr::null(),
                    0,
                    Some(&mut empty_out),
                    Some(&mut empty_len),
                ));
                let empty_len = empty_len.assume_init();
                assert!(!empty_out.is_null() && empty_len > 0 && empty_len < usize::MAX);
            }
            RBrotliEncFreeEncoder(Some(enc));
        }
    }

    #[test]
    fn test_c_ffi_streaming_backpressure_dict_and_take_output() {
        let dict_raw = b"shared-dictionary-prefix-for-streaming-c-ffi-test-0123456789abcdef";
        let reps = if cfg!(miri) { 2u32 } else { 300u32 };
        let payload: Vec<u8> = (0..reps)
            .flat_map(|i| [dict_raw.as_slice(), &i.to_le_bytes()].concat())
            .collect();

        let (q, lgwin) = if cfg!(miri) { (0, 12) } else { (6, 20) };
        let mut stream = RBrotliEncMakeStreamingEncoderWithParams(q, lgwin, 1);
        assert!(!RBrotliEncStreamingAttachDictionary(None, None));
        assert!(RBrotliEncTakeOutput(None, None).is_null());
        let s0 = RBrotliEncMakeStreamingEncoder(1);
        RBrotliEncFreeStreamingEncoder(Some(s0));
        // SAFETY: `dict_raw` is valid for `dict_raw.len()` bytes; freeing `dict` right after attach tests retention.
        let dict = unsafe { RBrotliEncMakeDictionary(dict_raw.as_ptr(), dict_raw.len(), q, lgwin) }
            .unwrap();
        assert!(RBrotliEncStreamingAttachDictionary(
            Some(&mut stream),
            Some(&dict)
        ));
        RBrotliEncFreeDictionary(Some(dict));

        let (mut out_compressed, mid) = (Vec::new(), payload.len() / 2);
        for (slice, op) in [
            (
                &payload[..mid],
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_PROCESS,
            ),
            (&[][..], RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FLUSH),
            (
                &payload[mid..],
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FINISH,
            ),
        ] {
            // SAFETY: `stream` and `slice` are valid and non-aliasing.
            unsafe { pump_c_stream(&mut stream, op, slice, &mut out_compressed) };
        }
        assert!(RBrotliEncIsFinished(Some(&stream)));
        assert_eq!(decompress(&out_compressed, dict_raw), payload);

        let (mut next_in, mut avail_in, mut zero_out) = (payload.as_ptr(), payload.len(), 0usize);
        let mut taken = Vec::new();
        RBrotliEncStreamingReset(Some(&mut stream));
        // SAFETY: `stream` is valid; `avail_out == 0` permits `next_out == NULL`.
        unsafe {
            while !RBrotliEncIsFinished(Some(&stream)) {
                assert!(RBrotliEncCompressStream(
                    Some(&mut stream),
                    RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FINISH,
                    &mut avail_in,
                    &mut next_in,
                    &mut zero_out,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ));
                let mut sz = 0usize;
                let ptr = RBrotliEncTakeOutput(Some(&mut stream), Some(&mut sz));
                if sz > 0 {
                    taken.extend_from_slice(std::slice::from_raw_parts(ptr, sz));
                }
            }
        }
        RBrotliEncFreeStreamingEncoder(None);
        assert!(!RBrotliEncIsFlushed(None));

        // Zero-copy (`avail_out == 0`) `FLUSH` while prior staged output is still queued must
        // append the remaining tail + RFC 7932 §9.2 sync-flush block so draining via
        // `RBrotliEncTakeOutput` completes the flush cleanly and lets subsequent `PROCESS` work.
        let mut zc =
            RBrotliEncMakeStreamingEncoderWithParams(0, if cfg!(miri) { 12 } else { 18 }, 1);
        let zc_first = vec![b'z'; if cfg!(miri) { 1024 } else { 200_000 }];
        let zc_second = b"tail after zero-copy flush!";
        let mut zc_out = Vec::new();
        // SAFETY: `zc` and input buffers are valid; `avail_out == 0` permits `next_out == NULL`.
        unsafe {
            let (mut in_p, mut in_n, mut z_out) = (zc_first.as_ptr(), zc_first.len(), 0usize);
            assert!(RBrotliEncCompressStream(
                Some(&mut zc),
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_PROCESS,
                &mut in_n,
                &mut in_p,
                &mut z_out,
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            assert_eq!(in_n, 0);
            assert!(!RBrotliEncIsFlushed(Some(&zc)));

            let mut zero_in = 0usize;
            assert!(RBrotliEncCompressStream(
                Some(&mut zc),
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FLUSH,
                &mut zero_in,
                ptr::null_mut(),
                &mut z_out,
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            let mut sz = 0usize;
            let p = RBrotliEncTakeOutput(Some(&mut zc), Some(&mut sz));
            assert!(!p.is_null() && sz > 0);
            zc_out.extend_from_slice(std::slice::from_raw_parts(p, sz));
            assert!(!RBrotliEncHasMoreOutput(Some(&zc)));
            assert!(RBrotliEncIsFlushed(Some(&zc)));

            let (mut in2_p, mut in2_n) = (zc_second.as_ptr(), zc_second.len());
            assert!(RBrotliEncCompressStream(
                Some(&mut zc),
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FINISH,
                &mut in2_n,
                &mut in2_p,
                &mut z_out,
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            assert_eq!(in2_n, 0);
            let mut sz2 = 0usize;
            let p2 = RBrotliEncTakeOutput(Some(&mut zc), Some(&mut sz2));
            assert!(!p2.is_null() && sz2 > 0);
            zc_out.extend_from_slice(std::slice::from_raw_parts(p2, sz2));
            assert!(RBrotliEncIsFinished(Some(&zc)));
        }
        RBrotliEncFreeStreamingEncoder(Some(zc));
        let mut expected_zc = zc_first;
        expected_zc.extend_from_slice(zc_second);
        assert_eq!(decompress(&zc_out, &[]), expected_zc);

        RBrotliEncFreeStreamingEncoder(Some(stream));
        assert_eq!(decompress(&taken, &[]), payload);
    }

    #[test]
    fn test_c_ffi_invalid_op_aliasing_provenance_and_dict_lgwin_zero() {
        let (mut enc, mut stream) = if cfg!(miri) {
            (
                RBrotliEncMakeEncoderWithParams(4, 12, 1),
                RBrotliEncMakeStreamingEncoderWithParams(0, 12, 1),
            )
        } else {
            (
                RBrotliEncMakeEncoderWithParams(5, 0, 1),
                RBrotliEncMakeStreamingEncoderWithParams(4, 0, 1),
            )
        };

        let mut big_dict =
            b"PREFIX_IN_4KIB_DICT_INDEXED_WHEN_LGWIN_IS_ZERO_0123456789ABCDEF!".to_vec();
        let prefix = big_dict.clone();
        big_dict.resize(if cfg!(miri) { 1200 } else { 4096 }, b'.');
        let rep = [b'X'; 512];

        assert_eq!(
            RBrotliEncMaxRequiredSize(Some(&enc), usize::MAX),
            usize::MAX
        );

        // SAFETY: exercises FFI pointer provenance, aliased 0-count pointers, out-of-range ops,
        // `isize::MAX + 1` bounds, `lgwin == 0` dictionary default, and small caller buffers.
        unsafe {
            // 1. Out-of-range `RBrotliEncStreamOp` values return `false` without discriminant UB.
            let mut zero = 0usize;
            for bad_op in [99 as RawStreamOp, u16::MAX as RawStreamOp] {
                assert!(!RBrotliEncCompressStream(
                    Some(&mut stream),
                    RBrotliEncStreamOp(bad_op),
                    &mut zero,
                    ptr::null_mut(),
                    &mut zero,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ));
            }

            // 2. Aliased `&mut zero` across `available_in`, `available_out`, and `total_out` is sound.
            let alias_ptr: *mut usize = &mut zero;
            assert!(RBrotliEncCompressStream(
                Some(&mut stream),
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FINISH,
                alias_ptr,
                ptr::null_mut(),
                alias_ptr,
                ptr::null_mut(),
                alias_ptr,
            ));
            let mut drain_sz = 0usize;
            let p = RBrotliEncTakeOutput(Some(&mut stream), Some(&mut drain_sz));
            assert!(!p.is_null() && drain_sz > 0 && RBrotliEncIsFinished(Some(&stream)));

            // 3. Caller-owned buffer `< max_required_size` succeeds when output fits and preserves
            //    mutable provenance on `*out_data` (verified by mutating and freeing via `Box::from_raw`).
            assert!(RBrotliEncMaxRequiredSize(Some(&enc), rep.len()) > 96);
            let raw_box = Box::into_raw(vec![MaybeUninit::<u8>::uninit(); 96].into_boxed_slice());
            let base_ptr = raw_box.cast::<MaybeUninit<u8>>();
            let (mut out_ptr, mut out_len) = (base_ptr, MaybeUninit::new(96usize));
            assert!(RBrotliEncCompress(
                Some(&mut enc),
                rep.as_ptr(),
                rep.len(),
                Some(&mut out_ptr),
                Some(&mut out_len),
            ));
            assert_eq!(out_ptr, base_ptr);
            let out_len = out_len.assume_init();
            assert!(out_len > 0 && out_len <= 96);
            let comp_copy: Vec<u8> = (0..out_len)
                .map(|i| out_ptr.add(i).read().assume_init())
                .collect();
            assert_eq!(decompress(&comp_copy, &[]), rep);
            // Mutate through returned `out_ptr` to prove mutable provenance was not downgraded!
            out_ptr.write(MaybeUninit::new(0xAA));

            // Too-small caller buffer (2 bytes) returns `false` without clobbering `out_ptr`.
            let mut tiny_len = MaybeUninit::new(2usize);
            assert!(!RBrotliEncCompress(
                Some(&mut enc),
                rep.as_ptr(),
                rep.len(),
                Some(&mut out_ptr),
                Some(&mut tiny_len),
            ));
            assert_eq!(out_ptr, base_ptr);

            // Non-null `*out_data` with `*out_len > isize::MAX` fails cleanly before slicing.
            let mut bad_cap = MaybeUninit::new((isize::MAX as usize) + 1);
            assert!(!RBrotliEncCompress(
                Some(&mut enc),
                ptr::null(),
                0,
                Some(&mut out_ptr),
                Some(&mut bad_cap),
            ));
            assert_eq!(out_ptr, base_ptr);
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(base_ptr, 96)));

            // 4. `RBrotliEncMakeDictionary(..., lgwin = 0)` defaults to `lgwin = 24` (not `10`),
            //    so the prefix at offset 0 of a `> 1008 B` dictionary is indexed and matched.
            let dq0 = if cfg!(miri) { 4 } else { 5 };
            let dict0 =
                RBrotliEncMakeDictionary(big_dict.as_ptr(), big_dict.len(), dq0, 0).unwrap();
            let with_dict = compress_len(&mut enc, Some(&dict0), &prefix);
            let no_dict = compress_len(&mut enc, None, &prefix);
            assert!(
                with_dict + 20 < no_dict,
                "lgwin=0 dict failed to match 4KiB prefix: {with_dict} vs {no_dict}"
            );

            // 5. Lengths `> isize::MAX` and `> MAX_RAW_LEN` are rejected without slice UB.
            let over_isize = (isize::MAX as usize) + 1;
            let (mut out_p, mut out_n) = (ptr::null_mut(), MaybeUninit::uninit());
            assert!(!RBrotliEncCompress(
                Some(&mut enc),
                rep.as_ptr(),
                over_isize,
                Some(&mut out_p),
                Some(&mut out_n),
            ));
            assert!(RBrotliEncMakeDictionary(rep.as_ptr(), over_isize, 5, 24).is_none());
            assert!(RBrotliEncMakeDictionary(
                rep.as_ptr(),
                rbrotli_enc_lib::PreparedDictionary::MAX_RAW_LEN + 1,
                5,
                24
            )
            .is_none());

            // 6. Aliased `&zero` across `available_in`, `available_out`, and `total_out` on
            //    `PROCESS` after reset is sound, `FORCE_U32` sentinel is rejected as an op, and
            //    bounded `RBrotliEncTakeOutput` (`*size > 0`) zeroes `*size` whenever returning `NULL`.
            RBrotliEncStreamingReset(Some(&mut stream));
            let mut shared_zero = 0usize;
            let shared_ptr: *mut usize = &mut shared_zero;
            assert!(RBrotliEncCompressStream(
                Some(&mut stream),
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_PROCESS,
                shared_ptr,
                ptr::null_mut(),
                shared_ptr,
                ptr::null_mut(),
                shared_ptr,
            ));
            assert!(!RBrotliEncCompressStream(
                Some(&mut stream),
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FORCE_U32,
                shared_ptr,
                ptr::null_mut(),
                shared_ptr,
                ptr::null_mut(),
                shared_ptr,
            ));

            let mut bounded_cap = 4096usize;
            assert!(RBrotliEncTakeOutput(None, Some(&mut bounded_cap)).is_null());
            assert_eq!(bounded_cap, 0);
            bounded_cap = 4096;
            assert!(RBrotliEncTakeOutput(Some(&mut stream), Some(&mut bounded_cap)).is_null());
            assert_eq!(bounded_cap, 0);
            assert!(RBrotliEncCompressStream(
                Some(&mut stream),
                RBrotliEncStreamOp::RBROTLI_ENC_STREAM_FINISH,
                shared_ptr,
                ptr::null_mut(),
                shared_ptr,
                ptr::null_mut(),
                ptr::null_mut(),
            ));

            // 7. Concurrent shared `&` queries across threads and cross-thread free (`Send + Sync`).
            let fresh_enc = RBrotliEncMakeEncoderWithParams(0, 10, 1);
            let (enc_ref, stream_ref) = (&*fresh_enc, &*stream);
            std::thread::scope(|s| {
                let t1 = s.spawn(move || {
                    assert!(RBrotliEncMaxRequiredSize(Some(enc_ref), 128) >= 128);
                    assert!(RBrotliEncHasMoreOutput(Some(stream_ref)));
                    assert!(!RBrotliEncIsFinished(Some(stream_ref)));
                });
                let t2 = s.spawn(move || {
                    assert!(RBrotliEncMaxRequiredSize(Some(enc_ref), 1024) >= 1024);
                    assert!(RBrotliEncHasMoreOutput(Some(stream_ref)));
                    assert!(!RBrotliEncIsFinished(Some(stream_ref)));
                });
                t1.join().unwrap();
                t2.join().unwrap();
            });
            std::thread::spawn(move || {
                RBrotliEncFreeEncoder(Some(fresh_enc));
            })
            .join()
            .unwrap();

            // 8. Null guards and `RBrotliEncSetLgwin` / `RBrotliEncSetQuality` /
            // `RBrotliEncMaxRequiredSizeForParams` / `RBrotliEncCompressOneShot` / `RBrotliEncTrimScratch`.
            let prose = b"Information about international government policy and university research! Information about international government policy!";
            RBrotliEncSetQuality(None, 5);
            RBrotliEncSetLgwin(None, 22);
            RBrotliEncTrimScratch(None, 0);
            assert_eq!(
                RBrotliEncMaxRequiredSizeForParams(5, 1024),
                RBrotliEncMaxRequiredSize(Some(&enc), 1024)
            );
            assert_eq!(
                RBrotliEncMaxRequiredSizeForParams(11, usize::MAX),
                usize::MAX
            );
            RBrotliEncSetLgwin(Some(&mut enc), 10);
            assert!(compress_len(&mut enc, None, &rep) < rep.len());
            RBrotliEncSetLgwin(Some(&mut enc), 0);
            assert!(compress_len(&mut enc, None, prose) < prose.len());
            RBrotliEncSetLgwin(Some(&mut enc), 26);
            assert!(compress_len(&mut enc, None, prose) < prose.len());
            for &q_sw in miri_qs() {
                RBrotliEncSetQuality(Some(&mut enc), q_sw);
                assert_eq!(
                    RBrotliEncMaxRequiredSizeForParams(q_sw, prose.len()),
                    RBrotliEncMaxRequiredSize(Some(&enc), prose.len())
                );
                let mut out_ptr: *mut MaybeUninit<u8> = ptr::null_mut();
                let mut out_len = MaybeUninit::uninit();
                assert!(RBrotliEncCompress(
                    Some(&mut enc),
                    prose.as_ptr(),
                    prose.len(),
                    Some(&mut out_ptr),
                    Some(&mut out_len),
                ));
                let out_len = out_len.assume_init();
                let streamed = std::slice::from_raw_parts(out_ptr as *const u8, out_len).to_vec();
                assert_eq!(decompress(&streamed, &[]), prose);

                let cap = RBrotliEncMaxRequiredSizeForParams(q_sw, prose.len());
                let mut tls_buf = vec![MaybeUninit::<u8>::uninit(); cap];
                let mut tls_len = cap;
                assert!(RBrotliEncCompressOneShot(
                    q_sw,
                    26,
                    None,
                    prose.as_ptr(),
                    prose.len(),
                    tls_buf.as_mut_ptr(),
                    Some(&mut tls_len),
                ));
                let tls_bytes = tls_buf[..tls_len]
                    .iter()
                    .map(|b| b.assume_init())
                    .collect::<Vec<_>>();
                assert_eq!(tls_bytes, streamed);
            }
            // One-shot TLS with dictionary, lgwin=0, empty input, and error guards.
            let mut out = vec![
                MaybeUninit::<u8>::uninit();
                RBrotliEncMaxRequiredSizeForParams(9, prose.len().max(prefix.len()))
            ];
            let mut empty_len = out.len();
            assert!(RBrotliEncCompressOneShot(
                1,
                0,
                None,
                ptr::null(),
                0,
                out.as_mut_ptr(),
                Some(&mut empty_len),
            ));
            assert_eq!(
                decompress(
                    &out[..empty_len]
                        .iter()
                        .map(|b| b.assume_init())
                        .collect::<Vec<_>>(),
                    &[],
                ),
                b""
            );
            let mut d_len = out.len();
            assert!(RBrotliEncCompressOneShot(
                0,
                0,
                Some(&dict0),
                prefix.as_ptr(),
                prefix.len(),
                out.as_mut_ptr(),
                Some(&mut d_len),
            ));
            let d_out = out[..d_len]
                .iter()
                .map(|b| b.assume_init())
                .collect::<Vec<_>>();
            assert_eq!(decompress(&d_out, &big_dict), prefix);
            assert!(!RBrotliEncCompressOneShot(
                5,
                22,
                None,
                prose.as_ptr(),
                prose.len(),
                ptr::null_mut(),
                Some(&mut d_len),
            ));
            assert!(!RBrotliEncCompressOneShot(
                5,
                22,
                None,
                prose.as_ptr(),
                prose.len(),
                out.as_mut_ptr(),
                None,
            ));
            assert!(!RBrotliEncCompressOneShot(
                5,
                22,
                None,
                ptr::null(),
                prose.len(),
                out.as_mut_ptr(),
                Some(&mut d_len),
            ));
            let mut over_cap = (isize::MAX as usize) + 1;
            assert!(!RBrotliEncCompressOneShot(
                5,
                22,
                None,
                ptr::null(),
                0,
                out.as_mut_ptr(),
                Some(&mut over_cap),
            ));
            let mut tiny_len = 1usize;
            assert!(!RBrotliEncCompressOneShot(
                5,
                22,
                None,
                prose.as_ptr(),
                prose.len(),
                out.as_mut_ptr(),
                Some(&mut tiny_len),
            ));
            RBrotliEncTrimScratch(Some(&mut enc), 64);
            assert!(compress_len(&mut enc, None, &rep) < rep.len());
            RBrotliEncTrimScratch(Some(&mut enc), 0);
            assert!(compress_len(&mut enc, None, &rep) < rep.len());

            RBrotliEncFreeDictionary(Some(dict0));
            RBrotliEncFreeStreamingEncoder(Some(stream));
            RBrotliEncFreeEncoder(Some(enc));
        }
    }

    #[inline]
    const fn miri_qs() -> &'static [u32] {
        if cfg!(miri) {
            &[0, 5]
        } else {
            &[0, 1, 5, 9]
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_c_ffi_64k_fiber_stack() {
        let stack_bytes = if cfg!(debug_assertions) {
            128 * 1024
        } else {
            64 * 1024
        };
        std::thread::Builder::new()
            .name("ffi_fiber_64k".into())
            .stack_size(stack_bytes)
            .spawn(|| {
                let payload = b"Fiber 64KiB stack C FFI payload with UTF-8 prose! ".repeat(800);
                for q in [0u32, 1, 5, 9, 11] {
                    let mut enc = RBrotliEncMakeEncoderWithParams(q, 22, 1);
                    // SAFETY: `enc` and `payload` are valid; `compress_len` initializes outputs.
                    unsafe {
                        let c1 = compress_len(&mut enc, None, &payload);
                        assert!(c1 < payload.len());
                        RBrotliEncSetLgwin(Some(&mut enc), 24);
                        let c2 = compress_len(&mut enc, None, &payload);
                        assert!(c2 < payload.len());
                        RBrotliEncTrimScratch(Some(&mut enc), 0);
                    }
                    RBrotliEncFreeEncoder(Some(enc));
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn test_c_header_in_sync() {
        let generated = include_str!(concat!(env!("OUT_DIR"), "/rbrotli_enc.h"));
        let checked_in = include_str!("../rbrotli_enc.h");
        assert_eq!(
            checked_in, generated,
            "clib/rbrotli_enc.h is out of sync; re-run with RBROTLI_UPDATE_HEADER=1 cargo build -p rbrotli-enc-clib"
        );
    }
}

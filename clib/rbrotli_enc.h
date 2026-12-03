#ifndef RBROTLI_ENC_RBROTLI_ENC_H
#define RBROTLI_ENC_RBROTLI_ENC_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct RBrotliEncoder RBrotliEncoder;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Creates a new encoder for a given quality.
 */
RBrotliEncoder *RBrotliEncMakeEncoder(uint32_t quality);

/**
 * Compresses `len` bytes of data starting at `*data` using `encoder`, writing the result to
 * `**out_data` if `*out_data` is not a null pointer. Otherwise, `*out_data` is modified to point
 * to an internal buffer containing the encoded bytes, which will be valid at least until the
 * next call to any `RBrotliEnc*` function on the same encoder.
 *
 * `*out_data` is always read before checking for null and must be initialized (either null or a
 * valid pointer). `*out_len` is overwritten with the total size of the encoded data; when
 * `*out_data` is null, `*out_len` is only written and never read (so it may point to
 * uninitialized memory when called from C, per UCG#414).
 *
 * If this function returns `true`, the first `*out_len` bytes pointed at by `*out_data` will be
 * initialized.
 *
 * From C/C++, non-null `encoder`, `out_data`, and `out_len` pointers must be properly aligned,
 * valid for their respective accesses within live allocations for the duration of the call, and
 * mutually non-aliasing (with `encoder` exclusively accessed).
 *
 * # Safety
 * - If `len > 0`, `data` must be valid for reads of `len` initialized bytes within a single live
 *   allocation, and the memory must not be mutated for the duration of the call.
 * - `*out_data` must be initialized (either null or a valid pointer).
 * - If `*out_data` is not a null pointer, `*out_len` must be initialized, `*out_data` must be
 *   valid for writes of at least `*out_len` bytes within a single live allocation, and that memory
 *   must be exclusively accessed during the call (no overlap with `data`, `out_data`, `out_len`,
 *   `encoder`, or concurrent accesses).
 */
bool RBrotliEncCompress(RBrotliEncoder *encoder,
                        const uint8_t *data,
                        uintptr_t len,
                        uint8_t **out_data,
                        uintptr_t *out_len);

/**
 * Returns an upper bound on the number of bytes needed to encode `in_size` bytes of data with the
 * given encoder, or `0` if `encoder` is null.
 */
uintptr_t RBrotliEncMaxRequiredSize(const RBrotliEncoder *encoder, uintptr_t in_size);

/**
 * Frees `encoder`. Does nothing if `encoder` is null.
 */
void RBrotliEncFreeEncoder(RBrotliEncoder *encoder);

/**
 * Returns true if this machine is supported by the encoder.
 */
bool RBrotliEncIsSupported(void);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif /* RBROTLI_ENC_RBROTLI_ENC_H */

/* rsx_preamble.c - freestanding preamble for rustc_codegen_c on
 * RSX-11M-Plus (target pdp11-dec-rsx11m, pointer-width 16).
 *
 * Replaces rustc_codegen_c's src/c/preamble.c, which the handoff
 * (doc/rsx11m-rust-codegen-c-handoff.md section 2.1) identifies as
 * blocking: unconditional __int128 requirement, 64/32-only pointer
 * aliases, TLS, weak symbols, setjmp/longjmp unwind path, and
 * math/atomic/host headers.
 *
 * Selection: rustc_codegen_c picks this preamble when the target's
 * arch is "pdp11" (module.rs preamble_for); every other target keeps
 * the host preamble.  This file must stay in sync with the backend
 * copy at <rustc_codegen_c>/src/c/rsx_preamble.c (build-rustic-rsx.sh
 * will automate the copy; handoff 4.2).
 *
 * Profile contract (handoff sections 3.1/3.2, R1):
 *   - 16-bit pointer-width integers: __rustc_usize/__rustc_isize are
 *     the exact names type_of.rs renders for CTypeKind::PtrWidth.
 *   - No __int128, no _Float16/_Float128: 128-bit and floating-point
 *     uses are REJECTED (their types/helpers are simply absent, so
 *     generated C fails to compile - no fake typedefs, no truncation).
 *   - No TLS, no weak symbols, no setjmp/longjmp, no unwind: the
 *     panic=abort profile emits no unwind code.
 *   - Overflow helpers use the bitwise (non-widening) forms at every
 *     supported width; the host preamble's widening approach needs
 *     int64 -> int128 for u64/i64, which this target does not have.
 *     All arithmetic goes through uint32_t/uint64_t intermediates:
 *     under xgcc -mint16, int is 16-bit, and promoting narrow
 *     operands to int would itself overflow (handoff 3.2).
 *   - Word-order caveat (handoff 3.1): rustc is told target-endian
 *     "little", which matches PDP-11 byte order within a word.  A
 *     multi-word scalar (i32/u32 and wider) in RUST memory is
 *     low-word-first, while GCC native C stores the high word first.
 *     The R1 profile keeps every value in native C scalars and never
 *     lets rustc interpret multi-word bytes; representation-observing
 *     operations (transmute, to_le_bytes, multi-word statics) are out
 *     of scope until the endian contract is qualified (R3).
 */

#ifndef __RSX_PREAMBLE
#define __RSX_PREAMBLE

/* Freestanding headers only (xgcc -ffreestanding provides these). */
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdarg.h>

/* Extern declarations matching module.rs's declared_fns set (the
 * backend suppresses re-emitting declarations for these names, so
 * they must appear here).  Definitions come at link time from
 * GCC.OLB (libgcc + rsxlib string/stdio) and the RSX executive;
 * generated C must not define them. */
void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t);
void *memmove(void *, const void *, size_t);
int memcmp(const void *, const void *, size_t);
void abort(void);

/* Pointer-width integers: 16-bit on pdp11-dec-rsx11m (rustc target
 * pointer-width 16; xgcc -m45 pointers are 16-bit words). */
typedef uint16_t __rustc_usize;
typedef int16_t  __rustc_isize;

/* ---- Portable bit-manipulation helpers (host preamble, minus 128-bit) ---- */

static inline uint16_t __rustc_bswap16(uint16_t x) {
  return (uint16_t)((x >> 8) | (x << 8));
}

static inline uint32_t __rustc_bswap32(uint32_t x) {
  x = ((x & 0xFF00FF00u) >> 8) | ((x & 0x00FF00FFu) << 8);
  return (x >> 16) | (x << 16);
}

static inline uint64_t __rustc_bswap64(uint64_t x) {
  x = ((x & 0xFF00FF00FF00FF00ULL) >> 8) | ((x & 0x00FF00FF00FF00FFULL) << 8);
  x = ((x & 0xFFFF0000FFFF0000ULL) >> 16) | ((x & 0x0000FFFF0000FFFFULL) << 16);
  return (x >> 32) | (x << 32);
}

static inline int __rustc_clz32(uint32_t x) {
  int n = 0;
  if ((x & 0xFFFF0000u) == 0) { n += 16; x <<= 16; }
  if ((x & 0xFF000000u) == 0) { n += 8;  x <<= 8; }
  if ((x & 0xF0000000u) == 0) { n += 4;  x <<= 4; }
  if ((x & 0xC0000000u) == 0) { n += 2;  x <<= 2; }
  if ((x & 0x80000000u) == 0) { n += 1; }
  return n;
}

static inline int __rustc_clz64(uint64_t x) {
  uint32_t hi = (uint32_t)(x >> 32);
  if (hi != 0) return __rustc_clz32(hi);
  return 32 + __rustc_clz32((uint32_t)x);
}

static inline int __rustc_ctz32(uint32_t x) {
  int n = 0;
  if ((x & 0x0000FFFFu) == 0) { n += 16; x >>= 16; }
  if ((x & 0x000000FFu) == 0) { n += 8;  x >>= 8; }
  if ((x & 0x0000000Fu) == 0) { n += 4;  x >>= 4; }
  if ((x & 0x00000003u) == 0) { n += 2;  x >>= 2; }
  if ((x & 0x00000001u) == 0) { n += 1; }
  return n;
}

static inline int __rustc_ctz64(uint64_t x) {
  uint32_t lo = (uint32_t)x;
  if (lo != 0) return __rustc_ctz32(lo);
  return 32 + __rustc_ctz32((uint32_t)(x >> 32));
}

static inline int __rustc_popcount32(uint32_t x) {
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x & 0x33333333u) >> 2);
  x = (x + (x >> 4)) & 0x0F0F0F0Fu;
  return (int)((x * 0x01010101u) >> 24);
}

static inline int __rustc_popcount64(uint64_t x) {
  x = x - ((x >> 1) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x & 0x3333333333333333ULL) >> 2);
  x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
  return (int)((x * 0x0101010101010101ULL) >> 56);
}

/* ---- Overflow detection: bitwise (non-widening) forms ----
 *
 * Unsigned: all arithmetic in the `wide` unsigned type (wrapping is
 * defined); overflow is truncation.
 * Signed (narrow widths): arithmetic in the signed wide type; the
 * sum/difference/product of two narrow values always fits, and
 * overflow is detected by comparing against the truncated result.
 * Signed i64: no wider type exists, so use the host preamble's
 * 128-bit bitwise pattern at 64 bits (unsigned arithmetic plus one
 * implementation-defined unsigned->signed conversion, which GCC
 * defines as modular).
 */

#define RUSTC_DEFINE_OVERFLOW(suffix, type, wide) \
  static inline _Bool __rustc_add_overflow_##suffix(type a, type b, type *r) { \
    wide w = (wide)a + (wide)b; \
    *r = (type)w; \
    return w != (wide)*r; \
  } \
  static inline _Bool __rustc_sub_overflow_##suffix(type a, type b, type *r) { \
    wide w = (wide)a - (wide)b; \
    *r = (type)w; \
    return w != (wide)*r; \
  } \
  static inline _Bool __rustc_mul_overflow_##suffix(type a, type b, type *r) { \
    wide w = (wide)a * (wide)b; \
    *r = (type)w; \
    return w != (wide)*r; \
  }

/* Unsigned widths: uint32_t intermediates for the narrow types
 * (int is 16-bit under -mint16; uint16_t operands would promote to
 * signed int and a u16 product could overflow it), uint64_t for
 * uint32_t.  Signed narrow widths: the sum/difference/product of two
 * i8/i16 values always fits int32_t, and of two i32 values fits
 * int64_t, so signed wrapping in `wide` cannot occur and the same
 * truncation comparison is exact and free of UB. */
RUSTC_DEFINE_OVERFLOW(u8,  uint8_t,  uint32_t)
RUSTC_DEFINE_OVERFLOW(u16, uint16_t, uint32_t)
RUSTC_DEFINE_OVERFLOW(u32, uint32_t, uint64_t)
RUSTC_DEFINE_OVERFLOW(u64, uint64_t, uint64_t)
RUSTC_DEFINE_OVERFLOW(i8,  int8_t,  int32_t)
RUSTC_DEFINE_OVERFLOW(i16, int16_t, int32_t)
RUSTC_DEFINE_OVERFLOW(i32, int32_t, int64_t)

/* Signed i64: bitwise pattern (host preamble's i128 form at 64 bits). */
static inline _Bool __rustc_add_overflow_i64(int64_t a, int64_t b, int64_t *r) {
  uint64_t ua = (uint64_t)a, ub = (uint64_t)b;
  *r = (int64_t)(ua + ub);
  return (int64_t)((~(ua ^ ub)) & ((uint64_t)*r ^ ua)) < 0;
}
static inline _Bool __rustc_sub_overflow_i64(int64_t a, int64_t b, int64_t *r) {
  uint64_t ua = (uint64_t)a, ub = (uint64_t)b;
  *r = (int64_t)(ua - ub);
  return (int64_t)((ua ^ ub) & ((uint64_t)*r ^ ua)) < 0;
}
static inline _Bool __rustc_mul_overflow_i64(int64_t a, int64_t b, int64_t *r) {
  *r = a * b;
  if (a == 0) return 0;
  return *r / a != b;
}

/* Pointer-width overflow aliases: pointer width is 16 on this target. */
#define __rustc_add_overflow_usize __rustc_add_overflow_u16
#define __rustc_sub_overflow_usize __rustc_sub_overflow_u16
#define __rustc_mul_overflow_usize __rustc_mul_overflow_u16
#define __rustc_add_overflow_isize __rustc_add_overflow_i16
#define __rustc_sub_overflow_isize __rustc_sub_overflow_i16
#define __rustc_mul_overflow_isize __rustc_mul_overflow_i16

#undef RUSTC_DEFINE_OVERFLOW

#endif /* __RSX_PREAMBLE */

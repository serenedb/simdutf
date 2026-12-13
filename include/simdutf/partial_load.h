#ifndef SIMDUTF_PARTIAL_LOAD_H
#define SIMDUTF_PARTIAL_LOAD_H

// Loads of the last bytes of an input into a vector register, with no store to
// the stack: the vector loads of a block copied there wait until the narrower
// stores of the copy reach the cache. simdjson loads the last block of its
// input with them too, from public headers that C++11 programs include, so
// this header needs C++11 only and none of simdutf's other headers.

#include <cstddef>
#include <cstdint>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_AMD64)) && !defined(_M_ARM64EC)
  #define SIMDUTF_PARTIAL_LOAD_X86_64 1
  #include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  #define SIMDUTF_PARTIAL_LOAD_ARM64 1
  #include <arm_neon.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
  #define SIMDUTF_PARTIAL_LOAD_INLINE __forceinline
  #define SIMDUTF_PARTIAL_LOAD_TARGET(T)
#else
  #define SIMDUTF_PARTIAL_LOAD_INLINE inline __attribute__((always_inline))
  // The callers are compiled for instruction sets that include these.
  #define SIMDUTF_PARTIAL_LOAD_TARGET(T) __attribute__((target(T)))
#endif

namespace simdutf {
namespace internal {

// shift_tail_mask + 16 - n holds the byte indexes that move the last n bytes
// of a 16-byte register to its front, followed by indexes with the high bit
// set, for which byte shuffles give zeros.
alignas(16) static const uint8_t shift_tail_mask[32] = {
    0,    1,    2,    3,    4,    5,    6,    7,    8,    9,    10,
    11,   12,   13,   14,   15,   0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};

// The n < 16 bytes at ptr, and only those, in two little-endian words,
// followed by fill bytes.
SIMDUTF_PARTIAL_LOAD_INLINE void load_small_words(const uint8_t *ptr, size_t n,
                                                  uint8_t fill, uint64_t &lo,
                                                  uint64_t &hi) {
  const uint64_t fills = 0x0101010101010101 * fill;
  lo = fills;
  hi = fills;
  if (n >= 8) {
    std::memcpy(&lo, ptr, 8);
    if (n > 8) {
      // The 8 bytes ending at ptr + n overlap lo: keep their last n - 8.
      uint64_t tail;
      std::memcpy(&tail, ptr + n - 8, 8);
      hi = (tail >> (8 * (16 - n))) | (fills << (8 * (n - 8)));
    }
  } else if (n >= 4) {
    uint32_t first, last;
    std::memcpy(&first, ptr, 4);
    std::memcpy(&last, ptr + n - 4, 4);
    lo = first | (uint64_t(last) << (8 * (n - 4))) | (fills << (8 * n));
  } else if (n > 0) {
    lo = ptr[0] | (uint64_t(ptr[n / 2]) << (8 * (n / 2))) |
         (uint64_t(ptr[n - 1]) << (8 * (n - 1))) | (fills << (8 * n));
  }
}

#if defined(SIMDUTF_PARTIAL_LOAD_X86_64)

// The n < 16 bytes at ptr followed by fill bytes. Reads no byte outside
// [begin, ptr + n).
SIMDUTF_PARTIAL_LOAD_TARGET("ssse3")
SIMDUTF_PARTIAL_LOAD_INLINE __m128i load_partial_16(const uint8_t *ptr,
                                                    size_t n,
                                                    const uint8_t *begin,
                                                    uint8_t fill) {
  if (size_t(ptr - begin) + n >= 16) {
    const __m128i window =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr + n - 16));
    const __m128i shuffle = _mm_loadu_si128(
        reinterpret_cast<const __m128i *>(shift_tail_mask + 16 - n));
    // _mm_shuffle_epi8 zeroes the bytes whose index has the high bit set.
    const __m128i filler =
        _mm_and_si128(_mm_cmplt_epi8(shuffle, _mm_setzero_si128()),
                      _mm_set1_epi8(char(fill)));
    return _mm_or_si128(_mm_shuffle_epi8(window, shuffle), filler);
  }
  uint64_t lo, hi;
  load_small_words(ptr, n, fill, lo, hi);
  return _mm_set_epi64x(int64_t(hi), int64_t(lo));
}

// The n < 32 bytes at ptr followed by fill bytes. Reads no byte outside
// [begin, ptr + n).
SIMDUTF_PARTIAL_LOAD_TARGET("avx2")
SIMDUTF_PARTIAL_LOAD_INLINE __m256i load_partial_32(const uint8_t *ptr,
                                                    size_t n,
                                                    const uint8_t *begin,
                                                    uint8_t fill) {
  const __m128i lo =
      n >= 16 ? _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr))
              : load_partial_16(ptr, n, begin, fill);
  const __m128i hi = n > 16 ? load_partial_16(ptr + 16, n - 16, begin, fill)
                            : _mm_set1_epi8(char(fill));
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

#elif defined(SIMDUTF_PARTIAL_LOAD_ARM64)

// The n < 16 bytes at ptr followed by fill bytes. Reads no byte outside
// [begin, ptr + n).
SIMDUTF_PARTIAL_LOAD_INLINE uint8x16_t load_partial_16(const uint8_t *ptr,
                                                       size_t n,
                                                       const uint8_t *begin,
                                                       uint8_t fill) {
  if (size_t(ptr - begin) + n >= 16) {
    const uint8x16_t window = vld1q_u8(ptr + n - 16);
    const uint8x16_t shuffle = vld1q_u8(shift_tail_mask + 16 - n);
    // vqtbl1q_u8 gives zeros for the indexes out of range.
    const uint8x16_t filler =
        vandq_u8(vcgeq_u8(shuffle, vdupq_n_u8(16)), vdupq_n_u8(fill));
    return vorrq_u8(vqtbl1q_u8(window, shuffle), filler);
  }
  #if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  uint8_t block[16];
  std::memset(block, fill, 16);
  std::memcpy(block, ptr, n);
  return vld1q_u8(block);
  #else
  uint64_t lo, hi;
  load_small_words(ptr, n, fill, lo, hi);
  return vcombine_u8(vcreate_u8(lo), vcreate_u8(hi));
  #endif
}

#endif

} // namespace internal
} // namespace simdutf

#undef SIMDUTF_PARTIAL_LOAD_X86_64
#undef SIMDUTF_PARTIAL_LOAD_ARM64
#undef SIMDUTF_PARTIAL_LOAD_INLINE
#undef SIMDUTF_PARTIAL_LOAD_TARGET

#endif // SIMDUTF_PARTIAL_LOAD_H

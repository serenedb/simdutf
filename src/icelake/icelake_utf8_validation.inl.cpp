// file included directly

/**
 * Store the last N bytes of previous followed by 512-N bytes from input.
 */
template <int N> __m512i prev(__m512i input, __m512i previous) {
  static_assert(N <= 32, "N must be no larger than 32");
  const __m512i movemask =
      _mm512_setr_epi32(28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
  const __m512i rotated = _mm512_permutex2var_epi32(input, movemask, previous);
#if SIMDUTF_GCC8 || SIMDUTF_GCC9
  constexpr int shift = 16 - N; // workaround for GCC8,9
  return _mm512_alignr_epi8(input, rotated, shift);
#else
  return _mm512_alignr_epi8(input, rotated, 16 - N);
#endif // SIMDUTF_GCC8 || SIMDUTF_GCC9
}

// The tables repeat in each 128-bit lane: vpermb reads the low six bits of an
// index, so the bits above the nibble pick a copy of the same table and need
// no mask.
simdutf_really_inline __m512i check_special_cases(__m512i input,
                                                  const __m512i prev1) {
  const __m512i mask1 = _mm512_setr_epi64(
      0x0202020202020202, 0x4915012180808080, 0x0202020202020202,
      0x4915012180808080, 0x0202020202020202, 0x4915012180808080,
      0x0202020202020202, 0x4915012180808080);
  const __m512i byte_1_high =
      _mm512_permutexvar_epi8(_mm512_srli_epi16(prev1, 4), mask1);
  const __m512i mask2 = _mm512_setr_epi64(
      0xcbcbcb8b8383a3e7, 0xcbcbdbcbcbcbcbcb, 0xcbcbcb8b8383a3e7,
      0xcbcbdbcbcbcbcbcb, 0xcbcbcb8b8383a3e7, 0xcbcbdbcbcbcbcbcb,
      0xcbcbcb8b8383a3e7, 0xcbcbdbcbcbcbcbcb);
  const __m512i byte_1_low = _mm512_permutexvar_epi8(prev1, mask2);
  const __m512i mask3 =
      _mm512_setr_epi64(0x101010101010101, 0x1010101babaaee6, 0x101010101010101,
                        0x1010101babaaee6, 0x101010101010101, 0x1010101babaaee6,
                        0x101010101010101, 0x1010101babaaee6);
  const __m512i byte_2_high =
      _mm512_permutexvar_epi8(_mm512_srli_epi16(input, 4), mask3);
  return _mm512_ternarylogic_epi64(byte_1_high, byte_1_low, byte_2_high, 128);
}

// Bit 7 is set where the byte must be a continuation byte because it is the
// third or fourth byte of a character.
simdutf_really_inline __m512i
must_be_2_3_continuation(const __m512i input, const __m512i prev_input) {
  const __m512i prev2 = prev<2>(input, prev_input);
  const __m512i prev3 = prev<3>(input, prev_input);
  // Only 111_____ will be >= 0x80
  const __m512i is_third_byte =
      _mm512_subs_epu8(prev2, _mm512_set1_epi8(char(0b11100000u - 0x80)));
  // Only 1111____ will be >= 0x80
  const __m512i is_fourth_byte =
      _mm512_subs_epu8(prev3, _mm512_set1_epi8(char(0b11110000u - 0x80)));
  // (is_third_byte OR is_fourth_byte) AND 0x80
  return _mm512_ternarylogic_epi64(is_third_byte, is_fourth_byte,
                                   _mm512_set1_epi8(char(0x80)), 0xa8);
}
//
// Return nonzero if there are incomplete multibyte characters at the end of the
// block: e.g. if there is a 4-byte character, but it is 3 bytes from the end.
//
simdutf_really_inline __mmask64 is_incomplete(const __m512i input) {
  // If the previous input's last 3 bytes match this, they're too short (they
  // ended at EOF):
  // ... 1111____ 111_____ 11______
  __m512i max_value = _mm512_setr_epi64(0xffffffffffffffff, 0xffffffffffffffff,
                                        0xffffffffffffffff, 0xffffffffffffffff,
                                        0xffffffffffffffff, 0xffffffffffffffff,
                                        0xffffffffffffffff, 0xbfdfefffffffffff);
  return _mm512_cmpgt_epu8_mask(input, max_value);
}

struct avx512_utf8_checker {
  // If this is nonzero, there has been a UTF-8 error.
  __m512i error{};

  // The last input that took the full check.
  __m512i prev_input_block{};
  // Nonzero if that input ended with a byte of a multibyte character, which
  // may continue into the next input. The next input then takes the full
  // check even if it is ASCII, which finds whether it should have continued
  // the character. The flag is the top bit of the input's non-ASCII mask, a
  // scalar the ASCII test already has, so an ASCII input costs no vector
  // instruction beyond its own test.
  uint64_t ends_non_ascii{};

  // Resumes after `prev`, whose characters may continue into the next input.
  simdutf_really_inline void set_prev_input(const __m512i prev) {
    this->prev_input_block = prev;
    this->ends_non_ascii = uint64_t(_mm512_movepi8_mask(prev)) >> 63;
  }

  //
  // Check whether the current bytes are valid UTF-8.
  //
  simdutf_really_inline void check_utf8_bytes(const __m512i input,
                                              const __m512i prev_input) {
    // Flip prev1...prev3 so we can easily determine if they are 2+, 3+ or 4+
    // lead bytes (2, 3, 4-byte leads become large positive numbers instead of
    // small negative numbers)
    __m512i prev1 = prev<1>(input, prev_input);
    __m512i sc = check_special_cases(input, prev1);
    // error OR (must_be_2_3_continuation XOR sc)
    this->error = _mm512_ternarylogic_epi64(
        this->error, must_be_2_3_continuation(input, prev_input), sc, 0xf6);
  }

  // The only problem that can happen at EOF is that a multibyte character is
  // too short or a byte value too large in the last bytes: check_special_cases
  // only checks for bytes too large in the first of two bytes.
  simdutf_really_inline void check_eof() {
    // If the previous block had incomplete UTF-8 characters at the end, an
    // ASCII block can't possibly finish them.
    this->error = _mm512_or_si512(
        this->error, _mm512_movm_epi8(is_incomplete(this->prev_input_block)));
  }

  // returns true if ASCII and the last input that took the full check ended
  // with an ASCII byte.
  simdutf_really_inline bool check_next_input(const __m512i input) {
    const __m512i v_80 = _mm512_set1_epi8(char(0x80));
    const uint64_t non_ascii = _mm512_test_epi8_mask(input, v_80);
    if (simdutf_likely((non_ascii | this->ends_non_ascii) == 0)) {
      return true;
    }
    this->check_utf8_bytes(input, this->prev_input_block);
    this->prev_input_block = input;
    this->ends_non_ascii = non_ascii >> 63;
    return false;
  }
  // do not forget to call check_eof!
  simdutf_really_inline bool errors() const {
    return _mm512_test_epi8_mask(this->error, this->error) != 0;
  }
}; // struct avx512_utf8_checker

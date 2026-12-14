namespace simdutf {
namespace SIMDUTF_IMPLEMENTATION {
namespace {
namespace utf8_validation {

// Checks the bytes from idx on, after the last full block. When the bytes
// before the window (the last 64 bytes of the input) fill a register, the
// window is checked in place: the bytes that the last full block already
// checked are checked again with the same preceding bytes, so they give the
// same result. An ASCII tail cannot start or finish a multibyte character, so
// it only needs check_eof(), which reports a character that the last full
// block left incomplete. Shorter inputs copy the tail to the stack.
template <class checker>
simdutf_really_inline void check_remainder(checker &c, const uint8_t *input,
                                           size_t length, size_t idx) {
  constexpr size_t block = sizeof(simd::simd8x64<uint8_t>);
  constexpr size_t width = sizeof(simd::simd8<uint8_t>);
  static_assert(block == 8 * sizeof(uint64_t), "one mask bit per byte");
  if (length >= block + width) {
    // The window starts at or before idx: buf_block_reader leaves 1 to 64
    // bytes, so 0 <= idx - start < 64.
    const size_t start = length - block;
    const simd::simd8x64<uint8_t> in(input + start);
    // Bit i is set if byte start + i is not ASCII, so the bytes from idx on
    // are the top length - idx bits. is_ascii() goes first because GCC, up
    // to at least GCC 17, builds gteq_unsigned(0x80) from min and compare
    // instead of one movemask, which costs ASCII tails about 0.5 ns.
    if (!in.is_ascii() && (in.gteq_unsigned(0x80) >> (idx - start)) != 0) {
      c.check_overlapping_input(in,
                                simd::simd8<uint8_t>(input + start - width));
    }
  } else if (idx != length) {
    // Only an empty input leaves no bytes. Its pointer may be null, and
    // memcpy from a null pointer is undefined.
    uint8_t buffer[block]{};
    std::memcpy(buffer, input + idx, length - idx);
    c.check_next_input(simd::simd8x64<uint8_t>(buffer));
  }
  c.check_eof();
}

/**
 * Validates that the string is actual UTF-8.
 */
template <class checker>
bool generic_validate_utf8(const uint8_t *input, size_t length) {
  checker c{};
  buf_block_reader<64> reader(input, length);
  size_t next_check = 1024;
  while (reader.has_full_block()) {
    simd::simd8x64<uint8_t> in(reader.full_block());
    if (!c.check_next_input(in) &&
        simdutf_unlikely(reader.block_index() >= next_check)) {
      if (c.errors()) {
        return false;
      }
      next_check = reader.block_index() + 1024;
    }
    reader.advance();
  }
  check_remainder(c, input, length, reader.block_index());
  return !c.errors();
}

bool generic_validate_utf8(const char *input, size_t length) {
  return generic_validate_utf8<utf8_checker>(
      reinterpret_cast<const uint8_t *>(input), length);
}

// A nonzero byte for each byte of v that is NUL or not ASCII. gt_bits only
// promises a nonzero byte where one is above v, so the high bits are masked
// out of v instead of read off the result.
simdutf_really_inline simd::simd8<uint8_t>
not_ascii_text(const simd::simd8<uint8_t> v) {
  return (v & simd::simd8<uint8_t>::splat(0x80)) |
         simd::simd8<uint8_t>::splat(1).gt_bits(v);
}

// Whether every byte of an input shorter than a block is an ASCII character
// other than NUL. Inputs of at least a register take overlapping loads of
// registers, shorter ones of 8 or 4 bytes or 3 single bytes: subtracting one
// from each byte of a word borrows only out of a NUL, so with the word itself
// it sets a high bit exactly where a byte is NUL or not ASCII.
simdutf_really_inline bool is_short_ascii_text(const uint8_t *input,
                                               size_t length) {
  constexpr size_t width = sizeof(simd::simd8<uint8_t>);
  if (length >= width) {
    simd::simd8<uint8_t> bad =
        not_ascii_text(simd::simd8<uint8_t>(input + length - width));
    for (size_t pos = 0; pos + width < length; pos += width) {
      bad |= not_ascii_text(simd::simd8<uint8_t>(input + pos));
    }
    return !bad.any_bits_set_anywhere();
  }
  constexpr uint64_t ones = 0x0101010101010101;
  const auto not_ascii_text_at = [&](size_t pos) {
    uint64_t word;
    std::memcpy(&word, input + pos, sizeof(word));
    return word | (word - ones);
  };
  if (length >= 2 * sizeof(uint64_t)) {
    return ((not_ascii_text_at(0) | not_ascii_text_at(sizeof(uint64_t)) |
             not_ascii_text_at(length - 2 * sizeof(uint64_t)) |
             not_ascii_text_at(length - sizeof(uint64_t))) &
            0x8080808080808080) == 0;
  }
  if (length >= sizeof(uint64_t)) {
    return ((not_ascii_text_at(0) |
             not_ascii_text_at(length - sizeof(uint64_t))) &
            0x8080808080808080) == 0;
  }
  if (length >= sizeof(uint32_t)) {
    uint32_t first;
    uint32_t last;
    std::memcpy(&first, input, sizeof(first));
    std::memcpy(&last, input + length - sizeof(last), sizeof(last));
    return ((first | (first - uint32_t(ones)) | last |
             (last - uint32_t(ones))) &
            0x80808080) == 0;
  }
  if (length == 0) {
    return true;
  }
  // The first, the middle and the last byte are every byte of 1 to 3.
  const uint32_t bytes = uint32_t(input[0]) | uint32_t(input[length / 2]) << 8 |
                         uint32_t(input[length - 1]) << 16;
  return ((bytes | (bytes - 0x010101)) & 0x808080) == 0;
}

// The length of a prefix of the input that holds only ASCII characters other
// than NUL: the whole input, or a number of full blocks.
simdutf_really_inline size_t ascii_text_prefix(const uint8_t *input,
                                               size_t length) {
  constexpr size_t block = sizeof(simd::simd8x64<uint8_t>);
  if (length < block) {
    return is_short_ascii_text(input, length) ? length : 0;
  }
  const auto is_ascii_text = [](const uint8_t *at) {
    const simd::simd8x64<uint8_t> in(at);
    simd::simd8<uint8_t> bad = not_ascii_text(in.chunks[0]);
    for (size_t i = 1; i < simd::simd8x64<uint8_t>::NUM_CHUNKS; i++) {
      bad |= not_ascii_text(in.chunks[i]);
    }
    return !bad.any_bits_set_anywhere();
  };
  size_t pos = 0;
  for (; pos + block <= length; pos += block) {
    if (!is_ascii_text(input + pos)) {
      return pos;
    }
  }
  // The last block overlaps the one before it: the check keeps no state.
  return pos == length || is_ascii_text(input + length - block) ? length : pos;
}

/**
 * Validates that the string is actual UTF-8 without NUL bytes, after an ASCII
 * prefix: the checker starts at a character boundary.
 */
template <class checker>
simdutf_never_inline bool
generic_validate_utf8_text_after_ascii(const uint8_t *input, size_t length) {
  checker c{};
  simd::simd8<uint8_t> nul = simd::simd8<uint8_t>::zero();
  const simd::simd8<uint8_t> one = simd::simd8<uint8_t>::splat(1);
  const auto check = [&](const simd::simd8x64<uint8_t> &in) {
    for (size_t i = 0; i < simd::simd8x64<uint8_t>::NUM_CHUNKS; i++) {
      nul |= one.gt_bits(in.chunks[i]);
    }
    return c.check_next_input(in);
  };
  buf_block_reader<64> reader(input, length);
  size_t next_check = 1024;
  while (reader.has_full_block()) {
    if (!check(simd::simd8x64<uint8_t>(reader.full_block())) &&
        simdutf_unlikely(reader.block_index() >= next_check)) {
      if (nul.any_bits_set_anywhere() || c.errors()) {
        return false;
      }
      next_check = reader.block_index() + 1024;
    }
    reader.advance();
  }
  // The remainder is padded with spaces, which are neither NUL nor the end of
  // a character.
  uint8_t remainder[64];
  if (reader.get_remainder(remainder) != 0) {
    check(simd::simd8x64<uint8_t>(remainder));
  }
  c.check_eof();
  return !nul.any_bits_set_anywhere() && !c.errors();
}

/**
 * Validates that the string is actual UTF-8 without NUL bytes. Text is mostly
 * ASCII, so the ASCII prefix is checked for NUL and non-ASCII bytes at once,
 * and only what follows it goes through the UTF-8 checker.
 */
simdutf_really_inline bool generic_validate_utf8_text(const char *input,
                                                      size_t length) {
  const uint8_t *data = reinterpret_cast<const uint8_t *>(input);
  const size_t prefix = ascii_text_prefix(data, length);
  return prefix == length ||
         generic_validate_utf8_text_after_ascii<utf8_checker>(data + prefix,
                                                              length - prefix);
}

#if SIMDUTF_FEATURE_UTF8
/**
 * Validates that the string is actual UTF-8 and stops on errors.
 */
template <class checker>
result generic_validate_utf8_with_errors(const uint8_t *input, size_t length) {
  checker c{};
  buf_block_reader<64> reader(input, length);
  size_t count{0};
  while (reader.has_full_block()) {
    simd::simd8x64<uint8_t> in(reader.full_block());
    c.check_next_input(in);
    if (c.errors()) {
      if (count != 0) {
        count--;
      } // Sometimes the error is only detected in the next chunk
      SIMDUTF_VZEROUPPER();
      result res = scalar::utf8::rewind_and_validate_with_errors(
          reinterpret_cast<const char *>(input),
          reinterpret_cast<const char *>(input + count), length - count);
      res.count += count;
      return res;
    }
    reader.advance();
    count += 64;
  }
  check_remainder(c, input, length, reader.block_index());
  if (c.errors()) {
    if (count != 0) {
      count--;
    } // Sometimes the error is only detected in the next chunk
    SIMDUTF_VZEROUPPER();
    result res = scalar::utf8::rewind_and_validate_with_errors(
        reinterpret_cast<const char *>(input),
        reinterpret_cast<const char *>(input) + count, length - count);
    res.count += count;
    return res;
  } else {
    return result(error_code::SUCCESS, length);
  }
}

result generic_validate_utf8_with_errors(const char *input, size_t length) {
  return generic_validate_utf8_with_errors<utf8_checker>(
      reinterpret_cast<const uint8_t *>(input), length);
}

/**
 * Validates that the string is actual UTF-8 and stops on errors.
 * Tracks the amount of continuation and 4-byte leads.
 */
template <class checker>
utf8_result generic_validate_utf8_with_counts(const uint8_t *input,
                                              size_t length) {
  checker c{};
  buf_block_reader<64> reader(input, length);
  size_t count{0};
  while (reader.has_full_block()) {
    simd::simd8x64<uint8_t> in(reader.full_block());
    block_counts last_counts = c.check_next_input_with_counts(in);
    if (c.errors()) {
      SIMDUTF_VZEROUPPER();
      utf8_result res = scalar::utf8::rewind_and_validate_with_counts(
          reinterpret_cast<const char *>(input),
          reinterpret_cast<const char *>(input + count), length - count);
      res.input_count += count;
      res.continuation_count +=
          c.continuation_count() - last_counts.continuations;
      res.four_byte_count += c.four_byte_count() - last_counts.four_byte;
      return res;
    }
    reader.advance();
    count += 64;
  }
  uint8_t block[64]{};
  reader.get_remainder(block);
  simd::simd8x64<uint8_t> in(block);
  block_counts last_counts = c.check_next_input_with_counts(in);
  reader.advance();
  c.check_eof();
  if (c.errors()) {
    SIMDUTF_VZEROUPPER();
    utf8_result res = scalar::utf8::rewind_and_validate_with_counts(
        reinterpret_cast<const char *>(input),
        reinterpret_cast<const char *>(input) + count, length - count);
    res.input_count += count;
    res.continuation_count +=
        c.continuation_count() - last_counts.continuations;
    res.four_byte_count += c.four_byte_count() - last_counts.four_byte;
    return res;
  } else {
    return utf8_result(error_code::SUCCESS, length, c.continuation_count(),
                       c.four_byte_count());
  }
}

simdutf_unused simdutf_really_inline utf8_result
generic_validate_utf8_with_counts(const char *input, size_t length) {
  return generic_validate_utf8_with_counts<utf8_segmenter>(
      reinterpret_cast<const uint8_t *>(input), length);
}
#endif // SIMDUTF_FEATURE_UTF8

} // namespace utf8_validation
} // unnamed namespace
} // namespace SIMDUTF_IMPLEMENTATION
} // namespace simdutf

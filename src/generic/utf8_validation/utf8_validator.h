namespace simdutf {
namespace SIMDUTF_IMPLEMENTATION {
namespace {
namespace utf8_validation {

// Checks the bytes from idx on, after the last full block. When the bytes
// before the window (the last 64 bytes of the input) fill a register, the
// window is checked in place: the bytes that the last full block already
// checked are checked again with the same preceding bytes, so they give the
// same result. An ASCII window cannot start or finish a multibyte character,
// so it only needs check_eof(), which reports a character that the last full
// block left incomplete. Any other window is checked whole, even when its
// bytes from idx on are ASCII: telling them apart costs a branch that text
// mispredicts, and more than the check. Shorter inputs load the tail followed
// by zeros.
template <class checker>
simdutf_really_inline void check_remainder(checker &c, const uint8_t *input,
                                           size_t length, size_t idx) {
  constexpr size_t block = sizeof(simd::simd8x64<uint8_t>);
  constexpr size_t width = sizeof(simd::simd8<uint8_t>);
  if (length >= block + width) {
    // The window starts at or before idx: the full blocks leave 1 to 64
    // bytes.
    const size_t start = length - block;
    const simd::simd8x64<uint8_t> in(input + start);
    if (!in.is_ascii()) {
      c.check_overlapping_input(in,
                                simd::simd8<uint8_t>(input + start - width));
    }
  } else {
    c.check_next_input(
        simd::load_block_partial(input + idx, length - idx, input));
  }
  c.check_eof();
}

// An input of at most a block takes a small function of its own, which runs
// faster on inputs of random lengths than the same code inlined into the large
// one.
template <class checker>
simdutf_never_inline bool generic_validate_short_utf8(const uint8_t *input,
                                                      size_t length) {
  checker c{};
  // An empty input's pointer may be null.
  if (length != 0) {
    c.check_next_input(simd::load_block_partial(input, length, input));
  }
  c.check_eof();
  return !c.errors();
}

/**
 * Validates that the string is actual UTF-8. Inlined into validate_utf8, which
 * then takes a short input to its function with a single jump.
 */
template <class checker>
simdutf_really_inline bool generic_validate_utf8(const uint8_t *input,
                                                 size_t length) {
  if (length <= 64) {
    return generic_validate_short_utf8<checker>(input, length);
  }
  checker c{};
  // The full blocks leave 1 to 64 bytes to check_remainder.
  size_t idx = 0;
  if (length > 65536 + 64) {
    // A long invalid input stops within 4 KiB of its first error. The test
    // runs once per 4 KiB, outside the loop over the blocks, which then holds
    // the checker alone, and not after the last blocks, which the final test
    // covers.
    while (true) {
      const size_t stop =
          idx + std::min<size_t>((length - idx - 1) / 64 * 64, 4096);
      for (; idx != stop; idx += 64) {
        c.check_next_input(simd::simd8x64<uint8_t>(input + idx));
      }
      if (length - idx <= 64) {
        break;
      }
      if (c.errors()) {
        return false;
      }
    }
  }
  // A shorter input takes one pass over its blocks: on inputs of random
  // lengths, the end of each stride above is a mispredicted branch.
  for (const size_t stop = (length - 1) / 64 * 64; idx != stop; idx += 64) {
    c.check_next_input(simd::simd8x64<uint8_t>(input + idx));
  }
  check_remainder(c, input, length, idx);
  return !c.errors();
}

simdutf_really_inline bool generic_validate_utf8(const char *input,
                                                 size_t length) {
  return generic_validate_utf8<utf8_checker>(
      reinterpret_cast<const uint8_t *>(input), length);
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

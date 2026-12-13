namespace simdutf {
namespace SIMDUTF_IMPLEMENTATION {
namespace {
namespace utf8_to_utf16 {
using namespace simd;

// In valid UTF-8, a 3-byte or 4-byte character has two adjacent continuation
// bytes unless it starts at byte 62 (a lead at byte 63 is left for the next
// block). Invalid input is caught by the validation as usual.
simdutf_really_inline bool
is_1_2_byte_utf8_block(const char *in, uint64_t utf8_continuation_mask) {
  return (utf8_continuation_mask & (utf8_continuation_mask >> 1)) == 0 &&
         uint8_t(in[62]) < 0xe0;
}

// Converts a block with only 1-byte and 2-byte characters, 16 bytes at a
// time. Each chunk can write up to 8 code units past its output. A lead byte
// at position 63 is left for the next block, so blocks still start on a code
// point.
template <endianness endian>
simdutf_really_inline size_t convert_1_2_byte_utf8_block_to_utf16(
    const char *in, uint64_t utf8_leading_mask, char16_t *&utf16_output) {
  size_t consumed = 64;
  if (uint8_t(in[63]) >= 0xc0) {
    utf8_leading_mask &= ~(uint64_t(1) << 63);
    consumed = 63;
  }
  utf16_output += convert_1_2_byte_utf8_to_utf16_16<endian>(
      in, uint16_t(utf8_leading_mask), utf16_output);
  utf16_output += convert_1_2_byte_utf8_to_utf16_16<endian>(
      in + 16, uint16_t(utf8_leading_mask >> 16), utf16_output);
  utf16_output += convert_1_2_byte_utf8_to_utf16_16<endian>(
      in + 32, uint16_t(utf8_leading_mask >> 32), utf16_output);
  utf16_output += convert_1_2_byte_utf8_to_utf16_16<endian>(
      in + 48, uint16_t(utf8_leading_mask >> 48), utf16_output);
  return consumed;
}

struct validating_transcoder {
  // Checks the blocks that are not ASCII.
  utf8_validation::utf8_checker checker;

  validating_transcoder() : checker{} {}

  template <endianness endian>
  static simdutf_really_inline size_t convert_ascii_tail(const char *in,
                                                         size_t pos,
                                                         size_t size,
                                                         char16_t *output) {
    // A cheap test on the first bytes avoids any SIMD work for most non-ASCII
    // tails.
    if (size - pos >= 8) {
      uint64_t first_bytes;
      std::memcpy(&first_bytes, in + pos, 8);
      if (first_bytes & 0x8080808080808080) {
        return 0;
      }
    }
    const size_t start = pos;
    while (pos + 64 <= size) {
      simd8x64<int8_t> input(reinterpret_cast<const int8_t *>(in + pos));
      if (!input.is_ascii()) {
        return pos - start;
      }
      input.store_ascii_as_utf16<endian>(output + (pos - start));
      pos += 64;
    }
    if (pos == size || size < 64) {
      return pos - start;
    }
    simd8x64<int8_t> input(reinterpret_cast<const int8_t *>(in + size - 64));
    if (!input.is_ascii()) {
      return pos - start;
    }
    input.store_ascii_as_utf16<endian>(output + (pos - start) -
                                       (pos - (size - 64)));
    return size - start;
  }

  template <endianness endian>
  simdutf_really_inline size_t convert(const char *in, size_t size,
                                       char16_t *utf16_output) {
    if (size < 64) { // too short for the main loop
      return scalar::utf8_to_utf16::convert<endian>(in, size, utf16_output);
    }
    size_t pos = 0;
    char16_t *start{utf16_output};
    // In the worst case, we have the haswell kernel which can cause an overflow
    // of 8 bytes when calling convert_masked_utf8_to_utf16. If you skip the
    // last 16 bytes, and if the data is valid, then it is entirely safe because
    // 16 UTF-8 bytes generate much more than 8 bytes. However, you cannot
    // generally assume that you have valid UTF-8 input, so we are going to go
    // back from the end counting 8 leading bytes, to give us a good margin.
    size_t leading_byte = 0;
    size_t margin = size;
    for (; margin > 0 && leading_byte < 8; margin--) {
      leading_byte += (int8_t(in[margin - 1]) > -65);
    }
    // If the input is long enough, then we have that margin is the eighth last
    // leading byte.
    const size_t safety_margin = size - margin + 1; // to avoid overruns!
    while (pos + 64 + safety_margin <= size) {
      simd8x64<int8_t> input(reinterpret_cast<const int8_t *>(in + pos));
      if (input.is_ascii()) {
        input.store_ascii_as_utf16<endian>(utf16_output);
        utf16_output += 64;
        pos += 64;
        if ((pos & 1023) < 64 && checker.errors()) {
          return 0;
        }
      } else {
        // you might think that a for-loop would work, but under Visual Studio,
        // it is not good enough.
        static_assert(
            (simd8x64<uint8_t>::NUM_CHUNKS == 2) ||
                (simd8x64<uint8_t>::NUM_CHUNKS == 4),
            "We support either two or four chunks per 64-byte block.");
        auto zero = simd8<uint8_t>{uint8_t(0)};
        if constexpr (simd8x64<uint8_t>::NUM_CHUNKS == 2) {
          checker.check_utf8_bytes(input.chunks[0], zero);
          checker.check_utf8_bytes(input.chunks[1], input.chunks[0]);
        } else if constexpr (simd8x64<uint8_t>::NUM_CHUNKS == 4) {
          checker.check_utf8_bytes(input.chunks[0], zero);
          checker.check_utf8_bytes(input.chunks[1], input.chunks[0]);
          checker.check_utf8_bytes(input.chunks[2], input.chunks[1]);
          checker.check_utf8_bytes(input.chunks[3], input.chunks[2]);
        }
        uint64_t utf8_continuation_mask = input.lt(-65 + 1);
        if ((utf8_continuation_mask & 1) ||
            ((pos & 1023) < 64 && checker.errors())) {
          return 0; // error
        }
        uint64_t utf8_leading_mask = ~utf8_continuation_mask;
        if (is_1_2_byte_utf8_block(in + pos, utf8_continuation_mask)) {
          pos += convert_1_2_byte_utf8_block_to_utf16<endian>(
              in + pos, utf8_leading_mask, utf16_output);
          continue;
        }
        uint64_t utf8_end_of_code_point_mask = utf8_leading_mask >> 1;
        // We process in blocks of up to 12 bytes except possibly
        // for fast paths which may process up to 16 bytes. For the
        // slow path to work, we should have at least 12 input bytes left.
        size_t max_starting_point = (pos + 64) - 12;
        // Next loop is going to run at least five times.
        while (pos < max_starting_point) {
          // Performance note: our ability to compute 'consumed' and
          // then shift and recompute is critical. If there is a
          // latency of, say, 4 cycles on getting 'consumed', then
          // the inner loop might have a total latency of about 6 cycles.
          // Yet we process between 6 to 12 inputs bytes, thus we get
          // a speed limit between 1 cycle/byte and 0.5 cycle/byte
          // for this section of the code. Hence, there is a limit
          // to how much we can further increase this latency before
          // it seriously harms performance.
          size_t consumed = convert_masked_utf8_to_utf16<endian>(
              in + pos, utf8_end_of_code_point_mask, utf16_output);
          pos += consumed;
          utf8_end_of_code_point_mask >>= consumed;
        }
        // At this point there may remain between 0 and 12 bytes in the
        // 64-byte block. These bytes will be processed again. So we have an
        // 80% efficiency (in the worst case). In practice we expect an
        // 85% to 90% efficiency.
      }
    }
    if (checker.errors()) {
      return 0;
    }
    const size_t ascii =
        convert_ascii_tail<endian>(in, pos, size, utf16_output);
    pos += ascii;
    utf16_output += ascii;
    if (pos == size) {
      return utf16_output - start;
    }
    SIMDUTF_VZEROUPPER();
    size_t howmany = scalar::utf8_to_utf16::convert<endian>(
        in + pos, size - pos, utf16_output);
    if (howmany == 0) {
      return 0;
    }
    return utf16_output + howmany - start;
  }

  template <endianness endian>
  simdutf_really_inline result convert_with_errors(const char *in, size_t size,
                                                   char16_t *utf16_output) {
    if (size < 64) { // too short for the main loop
      return scalar::utf8_to_utf16::convert_with_errors<endian>(in, size,
                                                                utf16_output);
    }
    size_t pos = 0;
    char16_t *start{utf16_output};
    // In the worst case, we have the haswell kernel which can cause an overflow
    // of 8 bytes when calling convert_masked_utf8_to_utf16. If you skip the
    // last 16 bytes, and if the data is valid, then it is entirely safe because
    // 16 UTF-8 bytes generate much more than 8 bytes. However, you cannot
    // generally assume that you have valid UTF-8 input, so we are going to go
    // back from the end counting 8 leading bytes, to give us a good margin.
    size_t leading_byte = 0;
    size_t margin = size;
    for (; margin > 0 && leading_byte < 8; margin--) {
      leading_byte += (int8_t(in[margin - 1]) > -65);
    }
    // If the input is long enough, then we have that margin is the eighth last
    // leading byte.
    const size_t safety_margin = size - margin + 1; // to avoid overruns!
    while (pos + 64 + safety_margin <= size) {
      simd8x64<int8_t> input(reinterpret_cast<const int8_t *>(in + pos));
      if (input.is_ascii()) {
        input.store_ascii_as_utf16<endian>(utf16_output);
        utf16_output += 64;
        pos += 64;
      } else {
        // you might think that a for-loop would work, but under Visual Studio,
        // it is not good enough.
        static_assert(
            (simd8x64<uint8_t>::NUM_CHUNKS == 2) ||
                (simd8x64<uint8_t>::NUM_CHUNKS == 4),
            "We support either two or four chunks per 64-byte block.");
        auto zero = simd8<uint8_t>{uint8_t(0)};
        if constexpr (simd8x64<uint8_t>::NUM_CHUNKS == 2) {
          checker.check_utf8_bytes(input.chunks[0], zero);
          checker.check_utf8_bytes(input.chunks[1], input.chunks[0]);
        } else if constexpr (simd8x64<uint8_t>::NUM_CHUNKS == 4) {
          checker.check_utf8_bytes(input.chunks[0], zero);
          checker.check_utf8_bytes(input.chunks[1], input.chunks[0]);
          checker.check_utf8_bytes(input.chunks[2], input.chunks[1]);
          checker.check_utf8_bytes(input.chunks[3], input.chunks[2]);
        }
        uint64_t utf8_continuation_mask = input.lt(-65 + 1);
        if (checker.errors() || (utf8_continuation_mask & 1)) {
          // rewind_and_convert_with_errors will seek a potential error from
          // in+pos onward, with the ability to go back up to pos bytes, and
          // read size-pos bytes forward.
          SIMDUTF_VZEROUPPER();
          result res =
              scalar::utf8_to_utf16::rewind_and_convert_with_errors<endian>(
                  pos, in + pos, size - pos, utf16_output);
          res.count += pos;
          return res;
        }
        uint64_t utf8_leading_mask = ~utf8_continuation_mask;
        if (is_1_2_byte_utf8_block(in + pos, utf8_continuation_mask)) {
          pos += convert_1_2_byte_utf8_block_to_utf16<endian>(
              in + pos, utf8_leading_mask, utf16_output);
          continue;
        }
        uint64_t utf8_end_of_code_point_mask = utf8_leading_mask >> 1;
        // We process in blocks of up to 12 bytes except possibly
        // for fast paths which may process up to 16 bytes. For the
        // slow path to work, we should have at least 12 input bytes left.
        size_t max_starting_point = (pos + 64) - 12;
        // Next loop is going to run at least five times.
        while (pos < max_starting_point) {
          // Performance note: our ability to compute 'consumed' and
          // then shift and recompute is critical. If there is a
          // latency of, say, 4 cycles on getting 'consumed', then
          // the inner loop might have a total latency of about 6 cycles.
          // Yet we process between 6 to 12 inputs bytes, thus we get
          // a speed limit between 1 cycle/byte and 0.5 cycle/byte
          // for this section of the code. Hence, there is a limit
          // to how much we can further increase this latency before
          // it seriously harms performance.
          size_t consumed = convert_masked_utf8_to_utf16<endian>(
              in + pos, utf8_end_of_code_point_mask, utf16_output);
          pos += consumed;
          utf8_end_of_code_point_mask >>= consumed;
        }
        // At this point there may remain between 0 and 12 bytes in the
        // 64-byte block. These bytes will be processed again. So we have an
        // 80% efficiency (in the worst case). In practice we expect an
        // 85% to 90% efficiency.
      }
    }
    const size_t ascii =
        convert_ascii_tail<endian>(in, pos, size, utf16_output);
    pos += ascii;
    utf16_output += ascii;
    if (pos == size) {
      return result(error_code::SUCCESS, utf16_output - start);
    }
    // rewind_and_convert_with_errors will seek a potential error from in+pos
    // onward, with the ability to go back up to pos bytes, and read size-pos
    // bytes forward.
    SIMDUTF_VZEROUPPER();
    result res = scalar::utf8_to_utf16::rewind_and_convert_with_errors<endian>(
        pos, in + pos, size - pos, utf16_output);
    if (res.error) { // In case of error, we want the error position
      res.count += pos;
      return res;
    }
    // In case of success, we want the number of words written
    utf16_output += res.count;
    return result(error_code::SUCCESS, utf16_output - start);
  }

}; // struct validating_transcoder
} // namespace utf8_to_utf16
} // unnamed namespace
} // namespace SIMDUTF_IMPLEMENTATION
} // namespace simdutf

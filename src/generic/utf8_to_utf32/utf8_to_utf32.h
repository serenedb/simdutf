namespace simdutf {
namespace SIMDUTF_IMPLEMENTATION {
namespace {
namespace utf8_to_utf32 {
using namespace simd;

struct validating_transcoder {
  // Checks the blocks that are not ASCII.
  utf8_validation::utf8_checker checker;

  validating_transcoder() : checker{} {}

  static simdutf_really_inline size_t convert_ascii_tail(const char *in,
                                                         size_t pos,
                                                         size_t size,
                                                         char32_t *output) {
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
      input.store_ascii_as_utf32(output + (pos - start));
      pos += 64;
    }
    if (pos == size || size < 64) {
      return pos - start;
    }
    simd8x64<int8_t> input(reinterpret_cast<const int8_t *>(in + size - 64));
    if (!input.is_ascii()) {
      return pos - start;
    }
    input.store_ascii_as_utf32(output + (pos - start) - (pos - (size - 64)));
    return size - start;
  }

  simdutf_really_inline size_t convert(const char *in, size_t size,
                                       char32_t *utf32_output) {
    if (size < 64) { // too short for the main loop
      return scalar::utf8_to_utf32::convert(in, size, utf32_output);
    }
    size_t pos = 0;
    char32_t *start{utf32_output};
    // In the worst case, we have the haswell kernel which can cause an overflow
    // of 4 words when calling convert_masked_utf8_to_utf32. If you skip the
    // last 16 bytes, and if the data is valid, then it is entirely safe because
    // 16 UTF-8 bytes generate at least 4 words. However, you cannot
    // generally assume that you have valid UTF-8 input, so we are going to go
    // back from the end counting 8 leading bytes, to give us a good margin.
    size_t leading_byte = 0;
    size_t margin = size;
    for (; margin > 0 && leading_byte < 8; margin--) {
      leading_byte += (int8_t(in[margin - 1]) > -65);
    }
    // If the input is long enough, then we have that margin is the eighth
    // last leading byte.
    const size_t safety_margin = size - margin + 1; // to avoid overruns!
    while (pos + 64 + safety_margin <= size) {
      simd8x64<int8_t> input(reinterpret_cast<const int8_t *>(in + pos));
      if (input.is_ascii()) {
        input.store_ascii_as_utf32(utf32_output);
        utf32_output += 64;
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
          return 0; // we have an error
        }
        uint64_t utf8_leading_mask = ~utf8_continuation_mask;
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
          size_t consumed = convert_masked_utf8_to_utf32(
              in + pos, utf8_end_of_code_point_mask, utf32_output);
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
    const size_t ascii = convert_ascii_tail(in, pos, size, utf32_output);
    pos += ascii;
    utf32_output += ascii;
    if (pos == size) {
      return utf32_output - start;
    }
    SIMDUTF_VZEROUPPER();
    size_t howmany =
        scalar::utf8_to_utf32::convert(in + pos, size - pos, utf32_output);
    if (howmany == 0) {
      return 0;
    }
    return utf32_output + howmany - start;
  }

  simdutf_really_inline result convert_with_errors(const char *in, size_t size,
                                                   char32_t *utf32_output) {
    if (size < 64) { // too short for the main loop
      return scalar::utf8_to_utf32::convert_with_errors(in, size, utf32_output);
    }
    size_t pos = 0;
    char32_t *start{utf32_output};
    // In the worst case, we have the haswell kernel which can cause an overflow
    // of 4 words when calling convert_masked_utf8_to_utf32. If you skip the
    // last 16 bytes, and if the data is valid, then it is entirely safe because
    // 16 UTF-8 bytes generate at least 4 words. However, you cannot
    // generally assume that you have valid UTF-8 input, so we are going to go
    // back from the end counting 8 leading bytes, to give us a good margin.
    size_t leading_byte = 0;
    size_t margin = size;
    for (; margin > 0 && leading_byte < 8; margin--) {
      leading_byte += (int8_t(in[margin - 1]) > -65);
    }
    // If the input is long enough, then we have that margin is the eighth
    // last leading byte.
    const size_t safety_margin = size - margin + 1; // to avoid overruns!
    while (pos + 64 + safety_margin <= size) {
      simd8x64<int8_t> input(reinterpret_cast<const int8_t *>(in + pos));
      if (input.is_ascii()) {
        input.store_ascii_as_utf32(utf32_output);
        utf32_output += 64;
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
          SIMDUTF_VZEROUPPER();
          result res = scalar::utf8_to_utf32::rewind_and_convert_with_errors(
              pos, in + pos, size - pos, utf32_output);
          res.count += pos;
          return res;
        }
        uint64_t utf8_leading_mask = ~utf8_continuation_mask;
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
          size_t consumed = convert_masked_utf8_to_utf32(
              in + pos, utf8_end_of_code_point_mask, utf32_output);
          pos += consumed;
          utf8_end_of_code_point_mask >>= consumed;
        }
        // At this point there may remain between 0 and 12 bytes in the
        // 64-byte block. These bytes will be processed again. So we have an
        // 80% efficiency (in the worst case). In practice we expect an
        // 85% to 90% efficiency.
      }
    }
    const size_t ascii = convert_ascii_tail(in, pos, size, utf32_output);
    pos += ascii;
    utf32_output += ascii;
    if (pos == size) {
      return result(error_code::SUCCESS, utf32_output - start);
    }
    // rewind_and_convert_with_errors will seek a potential error from in+pos
    // onward, with the ability to go back up to pos bytes, and read size-pos
    // bytes forward.
    SIMDUTF_VZEROUPPER();
    result res = scalar::utf8_to_utf32::rewind_and_convert_with_errors(
        pos, in + pos, size - pos, utf32_output);
    if (res.error) { // In case of error, we want the error position
      res.count += pos;
      return res;
    }
    // In case of success, we want the number of words written
    utf32_output += res.count;
    return result(error_code::SUCCESS, utf32_output - start);
  }
}; // struct validating_transcoder
} // namespace utf8_to_utf32
} // unnamed namespace
} // namespace SIMDUTF_IMPLEMENTATION
} // namespace simdutf

#include "simdutf.h"

#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <tests/helpers/test.h>

namespace {

// What validate_utf8_text returns, in two passes.
bool expected(const simdutf::implementation &implementation, const char *buf,
              size_t len) {
  return implementation.validate_utf8(buf, len) &&
         (len == 0 || std::memchr(buf, 0, len) == nullptr);
}

// The lengths around every step of the kernels: a word, a register, a block,
// the unrolled blocks, the alignment prologue and the split of long inputs.
std::vector<size_t> lengths() {
  std::vector<size_t> result;
  for (size_t length = 0; length <= 300; length++) {
    result.push_back(length);
  }
  for (size_t length :
       {511,  512,  513,  575,  576,  577,  1023,  1024,  1025,  2047,
        2048, 2049, 4095, 4096, 4097, 5000, 65535, 65536, 65537, 70001}) {
    result.push_back(length);
  }
  return result;
}

} // namespace

TEST(empty) {
  ASSERT_TRUE(implementation.validate_utf8_text("", 0));
  ASSERT_TRUE(implementation.validate_utf8_text(nullptr, 0));
}

TEST(hard_coded) {
  const std::string valid[] = {
      "a",           "abcde12345",   "\x7f",
      "caf\xc3\xa9", "\xe2\x82\xac", "\xf0\x9f\x98\x80 text"};
  for (const std::string &text : valid) {
    ASSERT_TRUE(implementation.validate_utf8_text(text.data(), text.size()));
  }
  const std::string invalid[] = {std::string("\0", 1),
                                 std::string("a\0b", 3),
                                 std::string("caf\xc3\xa9\0", 6),
                                 "\xc3",
                                 "\xc3\x28",
                                 "\x80",
                                 "\xff",
                                 "\xed\xa0\x81",
                                 "\xc0\x80"};
  for (const std::string &text : invalid) {
    ASSERT_FALSE(implementation.validate_utf8_text(text.data(), text.size()));
  }
}

// ASCII text with one byte, or two, replaced at a position, for every length
// and several alignments of the buffer.
TEST(one_bad_character_at_every_position) {
  std::mt19937_64 rng(1234);
  for (size_t length : lengths()) {
    for (size_t misalignment : {0, 1, 31, 33, 61, 63}) {
      char *raw = static_cast<char *>(
          std::aligned_alloc(64, (misalignment + length + 127) / 64 * 64));
      char *buf = raw + misalignment;
      for (size_t i = 0; i < length; i++) {
        buf[i] = char(1 + rng() % 127);
      }
      ASSERT_TRUE(implementation.validate_utf8_text(buf, length));
      std::vector<size_t> positions;
      if (length <= 300) {
        for (size_t pos = 0; pos < length; pos++) {
          positions.push_back(pos);
        }
      } else {
        for (size_t pos :
             {size_t(0), size_t(63), size_t(64), size_t(255), size_t(256),
              length - 65, length - 64, length - 63, length - 2, length - 1}) {
          positions.push_back(pos);
        }
        for (int i = 0; i < 50; i++) {
          positions.push_back(rng() % length);
        }
      }
      for (size_t pos : positions) {
        const char saved[2] = {buf[pos],
                               pos + 1 < length ? buf[pos + 1] : '\0'};
        const std::string replacements[] = {
            std::string("\0", 1),    "\x80", "\xc3", "\xff", "\xc3\xa9",
            std::string("\xc3\0", 2)};
        for (const std::string &replacement : replacements) {
          if (pos + replacement.size() > length) {
            continue;
          }
          std::memcpy(buf + pos, replacement.data(), replacement.size());
          ASSERT_EQUAL(implementation.validate_utf8_text(buf, length),
                       expected(implementation, buf, length));
          std::memcpy(buf + pos, saved, replacement.size());
        }
      }
      std::free(raw);
    }
  }
}

// Text of characters of every length, cut at any byte, with a NUL or an
// invalid byte in some of it.
TEST(multibyte_text) {
  std::mt19937_64 rng(5678);
  const std::string characters[] = {"a",
                                    " ",
                                    "\xc3\xa9",
                                    "\xd1\x8f",
                                    "\xe2\x82\xac",
                                    "\xe6\x97\xa5",
                                    "\xf0\x9f\x98\x80"};
  for (size_t length : lengths()) {
    for (int round = 0; round < 20; round++) {
      std::string text;
      while (text.size() < length + 8) {
        text += characters[rng() % (round % 2 == 0 ? 7 : 2)];
      }
      std::string input = text.substr(rng() % 4, length);
      if (!input.empty() && round % 4 == 1) {
        input[rng() % input.size()] = '\0';
      }
      if (!input.empty() && round % 4 == 3) {
        input[rng() % input.size()] = '\xff';
      }
      ASSERT_EQUAL(
          implementation.validate_utf8_text(input.data(), input.size()),
          expected(implementation, input.data(), input.size()));
    }
  }
}

TEST_MAIN

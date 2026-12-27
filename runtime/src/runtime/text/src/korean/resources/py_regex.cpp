#include "normaliser/korean/resources/PyRegex.h"

#include "normaliser/base/PyUnicode.h"

#include <cstdio>
#include <stdexcept>

#include <unicode/uniset.h>

namespace normaliser::korean::py {

namespace {

#include "python_classes.inc"

template <size_t N>
icu::UnicodeSet BuildSet(const UChar32 (&ranges)[N][2]) {
  icu::UnicodeSet set;
  for (size_t i = 0; i < N; ++i) set.add(ranges[i][0], ranges[i][1]);
  set.freeze();
  return set;
}

const icu::UnicodeSet& WordSet() { static const icu::UnicodeSet s = BuildSet(kPyWordRanges); return s; }
const icu::UnicodeSet& DigitSet() { static const icu::UnicodeSet s = BuildSet(kPyDigitRanges); return s; }
const icu::UnicodeSet& SpaceSet() { static const icu::UnicodeSet s = BuildSet(kPySpaceRanges); return s; }

}

icu::UnicodeString Translate(const icu::UnicodeString& p) { return normaliser::py::TranslateRegex(p); }

IcuRegex Compile(const icu::UnicodeString& python_pattern) { return normaliser::py::CompileRegex(python_pattern); }

bool IsWord(UChar32 c) { return WordSet().contains(c); }
bool IsDecimal(UChar32 c) { return DigitSet().contains(c); }
bool IsSpace(UChar32 c) { return SpaceSet().contains(c); }

icu::UnicodeString Strip(const icu::UnicodeString& s) {
  int32_t start = 0, end = s.length();
  while (start < end && IsSpace(s.char32At(start))) start = s.moveIndex32(start, 1);
  while (end > start) {
    int32_t prev = s.moveIndex32(end, -1);
    if (!IsSpace(s.char32At(prev))) break;
    end = prev;
  }
  return icu::UnicodeString(s, start, end - start);
}

std::string PyInt(const icu::UnicodeString& s) {
  if (s.isEmpty()) throw std::invalid_argument("invalid literal for int() with base 10: ''");
  std::string digits;
  for (int32_t i = 0; i < s.length(); i = s.moveIndex32(i, 1)) {
    UChar32 c = s.char32At(i);
    if (!IsDecimal(c)) throw std::invalid_argument("invalid literal for int() with base 10");
    int32_t v = u_charDigitValue(c);
    if (v < 0 || v > 9) throw std::invalid_argument("invalid literal for int() with base 10");
    digits.push_back(static_cast<char>('0' + v));
  }
  size_t nz = digits.find_first_not_of('0');
  if (nz == std::string::npos) return "0";
  return digits.substr(nz);
}

bool IsZero(const std::string& canonical) { return canonical == "0"; }

long long SmallValue(const std::string& canonical) {
  if (canonical.size() > 18) return -1;
  return std::stoll(canonical);
}

icu::UnicodeString Group(icu::RegexMatcher& m, int32_t n) {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString g = m.group(n, status);
  if (U_FAILURE(status)) throw std::runtime_error("py::Group: group() failed");
  return g;
}

bool Participated(icu::RegexMatcher& m, int32_t n) {
  UErrorCode status = U_ZERO_ERROR;
  int32_t start = m.start(n, status);
  return U_SUCCESS(status) && start >= 0;
}

}

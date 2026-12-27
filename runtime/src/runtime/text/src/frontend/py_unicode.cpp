#include "frontend/py_unicode.h"

#include <algorithm>
#include <array>
#include <stdexcept>

#include <unicode/normalizer2.h>
#include <unicode/uniset.h>

namespace normaliser::frontend::py {

namespace {

struct PyRange {
  UChar32 first;
  UChar32 last;
};

#include "frontend/py_unicode.inc"

template <size_t N>
bool InRanges(const PyRange (&rs)[N], UChar32 c) {
  const PyRange* end = rs + N;
  const PyRange* it = std::upper_bound(rs, end, c, [](UChar32 v, const PyRange& r) { return v < r.first; });
  if (it == rs) return false;
  --it;
  return c <= it->last;
}

enum Form { kNfkc, kNfd, kNfc };

icu::UnicodeString Normalize(Form form, const icu::UnicodeString& s) {
  static const std::array<const icu::Normalizer2*, 3> kNormalizers = [] {
    UErrorCode status = U_ZERO_ERROR;
    auto* assigned = new icu::UnicodeSet(
        icu::UnicodeString(u"[:age=") + icu::UnicodeString::fromUTF8(kPyUnicodeVersion) + u":]", status);
    assigned->freeze();
    const icu::Normalizer2* base[3] = {icu::Normalizer2::getNFKCInstance(status),
                                       icu::Normalizer2::getNFDInstance(status),
                                       icu::Normalizer2::getNFCInstance(status)};
    if (U_FAILURE(status)) throw std::runtime_error("frontend::py: ICU normalizer or age set unavailable");
    std::array<const icu::Normalizer2*, 3> out{};
    for (int i = 0; i < 3; ++i) out[i] = new icu::FilteredNormalizer2(*base[i], *assigned);
    return out;
  }();
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString out = kNormalizers[form]->normalize(s, status);
  if (U_FAILURE(status)) throw std::runtime_error("frontend::py: ICU normalization failed");
  return out;
}

}

icu::UnicodeString Nfkc(const icu::UnicodeString& s) { return Normalize(kNfkc, s); }
icu::UnicodeString Nfd(const icu::UnicodeString& s) { return Normalize(kNfd, s); }
icu::UnicodeString Nfc(const icu::UnicodeString& s) { return Normalize(kNfc, s); }

bool IsSpace(UChar32 c) { return InRanges(kPySpaceRanges, c); }
bool IsUpper(UChar32 c) { return InRanges(kPyUpperRanges, c); }
bool IsAlpha(UChar32 c) { return InRanges(kPyAlphaRanges, c); }

bool IsBlank(const icu::UnicodeString& text) {
  for (int32_t i = 0; i < text.length(); i = text.moveIndex32(i, 1)) {
    if (!IsSpace(text.char32At(i))) return false;
  }
  return true;
}

}

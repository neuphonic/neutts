#pragma once

#include <cstddef>
#include <cstdint>

namespace normaliser::py::data {

struct CodePointRange {
  uint32_t lo;
  uint32_t hi;
};
struct CaseMapEntry {
  uint32_t cp;
  const char* utf8;
};

#define NORMALISER_PY_SET(name)              \
  extern const CodePointRange k##name[];     \
  extern const size_t k##name##Size;
NORMALISER_PY_SET(ReWord)
NORMALISER_PY_SET(ReDigit)
NORMALISER_PY_SET(ReSpace)
NORMALISER_PY_SET(Alpha)
NORMALISER_PY_SET(Alnum)
NORMALISER_PY_SET(StrDigit)
NORMALISER_PY_SET(Upper)
NORMALISER_PY_SET(Lower)
NORMALISER_PY_SET(Title)
NORMALISER_PY_SET(Cased)
NORMALISER_PY_SET(CaseIgnorable)
#undef NORMALISER_PY_SET

#define NORMALISER_PY_MAP(name)            \
  extern const CaseMapEntry k##name[];     \
  extern const size_t k##name##Size;
NORMALISER_PY_MAP(LowerMap)
NORMALISER_PY_MAP(UpperMap)
NORMALISER_PY_MAP(TitleMap)
#undef NORMALISER_PY_MAP

extern const char kLatinUpper[];
extern const char kCyrillicUpper[];
extern const char kGreekUpper[];
extern const char kUnicodeVersion[];

}

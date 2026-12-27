#pragma once

#include <cstddef>
#include <cstdint>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::english::tables {

struct StringPair {
  const char16_t* a;
  const char16_t* b;
};

struct PatternSpec {
  const char16_t* pattern;
  uint32_t flags;
};

struct AbbreviationSpec {
  const char16_t* pattern;
  uint32_t flags;
  const char16_t* replacement;
  int kind;
};

#include "english_tables.inc"

inline IcuRegex Compile(const PatternSpec& spec) {
  return py::CompileRegex(icu::UnicodeString(spec.pattern), spec.flags);
}

}

#include "normaliser/english/resources/Abbreviations.h"

#include "EnglishTables.h"

namespace normaliser::english {

namespace {

template <size_t N>
AbbreviationList Build(const tables::AbbreviationSpec (&specs)[N]) {
  AbbreviationList out;
  out.reserve(N);
  for (const auto& s : specs) {
    out.emplace_back(py::CompileRegex(icu::UnicodeString(s.pattern), s.flags),
                     icu::UnicodeString(s.replacement));
  }
  return out;
}

}

const AbbreviationList& Abbreviations() {
  static const AbbreviationList list = Build(tables::kAbbreviations);
  return list;
}

const AbbreviationList& Shortenings() {
  static const AbbreviationList list = Build(tables::kShortenings);
  return list;
}

const std::vector<int>& AbbreviationKinds() {
  static const std::vector<int> kinds = [] {
    std::vector<int> k;
    for (const auto& s : tables::kAbbreviations) k.push_back(s.kind);
    return k;
  }();
  return kinds;
}

}

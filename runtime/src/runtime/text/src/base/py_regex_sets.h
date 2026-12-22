#pragma once

#include <memory>

#include <unicode/uniset.h>
#include <unicode/unistr.h>

namespace normaliser::py::detail {

icu::UnicodeString SetPattern(const icu::UnicodeSet& s);

const icu::UnicodeSet& ReWordUSet();

icu::UnicodeString BoundaryShortcut(bool non_boundary, int prev, int next,
                                    const icu::UnicodeString& w);

icu::UnicodeString FullBoundary(const icu::UnicodeString& w);
icu::UnicodeString FullNonBoundary(const icu::UnicodeString& w);

int Wordness(const icu::UnicodeSet& matched);

std::unique_ptr<icu::UnicodeSet> ContinuationFirstSet(const icu::UnicodeString& p, int32_t j);

}

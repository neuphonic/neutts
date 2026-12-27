#pragma once

#include <memory>
#include <string>

#include <unicode/uchar.h>
#include <unicode/unistr.h>

#include "normaliser/IcuRegex.h"

namespace normaliser::korean::py {

icu::UnicodeString Translate(const icu::UnicodeString& python_pattern);

IcuRegex Compile(const icu::UnicodeString& python_pattern);

bool IsWord(UChar32 c);
bool IsDecimal(UChar32 c);
bool IsSpace(UChar32 c);

icu::UnicodeString Strip(const icu::UnicodeString& s);

std::string PyInt(const icu::UnicodeString& s);

bool IsZero(const std::string& canonical);

long long SmallValue(const std::string& canonical);

icu::UnicodeString Group(icu::RegexMatcher& m, int32_t n);
bool Participated(icu::RegexMatcher& m, int32_t n);

}

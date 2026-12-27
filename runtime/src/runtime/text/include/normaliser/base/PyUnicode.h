#pragma once

#include <memory>
#include <string>

#include <unicode/uniset.h>
#include <unicode/unistr.h>
#include <unicode/uregex.h>

#include "normaliser/IcuRegex.h"

namespace normaliser::py {

bool IsReWord(UChar32 c);
bool IsReDigit(UChar32 c);
bool IsReSpace(UChar32 c);
bool IsAlpha(UChar32 c);
bool IsAlnum(UChar32 c);
bool IsStrDigit(UChar32 c);
bool IsUpper(UChar32 c);
bool IsLower(UChar32 c);
bool IsTitle(UChar32 c);
bool IsCased(UChar32 c);
bool IsCaseIgnorable(UChar32 c);
inline bool IsAscii(UChar32 c) { return c >= 0 && c < 0x80; }

bool StrIsUpper(const icu::UnicodeString& s);
bool StrIsLower(const icu::UnicodeString& s);
bool StrIsAlpha(const icu::UnicodeString& s);
bool StrIsAlnum(const icu::UnicodeString& s);
bool StrIsDigit(const icu::UnicodeString& s);
bool StrIsSpace(const icu::UnicodeString& s);
bool StrIsAscii(const icu::UnicodeString& s);
icu::UnicodeString Lower(const icu::UnicodeString& s);
icu::UnicodeString Upper(const icu::UnicodeString& s);
icu::UnicodeString Capitalize(const icu::UnicodeString& s);
icu::UnicodeString Strip(const icu::UnicodeString& s);
icu::UnicodeString LStrip(const icu::UnicodeString& s);
icu::UnicodeString RStrip(const icu::UnicodeString& s);

std::string IntDigits(const icu::UnicodeString& s);

constexpr uint32_t kRegexFlags = UREGEX_UNIX_LINES;

const icu::UnicodeString& ReWordSet();
const icu::UnicodeString& ReDigitSet();
const icu::UnicodeString& ReSpaceSet();

icu::UnicodeString TranslateRegex(const icu::UnicodeString& python_pattern);

icu::UnicodeString AtomicNumberRuns(const icu::UnicodeString& python_pattern);

IcuRegex CompileRegex(const icu::UnicodeString& python_pattern);

icu::UnicodeString RequiredLiteral(const icu::UnicodeString& python_pattern);

std::unique_ptr<icu::UnicodeSet> FirstCharSet(const icu::UnicodeString& python_pattern);

constexpr uint32_t kIgnoreCase = 1u << 0;

icu::UnicodeString TranslateRegex(const icu::UnicodeString& python_pattern, uint32_t py_flags);
IcuRegex CompileRegex(const icu::UnicodeString& python_pattern, uint32_t py_flags);

const icu::UnicodeString& LatinUpper();
const icu::UnicodeString& CyrillicUpper();
const icu::UnicodeString& GreekUpper();

icu::UnicodeString EscapeClassBody(const icu::UnicodeString& chars);

icu::UnicodeString EscapeRegex(const icu::UnicodeString& literal);

const char* DataUnicodeVersion();

icu::UnicodeString Nfkc(const icu::UnicodeString& s);
icu::UnicodeString Nfkd(const icu::UnicodeString& s);
icu::UnicodeString Nfc(const icu::UnicodeString& s);
icu::UnicodeString Nfd(const icu::UnicodeString& s);

}

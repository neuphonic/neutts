#pragma once

#include <unicode/unistr.h>
#include <unicode/utypes.h>

namespace normaliser::frontend::py {

bool IsSpace(UChar32 c);
bool IsUpper(UChar32 c);
bool IsAlpha(UChar32 c);

bool IsBlank(const icu::UnicodeString& text);

icu::UnicodeString Nfkc(const icu::UnicodeString& s);
icu::UnicodeString Nfd(const icu::UnicodeString& s);
icu::UnicodeString Nfc(const icu::UnicodeString& s);

}

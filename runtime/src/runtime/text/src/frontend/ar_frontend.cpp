#include "normaliser/frontend/ArFrontend.h"

#include <unicode/unistr.h>

#include "frontend/py_unicode.h"

namespace normaliser::frontend {

std::string ArabicScriptFrontend(const std::string& text) {
  icu::UnicodeString t = icu::UnicodeString::fromUTF8(text);
  if (py::IsBlank(t)) return "";
  t = py::Nfkc(t);
  t.findAndReplace(icu::UnicodeString(static_cast<UChar>(0x0640)), icu::UnicodeString());
  t.findAndReplace(icu::UnicodeString(static_cast<UChar>(0x200B)), icu::UnicodeString());
  std::string out;
  t.toUTF8String(out);
  return out;
}

std::string ArFrontend::operator()(const std::string& text) const {
  return ArabicScriptFrontend(text);
}

}

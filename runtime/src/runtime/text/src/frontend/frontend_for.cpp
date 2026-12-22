#include "normaliser/frontend/Frontend.h"

#include "normaliser/frontend/ArFrontend.h"
#include "normaliser/frontend/SrFrontend.h"
#include "frontend/py_unicode.h"
#include <unicode/unistr.h>

#ifdef NORMALISER_HAVE_ZH_FRONTEND
#include "normaliser/frontend/ZhFrontend.h"
#endif
#ifdef NORMALISER_HAVE_JA_FRONTEND
#include "normaliser/frontend/JaFrontend.h"
#endif

namespace normaliser::frontend {

std::unique_ptr<Frontend> FrontendFor(const std::string& iso) {
#ifdef NORMALISER_HAVE_ZH_FRONTEND
  if (iso == "zh") return std::make_unique<ZhFrontend>();
#endif
#ifdef NORMALISER_HAVE_JA_FRONTEND
  if (iso == "ja") return std::make_unique<JaFrontend>();
#endif
  if (iso == "sr") return std::make_unique<SrFrontend>();

  if (iso == "ar" || iso == "fa" || iso == "ur") return std::make_unique<ArFrontend>();
  return nullptr;
}

namespace {

std::string QuoteFold(const std::string& text) {
  static const std::pair<const char*, char> kFolds[] = {
      {"\xE2\x80\x98", '\''},
      {"\xE2\x80\x99", '\''},
      {"\xE2\x80\x9C", '"'},
      {"\xE2\x80\x9D", '"'},
  };
  std::string out = text;
  for (const auto& [seq, ascii] : kFolds) {
    size_t pos = 0;
    while ((pos = out.find(seq, pos)) != std::string::npos) {
      out.replace(pos, 3, 1, ascii);
      pos += 1;
    }
  }
  return out;
}

std::string Nfkc(const std::string& text) {
  std::string result;
  py::Nfkc(icu::UnicodeString::fromUTF8(text)).toUTF8String(result);
  return result;
}

}

std::string NormalizeText(const std::string& text, const Frontend* frontend) {
  std::string folded = QuoteFold(text);
  if (frontend != nullptr) return (*frontend)(folded);
  return Nfkc(folded);
}

}

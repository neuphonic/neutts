#include "normaliser/korean/resources/Book.h"

#include "normaliser/korean/resources/PyRegex.h"
#include "normaliser/korean/resources/Utils.h"

namespace normaliser::korean {

KoreanBook::KoreanBook()
    : book_re_(py::Compile(u"제\\s*([0-9]+)\\s*(권|장|절|편|부)")),
      plain_book_re_(py::Compile(u"([0-9]+)\\s*(권|장|절|편|부)\\b")) {}

std::string KoreanBook::ExpandBook(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = book_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return icu::UnicodeString(u"제") + SinoKoreanOf(py::Group(m, 1)) + py::Group(m, 2);
  });
  t = plain_book_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    return SinoKoreanOf(py::Group(m, 1)) + py::Group(m, 2);
  });
  return ToUtf8(t);
}

}

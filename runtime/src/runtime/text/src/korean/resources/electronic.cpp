#include "normaliser/korean/resources/Electronic.h"

#include "normaliser/korean/resources/PyRegex.h"

namespace normaliser::korean {

namespace {

constexpr const char16_t* kDotWord = u"점";

std::vector<icu::UnicodeString> SplitDots(const icu::UnicodeString& s) {
  std::vector<icu::UnicodeString> parts;
  int32_t start = 0;
  for (int32_t i = 0; i <= s.length(); ++i) {
    if (i == s.length() || s[i] == u'.') {
      parts.emplace_back(s, start, i - start);
      start = i + 1;
    }
  }
  return parts;
}

}

KoreanElectronic::KoreanElectronic()
    : flexible_url_re_(py::Compile(
          u"(https?:\\/\\/www\\.|https?:\\/\\/|www\\.)"
          u"([a-zA-Z0-9][a-zA-Z0-9\\-]*(?:\\.[a-zA-Z0-9][a-zA-Z0-9\\-]*)+)")),
      url_re_(py::Compile(
          u"(https?:\\/\\/www\\.|https?:\\/\\/|www\\.|)"
          u"([a-zA-Z0-9]{2,})\\.(co\\.kr|go\\.kr|ac\\.kr|kr|co\\.uk|com|de|at|ch|eu|org|net|fr|be|ca|es|mx|"
          u"ar|co|uk|edu|gov|io)")) {
  url_prefix_dict_ = {
      {u"http://", u"H T T P"},   {u"http://www.", u"H T T P, W W W"},
      {u"https://", u"H T T P S"}, {u"https://www.", u"H T T P S, W W W"},
      {u"www.", u"W W W"},        {u"", u""},
  };

  url_suffix_dict_ = {
      {u"com", u"com"},   {u"de", u"D E"},   {u"at", u"A T"},   {u"ch", u"C H"},     {u"eu", u"E U"},
      {u"org", u"org"},   {u"net", u"net"},  {u"fr", u"F R"},   {u"be", u"B E"},     {u"ca", u"C A"},
      {u"es", u"E S"},    {u"mx", u"M X"},   {u"ar", u"A R"},   {u"co", u"co"},      {u"uk", u"U K"},
      {u"us", u"U S"},    {u"ac", u"A C"},   {u"edu", u"E D U"}, {u"gov", u"gov"},   {u"io", u"I O"},
      {u"co.uk", u"co, 점 U K"}, {u"ac.uk", u"A C, 점 U K"},
      {u"kr", u"케이알"}, {u"co.kr", u"코 점 케이알"}, {u"go.kr", u"고 점 케이알"},
      {u"ac.kr", u"에이씨 점 케이알"},
  };
}

icu::UnicodeString KoreanElectronic::ExpandDomainParts(const std::vector<icu::UnicodeString>& parts) const {
  std::vector<icu::UnicodeString> expanded;
  size_t i = 0;
  while (i < parts.size()) {
    bool matched = false;
    for (size_t j = parts.size(); j > i; --j) {
      icu::UnicodeString candidate;
      for (size_t k = i; k < j; ++k) {
        if (k > i) candidate += u".";
        candidate += parts[k];
      }
      auto it = url_suffix_dict_.find(candidate);
      if (it != url_suffix_dict_.end()) {
        expanded.push_back(it->second);
        i = j;
        matched = true;
        break;
      }
    }
    if (!matched) {
      expanded.push_back(parts[i]);
      ++i;
    }
  }
  icu::UnicodeString out;
  for (size_t k = 0; k < expanded.size(); ++k) {
    if (k > 0) out += icu::UnicodeString(u" ") + kDotWord + u" ";
    out += expanded[k];
  }
  return out;
}

std::string KoreanElectronic::ExpandUrl(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = flexible_url_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    const icu::UnicodeString& prefix = url_prefix_dict_.at(py::Group(m, 1));
    icu::UnicodeString domain = py::Group(m, 2);

    while (domain.endsWith(icu::UnicodeString(u"."))) domain.truncate(domain.length() - 1);
    return prefix + u", " + kDotWord + u" " + ExpandDomainParts(SplitDots(domain));
  });

  t = url_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    const icu::UnicodeString& prefix = url_prefix_dict_.at(py::Group(m, 1));
    icu::UnicodeString expanded = ExpandDomainParts(SplitDots(py::Group(m, 2) + u"." + py::Group(m, 3)));
    if (!prefix.isEmpty()) return prefix + u", " + kDotWord + u" " + expanded;
    return expanded;
  });
  return ToUtf8(t);
}

}

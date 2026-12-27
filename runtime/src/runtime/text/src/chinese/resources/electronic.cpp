#include "normaliser/chinese/resources/Electronic.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::chinese {

namespace {

std::vector<std::string> SplitOnChar(const std::string& s, char sep) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    if (i == s.size() || s[i] == sep) {
      parts.push_back(s.substr(start, i - start));
      start = i + 1;
    }
  }
  return parts;
}

std::string RStripChars(const std::string& s, const std::string& chars) {
  size_t end = s.size();
  while (end > 0 && chars.find(s[end - 1]) != std::string::npos) --end;
  return s.substr(0, end);
}

std::string Join(const std::vector<std::string>& parts, const std::string& sep) {
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out += sep;
    out += parts[i];
  }
  return out;
}

}

ChineseElectronic::ChineseElectronic()
    : flexible_url_re_(py::CompileRegex(
          u"(https?:\\/\\/www\\.|https?:\\/\\/|www\\.)"
          u"([a-zA-Z0-9][a-zA-Z0-9\\-]*(?:\\.[a-zA-Z0-9][a-zA-Z0-9\\-]*)+)")),
      url_re_(py::CompileRegex(
          u"(https?:\\/\\/www\\.|https?:\\/\\/|www\\.|)"
          u"([a-zA-Z0-9][a-zA-Z0-9\\-]*(?:\\.[a-zA-Z0-9][a-zA-Z0-9\\-]*)*)\\."
          u"(co\\.uk|com|de|at|ch|eu|org|net|fr|be|ca|es|mx|ar|co|uk|edu|gov|io)"
          u"(?![a-zA-Z0-9\\-])")) {
  url_prefix_dict_ = {
      {"http://", "H T T P"}, {"http://www.", "H T T P, W W W"},
      {"https://", "H T T P S"}, {"https://www.", "H T T P S, W W W"},
      {"www.", "W W W"}, {"", ""},
  };
  url_suffix_dict_ = {
      {"com", "com"}, {"de", "D E"}, {"at", "A T"}, {"ch", "C H"}, {"eu", "E U"},
      {"org", "org"}, {"net", "net"}, {"fr", "F R"}, {"be", "B E"}, {"ca", "C A"},
      {"es", "E S"}, {"mx", "M X"}, {"ar", "A R"}, {"co", "co"}, {"uk", "U K"},
      {"us", "U S"}, {"ac", "A C"}, {"edu", "E D U"}, {"gov", "gov"}, {"io", "I O"},
  };
  url_suffix_dict_["co.uk"] = std::string("co, ") + kDotWord + " U K";
  url_suffix_dict_["ac.uk"] = std::string("A C, ") + kDotWord + " U K";

  url_suffix_dict_["cn"] = "C N";
  url_suffix_dict_["hk"] = "H K";
  url_suffix_dict_["tw"] = "T W";
}

std::string ChineseElectronic::ExpandDomainParts(const std::vector<std::string>& parts) const {
  std::vector<std::string> expanded;
  size_t i = 0;
  while (i < parts.size()) {
    bool matched = false;
    for (size_t j = parts.size(); j > i; --j) {
      std::string candidate = Join(std::vector<std::string>(parts.begin() + i, parts.begin() + j), ".");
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
  return Join(expanded, std::string(" ") + kDotWord + " ");
}

icu::UnicodeString ChineseElectronic::ExpandFlexibleUrlMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string prefixKey = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string domain = RStripChars(ToUtf8(m.group(2, s2)), ".");

  const std::string& prefix = url_prefix_dict_.at(prefixKey);
  std::string domainExpanded = ExpandDomainParts(SplitOnChar(domain, '.'));
  return FromUtf8(prefix + ", " + kDotWord + " " + domainExpanded);
}

icu::UnicodeString ChineseElectronic::ExpandUrlMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string prefixKey = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string domainPart = ToUtf8(m.group(2, s2));
  UErrorCode s3 = U_ZERO_ERROR;
  std::string tld = ToUtf8(m.group(3, s3));

  std::string fullDomain = domainPart + "." + tld;
  std::string domainExpanded = ExpandDomainParts(SplitOnChar(fullDomain, '.'));
  const std::string& prefix = url_prefix_dict_.at(prefixKey);
  if (!prefix.empty()) return FromUtf8(prefix + ", " + kDotWord + " " + domainExpanded);
  return FromUtf8(domainExpanded);
}

std::string ChineseElectronic::ExpandUrl(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = flexible_url_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandFlexibleUrlMatch(m); });
  t = url_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUrlMatch(m); });
  return ToUtf8(t);
}

}

#include "normaliser/english/resources/Electronic.h"

#include "normaliser/base/PyUnicode.h"

#include <algorithm>
#include <cctype>

namespace normaliser::english {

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

std::vector<std::string> SplitOnAny(const std::string& s, const std::string& seps) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    if (i == s.size() || seps.find(s[i]) != std::string::npos) {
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

std::string LStripChars(const std::string& s, const std::string& chars) {
  size_t start = 0;
  while (start < s.size() && chars.find(s[start]) != std::string::npos) ++start;
  return s.substr(start);
}

std::string PyLower(const std::string& s) {
  std::string out;
  py::Lower(icu::UnicodeString::fromUTF8(s)).toUTF8String(out);
  return out;
}

std::string SpacedUpper(const std::string& s) {
  const icu::UnicodeString up = py::Upper(icu::UnicodeString::fromUTF8(s));
  icu::UnicodeString out;
  for (int32_t i = 0; i < up.length(); i = up.moveIndex32(i, 1)) {
    if (i > 0) out.append(u' ');
    out.append(up.char32At(i));
  }
  std::string utf8;
  out.toUTF8String(utf8);
  return utf8;
}

size_t CodePoints(const std::string& s) {
  return static_cast<size_t>(icu::UnicodeString::fromUTF8(s).countChar32());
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

EnglishElectronic::EnglishElectronic()
    : flexible_url_re_(py::CompileRegex(
          u"(https?:\\/\\/www\\.|https?:\\/\\/|www\\.)"
          u"([a-zA-Z0-9][a-zA-Z0-9\\-]*(?:\\.[a-zA-Z0-9][a-zA-Z0-9\\-]*)+)")),
      url_re_(py::CompileRegex(
          u"(https?:\\/\\/www\\.|https?:\\/\\/|www\\.|)"
          u"([a-zA-Z0-9][a-zA-Z0-9\\-]*(?:\\.[a-zA-Z0-9][a-zA-Z0-9\\-]*)*)\\."
          u"(co\\.uk|com|de|at|ch|eu|org|net|fr|be|ca|es|mx|ar|co|uk|edu|gov|io)"
          u"(?![a-zA-Z0-9\\-])")),
      email_re_(py::CompileRegex(u"([a-zA-Z0-9._+-]+)@([a-zA-Z0-9.-]+\\.[a-zA-Z]{2,})")),
      hashtag_re_(py::CompileRegex(u"#([a-zA-Z]\\w*)")),
      mention_re_(py::CompileRegex(u"@([a-zA-Z]\\w*)")),
      win_path_re_(py::CompileRegex(u"([A-Z]):\\\\([^\\s]+)")),
      url_with_path_re_(py::CompileRegex(
          u"([a-zA-Z0-9][a-zA-Z0-9\\-]*(?:\\.[a-zA-Z0-9][a-zA-Z0-9\\-]*)*)\\."
          u"(co\\.uk|com|de|at|ch|eu|org|net|fr|be|ca|es|mx|ar|co|uk|edu|gov|io)"
          u"(?![a-zA-Z0-9\\-])(/[a-zA-Z0-9/_-]*)?(\\?[a-zA-Z0-9=&_-]+)?")),
      couk_re_(py::CompileRegex(u"\\b(?:CO|co|Co)\\.(?:UK|uk|Uk)\\b")) {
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

  url_suffix_dict_["co.uk"] = "co, dot U K";
  url_suffix_dict_["ac.uk"] = "A C, dot U K";
}

std::string EnglishElectronic::SpellWord(const std::string& word) { return SpacedUpper(word); }

std::string EnglishElectronic::SpeakMarks(const std::string& label) {
  std::string out;
  out.reserve(label.size());
  for (char c : label) {
    if (c == '-') out += " dash ";
    else if (c == '_') out += " underscore ";
    else out += c;
  }
  return out;
}

bool EnglishElectronic::ShouldSpellLabel(const std::string& label) {
  if (CodePoints(label) > 4) return false;
  static const std::string kVowels = "aeiouAEIOU";
  for (char c : label) {
    if (std::isalpha(static_cast<unsigned char>(c)) && kVowels.find(c) != std::string::npos) {
      return false;
    }
  }
  return true;
}

std::string EnglishElectronic::ExpandDomainParts(const std::vector<std::string>& parts) const {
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
      const std::string& label = parts[i];
      expanded.push_back(ShouldSpellLabel(label) ? SpellWord(label) : SpeakMarks(label));
      ++i;
    }
  }
  return Join(expanded, ", dot ");
}

icu::UnicodeString EnglishElectronic::ExpandFlexibleUrlMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string prefixKey = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string domain = RStripChars(ToUtf8(m.group(2, s2)), ".");

  const std::string& prefix = url_prefix_dict_.at(prefixKey);
  std::string domainExpanded = ExpandDomainParts(SplitOnChar(domain, '.'));

  if (prefix.find("W W W") != std::string::npos || prefix.empty()) {
    return prefix.empty() ? FromUtf8("dot " + domainExpanded)
                           : FromUtf8(prefix + ", dot " + domainExpanded);
  }
  return FromUtf8(prefix + ", " + domainExpanded);
}

icu::UnicodeString EnglishElectronic::ExpandUrlMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string prefixKey = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string domainPart = ToUtf8(m.group(2, s2));
  UErrorCode s3 = U_ZERO_ERROR;
  std::string tld = ToUtf8(m.group(3, s3));

  std::string fullDomain = domainPart + "." + tld;
  std::string domainExpanded = ExpandDomainParts(SplitOnChar(fullDomain, '.'));
  const std::string& prefix = url_prefix_dict_.at(prefixKey);
  if (!prefix.empty()) return FromUtf8(prefix + ", dot " + domainExpanded);
  return FromUtf8(domainExpanded);
}

icu::UnicodeString EnglishElectronic::ExpandEmailMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string user = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string domain = ToUtf8(m.group(2, s2));

  std::vector<std::string> userParts = SplitOnChar(user, '.');
  for (auto& p : userParts) p = SpeakMarks(p);
  std::string userExpanded = Join(userParts, ", dot ");
  std::string domainExpanded = ExpandDomainParts(SplitOnChar(domain, '.'));

  return FromUtf8(userExpanded + ", at " + domainExpanded);
}

icu::UnicodeString EnglishElectronic::ExpandWinPathMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string drive = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string path = ToUtf8(m.group(2, s2));

  std::vector<std::string> parts = SplitOnAny(path, "/\\");
  std::vector<std::string> expandedParts;
  for (const std::string& part : parts) {
    size_t dot = part.rfind('.');
    if (dot != std::string::npos) {
      std::string name = part.substr(0, dot);
      std::string ext = part.substr(dot + 1);
      expandedParts.push_back(name + ", dot " + SpacedUpper(ext));
    } else {
      expandedParts.push_back(PyLower(part));
    }
  }
  return FromUtf8(drive + " drive, " + Join(expandedParts, ", "));
}

icu::UnicodeString EnglishElectronic::ExpandUrlWithPathMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string domainPart = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  std::string tld = ToUtf8(m.group(2, s2));
  UErrorCode s3 = U_ZERO_ERROR;
  int32_t pathStart = m.start(3, s3);
  std::string path = (U_SUCCESS(s3) && pathStart >= 0) ? ToUtf8(m.group(3, s3)) : "";
  UErrorCode s4 = U_ZERO_ERROR;
  int32_t queryStart = m.start(4, s4);
  std::string query = (U_SUCCESS(s4) && queryStart >= 0) ? ToUtf8(m.group(4, s4)) : "";

  std::string fullDomain = domainPart + "." + tld;
  std::vector<std::string> parts;
  parts.push_back(ExpandDomainParts(SplitOnChar(fullDomain, '.')));

  if (!path.empty()) {
    std::vector<std::string> pathParts = SplitOnChar(LStripChars(path, "/"), '/');
    parts.push_back("slash " + Join(pathParts, ", slash "));
  }
  if (!query.empty()) {
    std::string q = LStripChars(query, "?");
    std::vector<std::string> kvParts;
    for (const std::string& kv : SplitOnChar(q, '&')) {
      size_t eq = kv.find('=');
      if (eq != std::string::npos) {
        std::string k = kv.substr(0, eq);
        std::string v = kv.substr(eq + 1);
        std::string kExp = CodePoints(k) <= 3 ? SpellWord(k) : k;
        kvParts.push_back(kExp + " equals " + v);
      } else {
        kvParts.push_back(CodePoints(kv) <= 3 ? SpellWord(kv) : kv);
      }
    }
    parts.push_back("question mark, " + Join(kvParts, ", "));
  }
  return FromUtf8(Join(parts, ", "));
}

std::string EnglishElectronic::ExpandUrl(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = email_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandEmailMatch(m); });
  t = win_path_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandWinPathMatch(m); });
  t = hashtag_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    UErrorCode s = U_ZERO_ERROR;
    return icu::UnicodeString(u"hashtag ") + m.group(1, s);
  });
  t = mention_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    UErrorCode s = U_ZERO_ERROR;
    return icu::UnicodeString(u"at ") + m.group(1, s);
  });
  t = couk_re_.ReplaceAll(t, u"co, dot U K");
  t = flexible_url_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandFlexibleUrlMatch(m); });
  t = url_with_path_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUrlWithPathMatch(m); });
  t = url_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandUrlMatch(m); });
  return ToUtf8(t);
}

}

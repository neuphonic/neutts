#include "normaliser/portuguese/resources/Telephone.h"

#include <stdexcept>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/portuguese/resources/Utils.h"

namespace normaliser::portuguese {

namespace {

const icu::UnicodeString& PhoneBody() {
  static const icu::UnicodeString body =
      u"\\([0-9]+\\)[ ][0-9]{3,}(?:[\\.\\- ][0-9]+)*"
      u"|[0-9]{2,}(?:[\\.\\- ][0-9]{2,}){2,}"
      u"|[0-9]{4,}[\\.\\- ][0-9]{4,}"
      u"|[0-9]{3,}[\\.\\- ][0-9]{2,}[\\.\\- ][0-9]{3,}"
      u"|[0-9]{10,}";
  return body;
}

int64_t PyIntAscii(const std::string& s) {
  size_t i = 0;
  bool neg = false;
  if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
  if (i == s.size()) throw std::invalid_argument("int(): invalid literal");
  int64_t v = 0;
  for (; i < s.size(); ++i) {
    if (s[i] < '0' || s[i] > '9') throw std::invalid_argument("int(): invalid literal");
    v = v * 10 + (s[i] - '0');
  }
  return neg ? -v : v;
}

bool IsDelim(UChar c) { return c == u' ' || c == u'.' || c == u'-'; }
bool IsParen(UChar c) { return c == u'(' || c == u')'; }

using py::Strip;

icu::UnicodeString StripChars(const icu::UnicodeString& s, const icu::UnicodeString& chars) {
  int32_t start = 0, end = s.length();
  while (start < end && chars.indexOf(s[start]) >= 0) ++start;
  while (end > start && chars.indexOf(s[end - 1]) >= 0) --end;
  return icu::UnicodeString(s, start, end - start);
}

icu::UnicodeString RemoveChar(const icu::UnicodeString& s, UChar c) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < s.length(); ++i) {
    if (s[i] != c) out.append(s[i]);
  }
  return out;
}

icu::UnicodeString RemoveParens(const icu::UnicodeString& s) {
  return RemoveChar(RemoveChar(s, u'('), u')');
}

bool IsFullMatchDigitsOnly(const icu::UnicodeString& s) {

  static const IcuRegex re = py::CompileRegex(u"\\s*\\d+\\s*");
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(re.Pattern().matcher(s, status));
  return U_SUCCESS(status) && matcher->matches(status) && U_SUCCESS(status);
}

}

PortugueseTelephone::PortugueseTelephone()

    : phone_re_(py::CompileRegex(
          u"(?<!\\w)([\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(([\\.\\- \\/\\(\\)]*[0-9]){6,})")),
      bracket_cc_phone_re_(py::CompileRegex(icu::UnicodeString(u"(\\(\\+[0-9]{1,3}\\))[ ](") + PhoneBody() +
                                            u")")) {}

std::string PortugueseTelephone::DigitWords(const std::string& s) const {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (i > 0) out += " ";
    char c = s[i];
    if (c >= '0' && c <= '9') out += PortugueseNumberToWords(c - '0');
    else out += c;
  }
  return out;
}

std::string PortugueseTelephone::ExpandGroup(const std::string& clean) const {

  if (clean.size() == 2 && clean[0] != '0') {
    return PortugueseNumberToWords(PyIntAscii(clean));
  }
  return DigitWords(clean);
}

PortugueseTelephone::PhoneMatch PortugueseTelephone::MatchPhoneAtStart(const icu::UnicodeString& s) const {
  PhoneMatch result;
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(
      const_cast<icu::RegexPattern&>(phone_re_.Pattern()).matcher(s, status));
  if (U_FAILURE(status)) return result;
  UErrorCode ls = U_ZERO_ERROR;
  if (!matcher->lookingAt(ls) || U_FAILURE(ls)) return result;

  result.matched = true;
  UErrorCode gs = U_ZERO_ERROR;
  result.country_code = matcher->group(1, gs);
  gs = U_ZERO_ERROR;
  result.number = matcher->group(2, gs);
  return result;
}

std::optional<std::string> PortugueseTelephone::BuildPhoneExpansion(
    const icu::UnicodeString& country_code_raw, const icu::UnicodeString& number_raw) const {
  icu::UnicodeString countryCode = country_code_raw;
  icu::UnicodeString phoneNumber = number_raw;

  {
    const icu::UnicodeString all = Strip(country_code_raw + number_raw);

    static const IcuRegex range = py::CompileRegex(u"^([1-9][0-9]{0,3})\\s?-\\s?([1-9][0-9]{0,3})$");
    UErrorCode rs = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexMatcher> rm(const_cast<icu::RegexPattern&>(range.Pattern()).matcher(all, rs));
    if (U_SUCCESS(rs) && rm->matches(rs)) {
      const int64_t a = PyIntAscii(ToUtf8(rm->group(1, rs))), b = PyIntAscii(ToUtf8(rm->group(2, rs)));
      if (b > a) return PortugueseNumberToWords(a) + " a " + PortugueseNumberToWords(b);
    }
    static const IcuRegex grouped = py::CompileRegex(u"[0-9][\\s.\\-/][0-9]");
    if (!all.isEmpty() && all.indexOf(u'+') < 0 && all[0] != u'0' && all[0] != u'(' && !grouped.FindAll(all).empty()) {
      std::string out, current;
      auto flush = [&]() {
        if (current.empty()) return;
        size_t z = 0;
        while (z < current.size() && current[z] == '0') ++z;
        std::string words;
        if (z < current.size() && current.size() - z <= 4) {
          for (size_t k = 0; k < z; ++k) words += "zero ";
          words += PortugueseNumberToWords(PyIntAscii(current.substr(z)));
        } else {
          words = DigitWords(current);
        }
        out += (out.empty() ? "" : ", ") + words;
        current.clear();
      };
      for (int32_t k = 0; k < all.length(); ++k) {
        const UChar c = all[k];
        if (c >= u'0' && c <= u'9') current += static_cast<char>(c);
        else flush();
      }
      flush();
      return out;
    }
  }

  if (!countryCode.isEmpty()) {
    icu::UnicodeString ccDigits = StripChars(countryCode, u" .-/+");
    if (!ccDigits.isEmpty() && ccDigits[0] == u'0') {
      phoneNumber = countryCode + phoneNumber;
      countryCode.remove();
    }
  }

  if (countryCode.isEmpty() && IsFullMatchDigitsOnly(phoneNumber)) return std::nullopt;

  std::string phoneString;
  if (!countryCode.isEmpty()) {
    if (countryCode.indexOf(u'+') >= 0) {
      phoneString += "mais ";
      countryCode = RemoveChar(countryCode, u'+');
    }
    countryCode = StripChars(countryCode, u" .-/");
    phoneString += PortugueseNumberToWords(std::stoll(ToUtf8(countryCode))) + ", ";
  }

  icu::UnicodeString stripped = Strip(phoneNumber);
  std::vector<std::string> groupParts;
  icu::UnicodeString current;
  auto flush = [&]() {
    std::string clean = ToUtf8(RemoveParens(current));
    if (!clean.empty()) groupParts.push_back(ExpandGroup(clean));
    current.remove();
  };
  for (int32_t i = 0; i < stripped.length(); ++i) {
    UChar c = stripped[i];
    if (IsDelim(c)) {
      flush();
    } else {
      current.append(c);
    }
  }
  flush();

  for (size_t i = 0; i < groupParts.size(); ++i) {
    if (i > 0) phoneString += ", ";
    phoneString += groupParts[i];
  }
  return ToUtf8(Strip(FromUtf8(phoneString)));
}

icu::UnicodeString PortugueseTelephone::ExpandPhoneNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString countryCode = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  std::optional<std::string> result = BuildPhoneExpansion(countryCode, number);
  if (!result.has_value()) {
    UErrorCode s0 = U_ZERO_ERROR;
    return m.group(s0);
  }
  return FromUtf8(*result);
}

icu::UnicodeString PortugueseTelephone::ExpandBracketCcMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString ccStr = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString phoneStr = m.group(2, s2);

  std::string ccDigits;
  for (int32_t i = 0; i < ccStr.length(); ++i) {
    UChar c = ccStr[i];
    if (c >= u'0' && c <= u'9') ccDigits += static_cast<char>(c);
  }
  std::vector<std::string> groups;
  groups.push_back("plus " + DigitWords(ccDigits));

  PhoneMatch pm = MatchPhoneAtStart(phoneStr);
  if (pm.matched) {
    icu::UnicodeString phoneNumber = py::LStrip(pm.number);
    icu::UnicodeString current;
    auto flush = [&]() {
      std::string joined = ToUtf8(current);
      if (!joined.empty()) groups.push_back(DigitWords(joined));
      current.remove();
    };
    for (int32_t i = 0; i < phoneNumber.length(); ++i) {
      UChar c = phoneNumber[i];
      if (IsDelim(c)) {
        flush();
      } else if (IsParen(c)) {
        continue;
      } else {
        current.append(c);
      }
    }
    flush();
  } else {
    std::string digitsOnly;
    for (int32_t i = 0; i < phoneStr.length(); ++i) {
      UChar c = phoneStr[i];
      if (c >= u'0' && c <= u'9') digitsOnly += static_cast<char>(c);
    }
    groups.push_back(DigitWords(digitsOnly));
  }

  std::string joined;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (i > 0) joined += ", ";
    joined += groups[i];
  }
  return FromUtf8(joined);
}

std::string PortugueseTelephone::ExpandPhone(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);

  t = bracket_cc_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBracketCcMatch(m); });
  t = phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPhoneNumberMatch(m); });
  return ToUtf8(t);
}

}

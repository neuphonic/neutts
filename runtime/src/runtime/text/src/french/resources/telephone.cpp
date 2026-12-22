#include "normaliser/french/resources/Telephone.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/french/resources/Utils.h"

namespace normaliser::french {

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

bool IsDelim(UChar c) { return c == u' ' || c == u'.' || c == u'-'; }
bool IsParen(UChar c) { return c == u'(' || c == u')'; }

using py::LStrip;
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

bool FullMatch(const IcuRegex& re, const icu::UnicodeString& s) {
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(re.Pattern().matcher(s, status));
  if (U_FAILURE(status)) return false;
  UErrorCode ms = U_ZERO_ERROR;
  bool matches = matcher->matches(ms);
  return U_SUCCESS(ms) && matches;
}

}

FrenchTelephone::FrenchTelephone()
    : phone_re_(py::CompileRegex(
          u"(?<!\\w)([\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(([\\.\\- \\/\\(\\)]*[0-9]){6,})")),
      bracket_cc_phone_re_(py::CompileRegex(icu::UnicodeString(u"(\\(\\+[0-9]{1,3}\\))[ ](") + PhoneBody() +
                                            u")")),
      word_phone_re_(py::CompileRegex(
          icu::UnicodeString(u"([A-Za-z]) ((?:[\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(?:") + PhoneBody() +
          u"))")),
      bare_digits_re_(py::CompileRegex(u"\\s*\\d+\\s*")) {}

std::string FrenchTelephone::DigitWords(const std::string& s) const {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (i > 0) out += " ";
    char c = s[i];
    if (c >= '0' && c <= '9') out += FrenchNumberToWords(c - '0');
    else out += c;
  }
  return out;
}

std::string FrenchTelephone::ExpandGroup(const std::string& clean) const {

  if (clean.size() == 2 && clean[0] != '0') {
    return FrenchNumberToWords(std::stoll(py::IntDigits(FromUtf8(clean))));
  }

  size_t z = 0;
  while (z < clean.size() && clean[z] == '0') ++z;
  bool digits = z < clean.size() && clean.size() >= 3;
  for (size_t i = 0; i < clean.size(); ++i) digits = digits && clean[i] >= '0' && clean[i] <= '9';
  if (digits && clean.size() - z <= 4) {
    std::string out;
    for (size_t i = 0; i < z; ++i) out += "zéro ";
    return out + FrenchNumberToWords(std::stoll(clean.substr(z)));
  }
  return DigitWords(clean);
}

FrenchTelephone::PhoneMatch FrenchTelephone::MatchPhoneAtStart(const icu::UnicodeString& s) const {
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
  UErrorCode es = U_ZERO_ERROR;
  int32_t end = matcher->end(es);
  result.whole = icu::UnicodeString(s, 0, end);
  return result;
}

std::optional<std::string> FrenchTelephone::BuildPhoneExpansion(
    const icu::UnicodeString& country_code_raw, const icu::UnicodeString& number_raw) const {
  icu::UnicodeString countryCode = country_code_raw;
  icu::UnicodeString phoneNumber = number_raw;

  if (!countryCode.isEmpty()) {
    icu::UnicodeString ccDigits = StripChars(countryCode, u" .-/+");
    if (!ccDigits.isEmpty() && ccDigits[0] == u'0') {
      phoneNumber = countryCode + phoneNumber;
      countryCode.remove();
    }
  }

  if (countryCode.isEmpty() && FullMatch(bare_digits_re_, phoneNumber)) return std::nullopt;

  std::string phoneString;
  if (!countryCode.isEmpty()) {
    if (countryCode.indexOf(u'+') >= 0) {
      phoneString += "plus ";
      countryCode = RemoveChar(countryCode, u'+');
    }
    countryCode = StripChars(countryCode, u" .-/");

    phoneString += FrenchNumberToWords(std::stoll(py::IntDigits(countryCode))) + ", ";
  }

  icu::UnicodeString stripped = Strip(phoneNumber);
  std::vector<std::string> groupParts;
  icu::UnicodeString current;
  auto flush = [&]() {
    std::string clean = ToUtf8(RemoveChar(RemoveChar(current, u'('), u')'));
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

icu::UnicodeString FrenchTelephone::ExpandPhoneNumberMatch(icu::RegexMatcher& m) const {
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

icu::UnicodeString FrenchTelephone::ExpandBracketCcMatch(icu::RegexMatcher& m) const {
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
    icu::UnicodeString phoneNumber = LStrip(pm.number);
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

icu::UnicodeString FrenchTelephone::WordPhoneSubMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString letter = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString phoneStr = m.group(2, s2);

  PhoneMatch pm = MatchPhoneAtStart(phoneStr);
  if (!pm.matched) {
    UErrorCode s0 = U_ZERO_ERROR;
    return m.group(s0);
  }
  std::optional<std::string> result = BuildPhoneExpansion(pm.country_code, pm.number);

  icu::UnicodeString expandedU = LStrip(result.has_value() ? FromUtf8(*result) : pm.whole);
  icu::UnicodeString phoneLstripped = LStrip(phoneStr);
  bool startsWithPlus = phoneLstripped.length() > 0 && phoneLstripped[0] == u'+';
  return letter + (startsWithPlus ? u" " : u", ") + expandedU;
}

std::string FrenchTelephone::ExpandPhone(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = bracket_cc_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBracketCcMatch(m); });
  t = word_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return WordPhoneSubMatch(m); });
  t = phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPhoneNumberMatch(m); });
  return ToUtf8(t);
}

}

#include "normaliser/chinese/resources/Telephone.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/chinese/resources/Utils.h"

namespace normaliser::chinese {

namespace {

using py::LStrip;
using py::Strip;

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

icu::UnicodeString StripChars(const icu::UnicodeString& s, const icu::UnicodeString& chars) {
  int32_t start = 0, end = s.length();
  while (start < end && chars.indexOf(s[start]) >= 0) ++start;
  while (end > start && chars.indexOf(s[end - 1]) >= 0) --end;
  return icu::UnicodeString(s, start, end - start);
}

bool IsFullMatchDigitsOnly(const icu::UnicodeString& s) {

  icu::UnicodeString t = Strip(s);
  if (t.isEmpty()) return false;
  for (int32_t i = 0; i < t.length();) {
    UChar32 c = t.char32At(i);
    if (!py::IsReDigit(c)) return false;
    i += U16_LENGTH(c);
  }
  return true;
}

}

ChineseTelephone::ChineseTelephone()
    : phone_re_(py::CompileRegex(icu::UnicodeString(u"([\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(") +
                                 PhoneBody() + icu::UnicodeString(u")"))),
      bracket_cc_phone_re_(py::CompileRegex(icu::UnicodeString(u"(\\(\\+[0-9]{1,3}\\))[ ](") +
                                            PhoneBody() + icu::UnicodeString(u")"))),
      word_phone_re_(py::CompileRegex(
          icu::UnicodeString(u"([A-Za-z]) ((?:[\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(?:") + PhoneBody() +
          icu::UnicodeString(u"))"))) {}

icu::UnicodeString ChineseTelephone::DigitToChinese(UChar32 c) {
  if (c >= u'0' && c <= u'9') return FromUtf8(IntToChinese(c - u'0'));
  return icu::UnicodeString(c);
}

icu::UnicodeString ChineseTelephone::DigitWords(const icu::UnicodeString& s) {
  icu::UnicodeString out;
  for (int32_t i = 0; i < s.length(); ++i) {
    if (i > 0) out += u" ";
    out += DigitToChinese(s[i]);
  }
  return out;
}

ChineseTelephone::PhoneMatch ChineseTelephone::MatchPhoneAtStart(const icu::UnicodeString& s) const {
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

std::optional<icu::UnicodeString> ChineseTelephone::BuildPhoneExpansion(
    const icu::UnicodeString& country_code_raw, const icu::UnicodeString& number_raw) const {
  bool hasCc = !country_code_raw.isEmpty();
  icu::UnicodeString countryCode = country_code_raw;
  icu::UnicodeString phoneNumber = number_raw;

  if (!hasCc && IsFullMatchDigitsOnly(phoneNumber)) return std::nullopt;

  if (hasCc) {
    icu::UnicodeString ccDigits = StripChars(countryCode, u" .-/+");
    if (!ccDigits.isEmpty() && ccDigits[0] == u'0') {
      phoneNumber = countryCode + phoneNumber;
      hasCc = false;
      countryCode.remove();
    }
  }

  icu::UnicodeString result;
  if (hasCc) {
    if (countryCode.indexOf(u'+') >= 0) result += u"加";
    icu::UnicodeString ccClean;
    for (int32_t i = 0; i < countryCode.length(); ++i) {
      UChar c = countryCode[i];
      if (c >= u'0' && c <= u'9') ccClean += c;
    }
    for (int32_t i = 0; i < ccClean.length(); ++i) result += DigitToChinese(ccClean[i]);
    result += u"，";
  }

  icu::UnicodeString stripped = Strip(phoneNumber);
  std::vector<icu::UnicodeString> groupParts;
  icu::UnicodeString current;
  auto flush = [&]() {
    icu::UnicodeString clean;
    for (int32_t i = 0; i < current.length(); ++i) {
      UChar c = current[i];
      if (c != u'(' && c != u')') clean += c;
    }
    if (!clean.isEmpty()) {
      icu::UnicodeString word;
      for (int32_t i = 0; i < clean.length(); ++i) word += DigitToChinese(clean[i]);
      groupParts.push_back(word);
    }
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
    if (i > 0) result += u"，";
    result += groupParts[i];
  }
  return Strip(result);
}

icu::UnicodeString ChineseTelephone::ExpandPhoneNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString countryCode = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  std::optional<icu::UnicodeString> result = BuildPhoneExpansion(countryCode, number);
  if (!result.has_value()) {
    UErrorCode s0 = U_ZERO_ERROR;
    return m.group(s0);
  }
  return *result;
}

icu::UnicodeString ChineseTelephone::ExpandBracketCcMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString ccStr = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString phoneStr = m.group(2, s2);

  icu::UnicodeString ccDigits;
  for (int32_t i = 0; i < ccStr.length(); ++i) {
    UChar c = ccStr[i];
    if (c >= u'0' && c <= u'9') ccDigits += c;
  }
  std::vector<icu::UnicodeString> groups;
  groups.push_back(icu::UnicodeString(u"plus ") + DigitWords(ccDigits));

  PhoneMatch pm = MatchPhoneAtStart(phoneStr);
  if (pm.matched) {
    icu::UnicodeString phoneNumber = LStrip(pm.number);
    icu::UnicodeString current;
    auto flush = [&]() {
      icu::UnicodeString joined;
      for (int32_t i = 0; i < current.length(); ++i) {
        UChar c = current[i];
        if (c != u'(' && c != u')') joined += c;
      }
      if (!joined.isEmpty()) groups.push_back(DigitWords(joined));
      current.remove();
    };
    for (int32_t i = 0; i < phoneNumber.length(); ++i) {
      UChar c = phoneNumber[i];
      if (IsDelim(c)) {
        flush();
      } else {
        current.append(c);
      }
    }
    flush();
  } else {
    icu::UnicodeString digitsOnly;
    for (int32_t i = 0; i < phoneStr.length(); ++i) {
      UChar c = phoneStr[i];
      if (c >= u'0' && c <= u'9') digitsOnly += c;
    }
    groups.push_back(DigitWords(digitsOnly));
  }

  icu::UnicodeString joined;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (i > 0) joined += u", ";
    joined += groups[i];
  }
  return joined;
}

icu::UnicodeString ChineseTelephone::WordPhoneSubMatch(icu::RegexMatcher& m) const {
  UErrorCode s1 = U_ZERO_ERROR;
  icu::UnicodeString letter = m.group(1, s1);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString phoneStr = m.group(2, s2);

  PhoneMatch pm = MatchPhoneAtStart(phoneStr);
  if (!pm.matched) {
    UErrorCode s0 = U_ZERO_ERROR;
    return m.group(s0);
  }
  std::optional<icu::UnicodeString> result = BuildPhoneExpansion(pm.country_code, pm.number);
  icu::UnicodeString expanded = result.has_value() ? *result : pm.whole;
  icu::UnicodeString expandedLstripped = LStrip(expanded);
  icu::UnicodeString phoneLstripped = LStrip(phoneStr);
  bool startsWithPlus = phoneLstripped.length() > 0 && phoneLstripped[0] == u'+';
  return letter + (startsWithPlus ? u" " : u", ") + expandedLstripped;
}

std::string ChineseTelephone::ExpandPhone(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = bracket_cc_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBracketCcMatch(m); });
  t = word_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return WordPhoneSubMatch(m); });
  t = phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPhoneNumberMatch(m); });
  return ToUtf8(t);
}

}

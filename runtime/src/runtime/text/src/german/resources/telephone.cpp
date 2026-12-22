#include "normaliser/german/resources/Telephone.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/german/resources/Utils.h"

namespace normaliser::german {

namespace {

const icu::UnicodeString& PhoneBody() {
  static const icu::UnicodeString body =
      u"0[1-9][0-9]{1,4}[ /][0-9]{5,}(?![0-9])"
      u"|\\([0-9]+\\)[ ][0-9]{3,}(?:[\\.\\- ][0-9]+)*"
      u"|[0-9]{2,}(?:[\\.\\- ][0-9]{2,}){2,}"
      u"|[0-9]{4,}[\\.\\- ][0-9]{4,}"
      u"|[0-9]{3,}[\\.\\- ][0-9]{2,}[\\.\\- ][0-9]{3,}"
      u"|[0-9]{10,}";
  return body;
}

bool IsDelim(UChar c) { return c == u' ' || c == u'.' || c == u'-'; }
bool IsParen(UChar c) { return c == u'(' || c == u')'; }

using py::LStrip;

}

GermanTelephone::GermanTelephone()
    : phone_re_(py::CompileRegex(icu::UnicodeString(u"([\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(") +
                                 PhoneBody() + u")")),
      bracket_cc_phone_re_(py::CompileRegex(icu::UnicodeString(u"(\\(\\+[0-9]{1,3}\\))[ ](") + PhoneBody() +
                                            u")")),
      word_phone_re_(py::CompileRegex(
          icu::UnicodeString(u"([A-Za-z]) ((?:[\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(?:") + PhoneBody() +
          u"))")),
      intl_phone_re_(py::CompileRegex(u"(?<!\\w)\\+([0-9]{1,3})\\s+((?:[0-9]+[\\s\\-\\.])*[0-9]+)\\b")),
      bare_digits_re_(py::CompileRegex(u"\\s*\\d+\\s*")) {}

std::string GermanTelephone::DigitWords(const std::string& s) const {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (i > 0) out += " ";
    char c = s[i];
    if (c >= '0' && c <= '9') {
      out += GermanExpandNumberWord(c - '0');
    } else {
      out += c;
    }
  }
  return out;
}

GermanTelephone::PhoneMatch GermanTelephone::MatchPhoneAtStart(const icu::UnicodeString& s) const {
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

std::vector<std::string> GermanTelephone::SplitPhoneGroups(const icu::UnicodeString& numberRaw) const {
  icu::UnicodeString number = LStrip(numberRaw);
  std::vector<std::string> groups;
  std::string current;
  for (int32_t i = 0; i < number.length(); ++i) {
    UChar c = number[i];
    if (IsDelim(c)) {
      if (!current.empty()) {
        groups.push_back(DigitWords(current));
        current.clear();
      }
    } else if (IsParen(c)) {
      continue;
    } else {
      current += static_cast<char>(c);
    }
  }
  if (!current.empty()) groups.push_back(DigitWords(current));
  return groups;
}

std::string GermanTelephone::BuildPhoneExpansion(const icu::UnicodeString& countryCodeRaw,
                                                   const icu::UnicodeString& number,
                                                   const icu::UnicodeString& whole) const {
  std::vector<std::string> groups;

  {
    icu::UnicodeString all = countryCodeRaw + number;
    int32_t i = 0;
    while (i < all.length() && all[i] == u' ') ++i;
    const bool phone = all.indexOf(u'+') >= 0 || (i < all.length() && (all[i] == u'0' || all[i] == u'('));
    if (!phone) {
      std::string joined, current;
      auto flush = [&]() {
        if (current.empty()) return;
        size_t z = 0;
        while (z < current.size() && current[z] == '0') ++z;
        std::string words;
        if (z < current.size() && current.size() - z <= 4) {
          for (size_t k = 0; k < z; ++k) words += "null ";
          words += GermanExpandNumberWordDigits(current.substr(z));
        } else {
          words = DigitWords(current);
        }
        joined += (joined.empty() ? "" : ", ") + words;
        current.clear();
      };
      for (int32_t k = 0; k < all.length(); ++k) {
        const UChar c = all[k];
        if (c >= u'0' && c <= u'9') current += static_cast<char>(c);
        else flush();
      }
      flush();
      return ((whole.length() > 0 && whole[0] == u' ') ? " " : "") + joined;
    }
  }

  if (!countryCodeRaw.isEmpty()) {
    icu::UnicodeString countryCode = countryCodeRaw;
    std::string prefix;
    if (countryCode.indexOf(u'+') >= 0) {
      prefix = "plus ";
      icu::UnicodeString stripped;
      for (int32_t i = 0; i < countryCode.length(); ++i) {
        if (countryCode[i] != u'+') stripped.append(countryCode[i]);
      }
      countryCode = stripped;
    }
    std::string ccDigits;
    for (int32_t i = 0; i < countryCode.length(); ++i) {
      UChar c = countryCode[i];
      if (c == u'.' || c == u' ' || c == u'-') continue;
      ccDigits += static_cast<char>(c);
    }
    groups.push_back(prefix + DigitWords(ccDigits));
  }

  for (auto& g : SplitPhoneGroups(number)) groups.push_back(std::move(g));

  std::string leading = (whole.length() > 0 && whole[0] == u' ') ? " " : "";
  std::string joined;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (i > 0) joined += ", ";
    joined += groups[i];
  }
  return leading + joined;
}

bool GermanTelephone::IsBareDigitRunNoCountryCode(const icu::UnicodeString& countryCode,
                                                    const icu::UnicodeString& number) const {
  if (!countryCode.isEmpty()) return false;

  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(
      const_cast<icu::RegexPattern&>(bare_digits_re_.Pattern()).matcher(number, status));
  if (U_FAILURE(status)) return false;
  UErrorCode ms = U_ZERO_ERROR;
  bool matches = matcher->matches(ms);
  return U_SUCCESS(ms) && matches;
}

icu::UnicodeString GermanTelephone::ExpandPhoneNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString countryCode = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);
  UErrorCode s0 = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(s0);

  if (IsBareDigitRunNoCountryCode(countryCode, number)) return whole;
  return FromUtf8(BuildPhoneExpansion(countryCode, number, whole));
}

icu::UnicodeString GermanTelephone::ExpandBracketCcMatch(icu::RegexMatcher& m) const {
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
    for (auto& g : SplitPhoneGroups(pm.number)) groups.push_back(std::move(g));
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

icu::UnicodeString GermanTelephone::WordPhoneSubMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString letter = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString phoneStr = m.group(2, s2);

  PhoneMatch pm = MatchPhoneAtStart(phoneStr);
  if (pm.matched) {

    icu::UnicodeString expandedU =
        IsBareDigitRunNoCountryCode(pm.country_code, pm.number)
            ? LStrip(pm.whole)
            : LStrip(FromUtf8(BuildPhoneExpansion(pm.country_code, pm.number, pm.whole)));
    icu::UnicodeString phoneLstripped = LStrip(phoneStr);
    bool startsWithPlus = phoneLstripped.length() > 0 && phoneLstripped[0] == u'+';
    return letter + (startsWithPlus ? u" " : u", ") + expandedU;
  }
  UErrorCode s0 = U_ZERO_ERROR;
  return m.group(s0);
}

icu::UnicodeString GermanTelephone::ExpandIntlMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string ccStr = ToUtf8(m.group(1, status));
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString number = m.group(2, s2);

  std::string cc = GermanExpandNumberWord(std::stoll(py::IntDigits(FromUtf8(ccStr))));

  std::vector<std::string> parts;
  std::string current;
  for (int32_t i = 0; i < number.length(); ++i) {
    UChar c = number[i];
    bool isSep = (c == u'-' || c == u'.' || py::IsReSpace(c));
    if (isSep) {
      if (!current.empty()) { parts.push_back(current); current.clear(); }
    } else {
      current += static_cast<char>(c);
    }
  }
  if (!current.empty()) parts.push_back(current);

  std::string digitGroups;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) digitGroups += ", ";
    digitGroups += DigitWords(parts[i]);
  }
  return FromUtf8("plus " + cc + ", " + digitGroups);
}

std::string GermanTelephone::ExpandPhone(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = intl_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandIntlMatch(m); });

  t = bracket_cc_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandBracketCcMatch(m); });
  t = word_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return WordPhoneSubMatch(m); });
  t = phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandPhoneNumberMatch(m); });
  return ToUtf8(t);
}

}

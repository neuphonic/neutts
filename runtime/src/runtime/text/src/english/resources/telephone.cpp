#include "normaliser/english/resources/Telephone.h"

#include "normaliser/base/PyUnicode.h"

namespace normaliser::english {

namespace {

constexpr char16_t kPhoneBody[] =
    u"\\([0-9]+\\)[ ][0-9]{3,}(?:[\\.\\- ][0-9]+)*"
    u"|[0-9]{2,}(?:[\\.\\- ][0-9]{2,}){2,}"
    u"|[0-9]{4,}[\\.\\- ][0-9]{4,}"
    u"|[0-9]{3,}[\\.\\- ][0-9]{2,}[\\.\\- ][0-9]{3,}"
    u"|[0-9]{10,}";

icu::UnicodeString Group(icu::RegexMatcher& m, int g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(g, status);
}

icu::UnicodeString Join(const std::vector<icu::UnicodeString>& parts, const char16_t* sep) {
  icu::UnicodeString out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out += sep;
    out += parts[i];
  }
  return out;
}

}

EnglishTelephone::EnglishTelephone()
    : phone_re_(py::CompileRegex(icu::UnicodeString(u"([\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(") +
                                 kPhoneBody + u")")),
      bracket_cc_phone_re_(py::CompileRegex(icu::UnicodeString(u"(\\(\\+[0-9]{1,3}\\))[ ](") +
                                            kPhoneBody + u")")),
      word_phone_re_(py::CompileRegex(
          icu::UnicodeString(u"([A-Za-z]) ((?:[\\+]{0,1}[0-9]{1,3}[\\.\\- \\/]){0,1}(?:") +
          kPhoneBody + u"))")),
      toll_free_re_(py::CompileRegex(u"^(\\s*)(one, )?eight zero zero(?=,)")) {
  for (int d = 0; d < 10; ++d) {
    digit_words_[d] = FromUtf8(utils_.ExpandNumber(std::string(1, static_cast<char>('0' + d))));
  }
}

icu::UnicodeString EnglishTelephone::DigitWords(const icu::UnicodeString& s) const {
  icu::UnicodeString out;
  for (int32_t i = 0; i < s.length();) {
    UChar32 c = s.char32At(i);
    int32_t n = U16_LENGTH(c);
    if (i > 0) out += u' ';
    if (c >= u'0' && c <= u'9') {
      out += digit_words_[c - u'0'];
    } else {
      out += FromUtf8(utils_.ExpandNumber(ToUtf8(icu::UnicodeString(s, i, n))));
    }
    i += n;
  }
  return out;
}

void EnglishTelephone::SplitPhoneGroups(const icu::UnicodeString& number,
                                        std::vector<icu::UnicodeString>* groups) const {
  icu::UnicodeString current;
  for (int32_t i = 0; i < number.length(); ++i) {
    UChar c = number[i];
    if (c == u' ' || c == u'.' || c == u'-') {
      if (!current.isEmpty()) {
        groups->push_back(DigitWords(current));
        current.remove();
      }
    } else if (c == u'(' || c == u')') {
      continue;
    } else {
      current += c;
    }
  }
  if (!current.isEmpty()) groups->push_back(DigitWords(current));
}

icu::UnicodeString EnglishTelephone::ExpandPhoneNumber(const icu::UnicodeString& countryCodeRaw,
                                                       const icu::UnicodeString& number,
                                                       const icu::UnicodeString& whole) const {
  std::vector<icu::UnicodeString> groups;
  if (!countryCodeRaw.isEmpty()) {
    icu::UnicodeString prefix;
    icu::UnicodeString countryCode = countryCodeRaw;
    if (countryCode.indexOf(u'+') >= 0) {
      prefix = u"plus ";
      countryCode.findAndReplace(u"+", u"");
    }
    icu::UnicodeString ccDigits;
    for (int32_t i = 0; i < countryCode.length(); ++i) {
      UChar c = countryCode[i];
      if (c != u'.' && c != u' ' && c != u'-') ccDigits += c;
    }
    groups.push_back(prefix + DigitWords(ccDigits));
  }
  SplitPhoneGroups(py::LStrip(number), &groups);
  icu::UnicodeString out = (whole.length() > 0 && whole[0] == u' ') ? u" " : u"";
  out += Join(groups, u", ");

  return toll_free_re_.ReplaceAllFn(out, [](icu::RegexMatcher& x) {
    return Group(x, 1) + (Group(x, 2).isEmpty() ? u"" : u"one ") + u"eight hundred";
  });
}

icu::UnicodeString EnglishTelephone::ExpandPhoneNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return ExpandPhoneNumber(Group(m, 1), Group(m, 2), m.group(status));
}

icu::UnicodeString EnglishTelephone::ExpandBracketCcMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString ccStr = Group(m, 1);
  icu::UnicodeString phoneStr = Group(m, 2);

  auto digitsOnly = [](const icu::UnicodeString& s) {
    icu::UnicodeString out;
    for (int32_t i = 0; i < s.length();) {
      UChar32 c = s.char32At(i);
      if (py::IsReDigit(c)) out.append(c);
      i += U16_LENGTH(c);
    }
    return out;
  };
  std::vector<icu::UnicodeString> groups;
  groups.push_back(icu::UnicodeString(u"plus ") + DigitWords(digitsOnly(ccStr)));
  UErrorCode ms = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> pm(
      const_cast<icu::RegexPattern&>(phone_re_.Pattern()).matcher(phoneStr, ms));
  if (pm->lookingAt(ms)) {
    SplitPhoneGroups(py::LStrip(Group(*pm, 2)), &groups);
  } else {
    groups.push_back(DigitWords(digitsOnly(phoneStr)));
  }
  return Join(groups, u", ");
}

icu::UnicodeString EnglishTelephone::WordPhoneSubMatch(icu::RegexMatcher& m) const {
  icu::UnicodeString letter = Group(m, 1);
  icu::UnicodeString phoneStr = Group(m, 2);
  UErrorCode ms = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> pm(
      const_cast<icu::RegexPattern&>(phone_re_.Pattern()).matcher(phoneStr, ms));
  if (!pm->lookingAt(ms)) {
    UErrorCode s = U_ZERO_ERROR;
    return m.group(s);
  }
  UErrorCode es = U_ZERO_ERROR;
  icu::UnicodeString whole(phoneStr, 0, pm->end(es));
  icu::UnicodeString expanded = py::LStrip(ExpandPhoneNumber(Group(*pm, 1), Group(*pm, 2), whole));
  icu::UnicodeString lstripped = py::LStrip(phoneStr);
  bool plus = lstripped.length() > 0 && lstripped[0] == u'+';
  return letter + (plus ? u" " : u", ") + expanded;
}

icu::UnicodeString EnglishTelephone::ExpandPhone(const icu::UnicodeString& text) const {
  icu::UnicodeString t = bracket_cc_phone_re_.ReplaceAllFn(
      text, [this](icu::RegexMatcher& m) { return ExpandBracketCcMatch(m); });
  t = word_phone_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return WordPhoneSubMatch(m); });

  const icu::UnicodeString src = t;
  return phone_re_.ReplaceAllFn(src, [this, &src](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    int32_t start = m.start(status);
    icu::UnicodeString lead;
    if (start > 0) {
      UChar32 prev = src.char32At(start - 1);
      if (prev < 0x80 && ((prev >= u'a' && prev <= u'z') || (prev >= u'A' && prev <= u'Z'))) lead = u" ";
    }
    return lead + ExpandPhoneNumberMatch(m);
  });
}

std::string EnglishTelephone::ExpandPhone(const std::string& text) const {
  return ToUtf8(ExpandPhone(FromUtf8(text)));
}

}

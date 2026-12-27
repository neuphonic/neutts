#include "normaliser/english/resources/Utils.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/NumberWords.h"

#include <array>
#include <cctype>
#include <vector>

#include "normaliser/base/resources/IcuNumber.h"

namespace normaliser::english {

namespace {

constexpr std::array<const char*, 10> kDigitWords = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
};

const IcuRegex& HyphenRe() {
  static const IcuRegex re(u"-");
  return re;
}

icu::UnicodeString StripHyphens(icu::UnicodeString s) {
  return HyphenRe().ReplaceAll(s, u" ");
}

icu::UnicodeString RawEnglishCardinal(const std::string& digits) {
  if (digits.size() <= 27) return FromUtf8(number_words::EnglishCardinal(digits));
  std::string out;
  for (char digit : digits) {
    if (!out.empty()) out += ' ';
    out += kDigitWords[static_cast<size_t>(digit - '0')];
  }
  return FromUtf8(out);
}

icu::UnicodeString AndStrippedCommaKept(const std::string& digits) {
  icu::UnicodeString s = StripHyphens(RawEnglishCardinal(digits));
  static const IcuRegex hundredAnd(u"hundred and ");
  return hundredAnd.ReplaceAll(s, u"hundred ");
}

}

EnglishUtils::EnglishUtils()

    : large_comma_re_(py::CompileRegex(u"\\b(\\d{1,3}(?:,\\d{3})+)\\b")) {
  decimal_number_re_ = IcuRegex(u"([0-9]*\\.[0-9]+)");

}

std::string EnglishUtils::ConvertNumberToOrdinal(const std::string& number) const {
  if (number.empty()) return number;
  char last = number.back();
  std::string suffix;
  switch (last) {
    case '1': suffix = "st"; break;
    case '2': suffix = "nd"; break;
    case '3': suffix = "rd"; break;
    default: suffix = "th"; break;
  }
  return number + suffix;
}

icu::UnicodeString EnglishUtils::ExpandAlphaNumericMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string g1 = ToUtf8(m.group(1, status));
  std::string g2 = ToUtf8(m.group(2, status));

  std::string alpha, numeric;
  bool alphaFirst;
  if (std::isalpha(static_cast<unsigned char>(g1[0]))) {
    alpha = g1;
    numeric = g2;
    alphaFirst = true;
  } else {
    numeric = g1;
    alpha = g2;
    alphaFirst = false;
  }

  bool allUpper = !alpha.empty();
  for (char c : alpha) {
    if (!std::isupper(static_cast<unsigned char>(c))) { allUpper = false; break; }
  }
  if (allUpper && alpha.size() > 1) {
    std::string spaced;
    for (size_t i = 0; i < alpha.size(); ++i) {
      if (i > 0) spaced += ' ';
      spaced += alpha[i];
    }
    alpha = spaced;
  } else if (alpha.size() == 1) {
    alpha[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(alpha[0])));
  }

  std::string out = alphaFirst ? (alpha + " " + numeric) : (numeric + " " + alpha);
  return FromUtf8(out);
}

icu::UnicodeString EnglishUtils::ExpandDecimalPointMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString text = m.group(1, status);
  int32_t dot = text.indexOf(u'.');
  if (dot < 0) return text;

  icu::UnicodeString whole = icu::UnicodeString(text, 0, dot);
  icu::UnicodeString dec = icu::UnicodeString(text, dot + 1);

  bool wholeNonEmpty = !whole.isEmpty();
  const std::string wholeNum = wholeNonEmpty ? py::IntDigits(whole) : "0";

  if (wholeNonEmpty && wholeNum != "0") {

    int32_t end = dec.length();
    while (end > 0 && dec[end - 1] == u'0') --end;
    dec = (end > 0) ? icu::UnicodeString(dec, 0, end) : icu::UnicodeString(u"0");
  }

  icu::UnicodeString decWords;
  for (int32_t i = 0; i < dec.length(); ++i) {
    if (i > 0) decWords += u" ";
    UChar32 c = dec.char32At(i);
    if (c >= u'0' && c <= u'9') decWords += FromUtf8(kDigitWords[c - u'0']);
  }

  if (wholeNonEmpty) {
    icu::UnicodeString wholeWord = RawEnglishCardinal(wholeNum);
    return wholeWord + u" point " + decWords;
  }
  return u" point " + decWords;
}

icu::UnicodeString EnglishUtils::ExpandNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString s = m.group(status);

  if (s.length() > 1 && s[0] == u'0') {
    icu::UnicodeString out;
    for (int32_t i = 0; i < s.length(); ++i) {
      if (i > 0) out += u" ";
      out += FromUtf8(kDigitWords[s[i] - u'0']);
    }
    return out;
  }

  const std::string digits = py::IntDigits(s);
  if (digits.size() > 4) return AndStrippedCommaKept(digits);
  const int64_t num = std::stoll(digits);

  if (num > 1000 && num < 3000) {
    if (num == 2000) return u"two thousand";
    if (num > 2000 && num < 2010) {
      return icu::UnicodeString(u"two thousand ") +
             StripHyphens(FromUtf8(SpelloutCardinal(num % 100, "en")));
    }
    if (num % 100 == 0) {
      return FromUtf8(SpelloutCardinal(num / 100, "en")) + u" hundred";
    }
    int64_t high = num / 100, low = num % 100;
    icu::UnicodeString highWord = FromUtf8(SpelloutCardinal(high, "en"));
    if (low == 0) return highWord + u" hundred";
    icu::UnicodeString lowWord = low < 10
        ? icu::UnicodeString(u"oh ") + FromUtf8(SpelloutCardinal(low, "en"))
        : StripHyphens(FromUtf8(SpelloutCardinal(low, "en")));
    return highWord + u" " + lowWord;
  }

  return AndStrippedCommaKept(digits);
}

std::string EnglishUtils::ExpandNumberPlain(const std::string& num_str) const {
  icu::UnicodeString t = FromUtf8(num_str);
  t = number_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) { return ExpandNumberMatch(m); });
  static const IcuRegex andSpace(u" and ");
  t = andSpace.ReplaceAll(t, u" ");
  return ToUtf8(t);
}

std::string EnglishUtils::ExpandLargeCommaNumbers(const std::string& text) const {
  const icu::UnicodeString original = FromUtf8(text);
  static const icu::UnicodeString kCurrencySymbols = u"$£€¥₹";
  icu::UnicodeString result = large_comma_re_.ReplaceAllFn(
      original, [this, &original](icu::RegexMatcher& m) -> icu::UnicodeString {
        UErrorCode status = U_ZERO_ERROR;
        int32_t pos = m.start(status);
        if (pos > 0 && kCurrencySymbols.indexOf(original[pos - 1]) >= 0) {
          return m.group(status);
        }
        icu::UnicodeString g1 = m.group(1, status);
        icu::UnicodeString digitsOnly;
        for (int32_t i = 0; i < g1.length(); ++i) {
          if (g1[i] != u',') digitsOnly.append(g1[i]);
        }
        return FromUtf8(ExpandLargeNumber(py::IntDigits(digitsOnly)));
      });
  return ToUtf8(result);
}

std::string EnglishUtils::ExpandNumberRawAndKept(const std::string& digits) const {
  return ToUtf8(StripHyphens(RawEnglishCardinal(digits)));
}

std::string EnglishUtils::ExpandNumberRawAndKept(int64_t n) const {
  return ExpandNumberRawAndKept(std::to_string(n));
}

std::string EnglishUtils::ExpandLargeNumber(int64_t n) const { return ExpandLargeNumber(std::to_string(n)); }

std::string EnglishUtils::ExpandLargeNumber(const std::string& digits) const {

  icu::UnicodeString sPlain = StripHyphens(RawEnglishCardinal(digits));
  const size_t len = digits.size();
  const int unitsGroup = std::stoi(digits.substr(len > 3 ? len - 3 : 0));

  if (len >= 8) {
    static const IcuRegex millionComma(u"(million), ");
    icu::UnicodeString s = millionComma.ReplaceAll(sPlain, u"$1 ");
    static const IcuRegex thousandHundredAnd = py::CompileRegex(u"(thousand, \\w+ hundred) and ");
    s = thousandHundredAnd.ReplaceAll(s, u"$1 ");
    return ToUtf8(s);
  }
  if (unitsGroup == 0 && len >= 7) {
    static const IcuRegex millionComma(u"(million), ");
    return ToUtf8(millionComma.ReplaceAll(sPlain, u"$1 "));
  }
  static const IcuRegex hundredAnd(u"hundred and ");
  return ToUtf8(hundredAnd.ReplaceAll(sPlain, u"hundred "));
}

}

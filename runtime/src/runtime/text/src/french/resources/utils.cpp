#include "normaliser/french/resources/Utils.h"

#include <array>
#include <string_view>

#include "normaliser/base/PyUnicode.h"

namespace normaliser::french {

namespace {

constexpr std::array<const char*, 10> kOnes = {
    "", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
};
constexpr std::array<const char*, 10> kTeens = {
    "dix", "onze", "douze", "treize", "quatorze", "quinze",
    "seize", "dix-sept", "dix-huit", "dix-neuf",
};
constexpr std::array<const char*, 7> kTens = {
    "", "dix", "vingt", "trente", "quarante", "cinquante", "soixante",
};

std::string FrenchUnderHundred(int64_t n) {
  if (n <= 9) return kOnes[static_cast<size_t>(n)];
  if (n <= 19) return kTeens[static_cast<size_t>(n - 10)];
  if (n == 20) return "vingt";
  if (n == 21) return "vingt-et-un";
  if (n >= 22 && n <= 29) return std::string("vingt-") + kOnes[static_cast<size_t>(n - 20)];
  if (n >= 30 && n <= 60) {
    int64_t t = n / 10, r = n % 10;
    if (r == 0) return kTens[static_cast<size_t>(t)];
    if (r == 1) return std::string(kTens[static_cast<size_t>(t)]) + "-et-un";
    return std::string(kTens[static_cast<size_t>(t)]) + "-" + kOnes[static_cast<size_t>(r)];
  }
  if (n == 61) return "soixante-et-un";
  if (n >= 62 && n <= 69) return std::string("soixante-") + kOnes[static_cast<size_t>(n - 60)];
  if (n == 70) return "soixante-dix";

  if (n == 71) return "soixante-et-onze";
  if (n >= 72 && n <= 79) return std::string("soixante-") + kTeens[static_cast<size_t>(n - 70)];

  if (n == 80) return "quatre-vingts";
  if (n >= 81 && n <= 89) return std::string("quatre-vingt-") + kOnes[static_cast<size_t>(n - 80)];

  return std::string("quatre-vingt-") + kTeens[static_cast<size_t>(n - 90)];
}

bool EndsWith(const std::string& s, std::string_view suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

void SuppressFinalPlural(std::string& s) {
  if (EndsWith(s, "vingts") || EndsWith(s, " cents")) s.pop_back();
}

void AppendBelowBillion(int64_t n, std::string& parts) {
  auto append = [&](const std::string& p) {
    if (!parts.empty()) parts += " ";
    parts += p;
  };
  if (n >= 1'000'000) {
    int64_t m = n / 1'000'000;
    n %= 1'000'000;
    if (m == 1) {
      append("un million");
    } else {
      std::string w = FrenchNumberToWords(m);
      SuppressFinalPlural(w);
      append(w + " millions");
    }
  }

  if (n >= 1000) {
    int64_t t = n / 1000;
    n %= 1000;
    if (t == 1) {
      append("mille");
    } else {
      std::string w = FrenchNumberToWords(t);
      SuppressFinalPlural(w);
      append(w + " mille");
    }
  }
  if (n >= 100) {
    int64_t h = n / 100;
    n %= 100;
    if (h == 1) {
      append("cent");
    } else {
      std::string hWord = kOnes[static_cast<size_t>(h)];
      if (n > 0) {
        append(hWord + " cent");
      } else {
        append(hWord + " cents");
      }
    }
  }
  if (n > 0) append(FrenchUnderHundred(n));
}

int64_t SmallDigitsValue(std::string_view d) {
  int64_t v = 0;
  for (char c : d) v = v * 10 + (c - '0');
  return v;
}

std::string OrdinalFromCardinal(std::string card) {

  SuppressFinalPlural(card);
  if (EndsWith(card, "cinq")) {
    card += "u";
  } else if (EndsWith(card, "neuf")) {
    card.back() = 'v';
  } else if (!card.empty() && card.back() == 'e') {
    card.pop_back();
  }
  return card + "ième";
}

}

std::string FrenchNumberToWords(int64_t n) {
  if (n == 0) return "zéro";
  if (n < 0) return "moins " + FrenchNumberToWords(-n);

  std::string parts;
  if (n >= 1'000'000'000) {
    int64_t b = n / 1'000'000'000;
    n %= 1'000'000'000;
    if (b == 1) {
      parts = "un milliard";
    } else {
      parts = FrenchNumberToWords(b);
      SuppressFinalPlural(parts);
      parts += " milliards";
    }
  }
  AppendBelowBillion(n, parts);
  return parts;
}

std::string FrenchNumberToWordsDigits(const std::string& digits) {

  if (digits.size() <= 18) return FrenchNumberToWords(SmallDigitsValue(digits));

  const size_t levels = (digits.size() - 18 + 8) / 9;
  const size_t head = digits.size() - 9 * levels;
  std::string out = FrenchNumberToWords(SmallDigitsValue(std::string_view(digits).substr(0, head)));
  for (size_t i = 0; i < levels; ++i) {
    SuppressFinalPlural(out);
    out += " milliards";
    AppendBelowBillion(SmallDigitsValue(std::string_view(digits).substr(head + 9 * i, 9)), out);
  }
  return out;
}

std::string FrenchOrdinal(int64_t n, bool feminine) {
  if (n == 1) return feminine ? "première" : "premier";
  return OrdinalFromCardinal(FrenchNumberToWords(n));
}

std::string FrenchOrdinalDigits(const std::string& digits, bool feminine) {
  if (digits == "1") return feminine ? "première" : "premier";
  return OrdinalFromCardinal(FrenchNumberToWordsDigits(digits));
}

FrenchUtils::FrenchUtils()

    : space_number_re_(py::CompileRegex(u"(?<!\\d)([1-9][0-9]{0,2}(?:[\\u00A0 ][0-9]{3})+)(?!\\d)")),
      french_decimal_re_(py::CompileRegex(u"([0-9]+),([0-9]+)")),
      masc_ord_re_(py::CompileRegex(u"\\b1er\\b")),
      fem_ord_re_(py::CompileRegex(u"\\b1re\\b")) {

  ordinal_re_ = py::CompileRegex(u"\\b([0-9]+)(?:ème|e)\\b");
}

std::string FrenchUtils::ConvertNumberToOrdinal(const std::string& number) const {
  return FrenchNumberToWordsDigits(py::IntDigits(FromUtf8(number)));
}

icu::UnicodeString FrenchUtils::ExpandNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(status);
  return FromUtf8(FrenchNumberToWordsDigits(py::IntDigits(whole)));
}

static std::string FrenchFractionWords(const icu::UnicodeString& digits) {
  std::string out;
  int32_t i = 0;
  while (i < digits.length() && digits.charAt(i) == u'0') {
    out += out.empty() ? "zéro" : " zéro";
    ++i;
  }
  if (i < digits.length()) out += (out.empty() ? "" : " ") + FrenchNumberToWordsDigits(py::IntDigits(icu::UnicodeString(digits, i)));
  return out;
}

icu::UnicodeString FrenchUtils::ExpandDecimalPointMatch(icu::RegexMatcher& m) const {

  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(1, status);
  int32_t dot = whole.indexOf(u'.');
  icu::UnicodeString intPart(whole, 0, dot);
  icu::UnicodeString decPart(whole, dot + 1);
  std::string intWords = FrenchNumberToWordsDigits(py::IntDigits(intPart));
  std::string decWords = FrenchFractionWords(decPart);
  return FromUtf8(intWords + " virgule " + decWords);
}

icu::UnicodeString FrenchUtils::ExpandFrenchDecimalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString intPart = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString decPart = m.group(2, s2);
  std::string intWords = FrenchNumberToWordsDigits(py::IntDigits(intPart));
  std::string decWords = FrenchFractionWords(decPart);
  return FromUtf8(intWords + " virgule " + decWords);
}

std::string FrenchUtils::ExpandDecimal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = french_decimal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandFrenchDecimalMatch(m); });
  t = decimal_number_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandDecimalPointMatch(m); });
  return ToUtf8(t);
}

icu::UnicodeString FrenchUtils::ExpandOrdinalGeneralMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  return FromUtf8(FrenchOrdinalDigits(py::IntDigits(m.group(1, status))));
}

std::string FrenchUtils::ExpandOrdinal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = masc_ord_re_.ReplaceAll(t, u"premier");
  t = fem_ord_re_.ReplaceAll(t, u"première");
  t = ordinal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandOrdinalGeneralMatch(m); });
  return ToUtf8(t);
}

std::string FrenchUtils::RemoveCommas(const std::string& text) const {

  icu::UnicodeString t = FromUtf8(text);
  t = space_number_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString whole = m.group(status);
    icu::UnicodeString out;
    for (int32_t i = 0; i < whole.length(); ++i) {
      UChar32 c = whole.char32At(i);
      if (c != u' ' && c != 0x00A0) out.append(c);
    }
    return out;
  });
  return ToUtf8(t);
}

}

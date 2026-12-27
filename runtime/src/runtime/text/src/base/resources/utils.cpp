#include "normaliser/base/resources/Utils.h"

#include "normaliser/base/PyUnicode.h"

#include <array>
#include <utility>
#include <vector>

#include "normaliser/base/resources/NumberWords.h"
#include "normaliser/base/resources/IcuNumber.h"

namespace normaliser {

namespace {

constexpr std::array<std::pair<const char*, int>, 13> kRomanTable = {{
    {"M", 1000}, {"CM", 900}, {"D", 500}, {"CD", 400}, {"C", 100},
    {"XC", 90},  {"L", 50},   {"XL", 40}, {"X", 10},   {"IX", 9},
    {"V", 5},    {"IV", 4},   {"I", 1},
}};

}

Utils::Utils()
    : comma_number_re_(u"([0-9][0-9\\,]+[0-9])"),
      decimal_number_re_(u"([0-9]+\\.[0-9]+)"),
      range_number_re_(u"([0-9]+\\-[0-9]+)"),
      ordinal_re_(u"[0-9]+(st|nd|rd|th)"),
      number_re_(u"[0-9]+"),
      roman_re_(u"(?=[MDCLXVI])M*(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})"),

      matching_brackets_re_(u" ?\\((.*?)\\)", py::kRegexFlags),
      alpha_numeric_re_(u"([A-Za-z]+)([0-9]+)"),
      numeric_alpha_re_(u"([0-9]+)([A-Za-z]+)") {}

std::string Utils::ConvertRomanToNumber(const std::string& s) const {

  std::string upper;
  py::Upper(icu::UnicodeString::fromUTF8(s)).toUTF8String(upper);

  long long total = 0;
  std::string_view remaining(upper);
  for (const auto& [fragment, value] : kRomanTable) {
    size_t flen = std::string_view(fragment).size();
    while (remaining.size() >= flen && remaining.substr(0, flen) == fragment) {
      total += value;
      remaining = remaining.substr(flen);
    }
  }
  return ExpandNumber(std::to_string(total));
}

icu::UnicodeString Utils::ExpandOrdinalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(status);

  static const IcuRegex leadingDigits = py::CompileRegex(u"^(\\d+)");
  UErrorCode ms = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(
      const_cast<icu::RegexPattern&>(leadingDigits.Pattern()).matcher(whole, ms));
  std::string digits = "0";
  if (U_SUCCESS(ms) && matcher->find(ms)) {
    UErrorCode gs = U_ZERO_ERROR;
    digits = py::IntDigits(matcher->group(1, gs));
  }

  return FromUtf8(number_words::EnglishOrdinal(digits));
}

icu::UnicodeString Utils::ExpandAlphaNumericMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString alpha = m.group(1, status);
  icu::UnicodeString numeric = m.group(2, status);
  icu::UnicodeString out = alpha;
  out += u" ";
  out += numeric;
  return out;
}

std::string Utils::ExpandNumber(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = number_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandNumberMatch(m); });
  return ToUtf8(t);
}

std::string Utils::ExpandDecimal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = decimal_number_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandDecimalPointMatch(m); });
  return ToUtf8(t);
}

std::string Utils::ExpandAlphaNumeric(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = alpha_numeric_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandAlphaNumericMatch(m); });
  t = numeric_alpha_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandAlphaNumericMatch(m); });
  return ToUtf8(t);
}

std::string Utils::ExpandOrdinal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = ordinal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandOrdinalMatch(m); });
  return ToUtf8(t);
}

std::string Utils::RemoveCommas(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = comma_number_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString g1 = m.group(1, status);
    icu::UnicodeString out;
    for (int32_t i = 0; i < g1.length(); ++i) {
      if (g1[i] != u',') out.append(g1[i]);
    }
    return out;
  });
  return ToUtf8(t);
}

icu::UnicodeString Utils::JoinSpacedThousands(const icu::UnicodeString& text) {
  static const IcuRegex grouped = py::CompileRegex(
      u"(?<![\\d.,+/])(?<!\\d )(?:[1-9][0-9]?(?: [0-9]{3})+|[1-9][0-9]{2} 000)(?![0-9])(?! [0-9])");

  static const IcuRegex phone = py::CompileRegex(
      u"(?:tel[ée]fono|telefone|telefon(?:nummer)?|tel|tlf|tfno|m[óo]vil|telem[óo]vel|celular|fax|handy"
      u"|mobil(?:nummer)?|rufnummer|hotline|whatsapp|ll[áa]me(?:nos)?|llama|llamar|marque|ligue|ligar)\\.?:?"
      u"\\s+(?:(?:al|el|o|a|no|ao|para|n[º°o]\\.?|nr\\.?)\\s+)?$",
      py::kIgnoreCase);
  return grouped.ReplaceAllFn(text, [&text](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString digits = m.group(status);
    const int32_t start = m.start(status), from = start > 40 ? start - 40 : 0;
    if (!phone.FindAll(icu::UnicodeString(text, from, start - from)).empty()) return digits.findAndReplace(u" ", u", ");
    return digits.findAndReplace(u" ", u"");
  });
}

icu::UnicodeString Utils::BracketsToCommaMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString inside = m.group(1, status);
  inside = py::Strip(inside);
  if (inside.isEmpty()) return icu::UnicodeString();
  icu::UnicodeString out = u", ";
  out += inside;
  out += u",";
  return out;
}

std::string Utils::BracketsToComma(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = matching_brackets_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return BracketsToCommaMatch(m); });
  static const IcuRegex collapseCommaSpace = py::CompileRegex(u",\\s*,");
  t = collapseCommaSpace.ReplaceAll(t, u",");
  return ToUtf8(t);
}

}

#include "normaliser/german/resources/Utils.h"

#include <array>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::german {

namespace {

int64_t PyInt64(const icu::UnicodeString& s) { return std::stoll(py::IntDigits(s)); }

constexpr size_t kFastPathDigits = 18;

constexpr size_t kMaxSpelledDigits = 27;

int64_t ParseFast(std::string_view digits) {
  int64_t v = 0;
  for (char c : digits) v = v * 10 + (c - '0');
  return v;
}

}

std::string GermanCardinal(int64_t n) {
  if (n < 0) return "minus " + GermanCardinal(-n);
  return number_words::GermanCardinal(std::to_string(n));
}

std::string GermanOrdinal(int64_t n) { return GermanOrdinalDigits(std::to_string(n)); }

std::string GermanCardinalDigits(const std::string& digits) {
  if (digits.size() <= kMaxSpelledDigits) return number_words::GermanCardinal(digits);
  std::string out;
  for (char digit : digits) {
    if (!out.empty()) out += ' ';
    out += number_words::GermanCardinal(std::string_view(&digit, 1));
  }
  return out;
}

std::string GermanOrdinalDigits(const std::string& digits) { return number_words::GermanOrdinal(digits); }

namespace {

const std::array<const char*, 10>& HrOnes() {
  static const std::array<const char*, 10> a = {
      "", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"};
  return a;
}
const std::array<const char*, 10>& HrTeens() {
  static const std::array<const char*, 10> a = {
      "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn",
      "sechzehn", "siebzehn", "achtzehn", "neunzehn"};
  return a;
}
const std::array<const char*, 10>& HrTens() {
  static const std::array<const char*, 10> a = {
      "", "", "zwanzig", "dreißig", "vierzig", "fünfzig",
      "sechzig", "siebzig", "achtzig", "neunzig"};
  return a;
}

}

std::string GermanHandRolledCardinal(int64_t n) {
  if (n == 0) return "null";
  if (n < 0) return "minus " + GermanHandRolledCardinal(-n);

  if (n >= 1 && n <= 9) return HrOnes()[static_cast<size_t>(n)];
  if (n >= 10 && n <= 19) return HrTeens()[static_cast<size_t>(n - 10)];
  if (n >= 20 && n <= 99) {
    if (n % 10 == 0) return HrTens()[static_cast<size_t>(n / 10)];
    return std::string(HrOnes()[static_cast<size_t>(n % 10)]) + "und" +
           HrTens()[static_cast<size_t>(n / 10)];
  }
  if (n >= 100 && n <= 999) {
    int64_t h = n / 100, r = n % 100;
    std::string prefix = (h == 1 ? std::string("ein") : std::string(HrOnes()[static_cast<size_t>(h)])) + "hundert";
    return prefix + (r ? GermanHandRolledCardinal(r) : std::string());
  }
  if (n >= 1000 && n <= 999999) {
    int64_t t = n / 1000, r = n % 1000;
    std::string prefix = (t == 1 ? std::string("ein") : GermanHandRolledCardinal(t)) + "tausend";
    if (r == 1) return prefix + "eins";
    return prefix + (r ? GermanHandRolledCardinal(r) : std::string());
  }
  if (n >= 1000000 && n <= 999999999) {
    int64_t mpart = n / 1000000, r = n % 1000000;
    std::string prefix = (mpart == 1) ? "eine Million" : (GermanHandRolledCardinal(mpart) + " Millionen");
    if (r == 1) return prefix + " eins";
    return prefix + (r ? (" " + GermanHandRolledCardinal(r)) : std::string());
  }
  int64_t b = n / 1000000000, r = n % 1000000000;
  std::string prefix = (b == 1) ? "eine Milliarde" : (GermanHandRolledCardinal(b) + " Milliarden");
  if (r == 1) return prefix + " eins";
  return prefix + (r ? (" " + GermanHandRolledCardinal(r)) : std::string());
}

std::string GermanHandRolledOrdinal(int64_t n) {
  switch (n) {
    case 1: return "erste";
    case 2: return "zweite";
    case 3: return "dritte";
    case 7: return "siebte";
    case 8: return "achte";
    default: break;
  }
  if (n < 20) return GermanHandRolledCardinal(n) + "te";
  return GermanHandRolledCardinal(n) + "ste";
}

namespace {

icu::UnicodeString TextBefore(icu::RegexMatcher& m) {
  UErrorCode status = U_ZERO_ERROR;
  const int32_t start = m.start(status), from = start > 60 ? start - 60 : 0;
  return icu::UnicodeString(m.input(), from, start - from);
}

}

bool GermanOrdinalTakesN(icu::RegexMatcher& m) {
  static const IcuRegex before = py::CompileRegex(
      u"(?:^|[^a-zA-ZäöüÄÖÜß])(?:am|vom|zum|zur|beim|im|dem|den|des|einem|einen|eines|einer|"
      u"(?:in|an|auf|aus|bei|mit|nach|seit|von|zu|vor|während|unter|über|hinter|neben|wegen) der)\\s+"
      u"(?:(?:Montag|Dienstag|Mittwoch|Donnerstag|Freitag|Samstag|Sonnabend|Sonntag),?\\s+)?"
      u"(?:(?:[0-9]{1,3}\\.|[a-zäöüß]+ten)\\s*(?:und|oder|bis|[-–/])\\s*)?$",
      py::kIgnoreCase);
  if (!before.FindAll(TextBefore(m)).empty()) return true;

  static const IcuRegex bis = py::CompileRegex(u"(?:^|[^a-zA-ZäöüÄÖÜß])[Bb]is\\s+$"), date = py::CompileRegex(
      u"^[0-9]{1,2}(?:\\.? ?(?:Jan|Feb|Mär|Apr|Mai|Jun|Jul|Aug|Sep|Okt|Nov|Dez)|\\.[0-9]{1,2}\\.)");
  UErrorCode status = U_ZERO_ERROR;
  return !date.FindAll(icu::UnicodeString(m.input(), m.start(status), 12)).empty() && !bis.FindAll(TextBefore(m)).empty();
}

GermanUtils::GermanUtils()
    : ordinal_dative_re_(py::CompileRegex(u"(?<=am )([0-9]+)\\.(?=\\s|$)")),
      ordinal_end_re_(py::CompileRegex(u"(?<!\\d)(?<! zu )(?<! bis )([12]?[0-9]|3[01])\\.$")),
      german_decimal_re_(py::CompileRegex(u"([0-9]+),([0-9]+)")) {

  ordinal_re_ = py::CompileRegex(u"([0-9]+)\\.(?=\\s)");

  comma_number_re_ = py::CompileRegex(u"(?<!\\d)([1-9][0-9]{0,2}(?:\\.[0-9]{3})+)(?!\\d)");
}

std::string GermanUtils::ConvertNumberToOrdinal(const std::string& number) const {
  return GermanHandRolledOrdinal(PyInt64(FromUtf8(number)));
}

icu::UnicodeString GermanUtils::ExpandOrdinalDativeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string n = py::IntDigits(m.group(1, status));
  return FromUtf8(GermanOrdinalDigits(n) + "n");
}

icu::UnicodeString GermanUtils::ExpandOrdinalGermanMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string n = py::IntDigits(m.group(1, status));
  return FromUtf8(GermanOrdinalDigits(n) + (GermanOrdinalTakesN(m) ? "n" : ""));
}

static std::string GermanFractionDigits(const icu::UnicodeString& digits) {
  static const char* const kDigits[] = {"null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"};
  std::string out;
  for (int32_t i = 0; i < digits.length(); ++i) {
    const UChar c = digits.charAt(i);
    if (c < u'0' || c > u'9') continue;
    out += (out.empty() ? "" : " ") + std::string(kDigits[c - u'0']);
  }
  return out;
}

icu::UnicodeString GermanUtils::ExpandGermanDecimalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  std::string intVal = py::IntDigits(m.group(1, status));

  std::string intWords = GermanCardinalDigits(intVal);
  UErrorCode s2 = U_ZERO_ERROR;
  std::string decWords = GermanFractionDigits(m.group(2, s2));
  return FromUtf8(intWords + " Komma " + decWords);
}

icu::UnicodeString GermanUtils::ExpandDecimalPointMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(1, status);
  int32_t dot = whole.indexOf(u'.');
  icu::UnicodeString intPart(whole, 0, dot);
  icu::UnicodeString decPart(whole, dot + 1);
  std::string intWords = GermanCardinalDigits(py::IntDigits(intPart));
  std::string decWords = GermanFractionDigits(decPart);
  return FromUtf8(intWords + " Komma " + decWords);
}

std::string GermanExpandNumberWordDigits(const std::string& digits) {
  if (digits.size() <= kFastPathDigits) return GermanExpandNumberWord(ParseFast(digits));

  return GermanCardinalDigits(digits);
}

std::string GermanExpandNumberWord(int64_t num) {
  if (num == 0) return "null";
  if (num == 1) return "eins";

  if (num >= 1100 && num <= 1999) {
    int64_t high = num / 100, low = num % 100;
    std::string highWord = GermanCardinal(high);
    if (low == 0) return highWord + "hundert";
    std::string lowWord = (low == 1) ? "eins" : GermanCardinal(low);
    return highWord + "hundert" + lowWord;
  }
  return GermanCardinal(num);
}

icu::UnicodeString GermanUtils::ExpandNumberMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(status);
  return FromUtf8(GermanExpandNumberWordDigits(py::IntDigits(whole)));
}

std::string GermanUtils::RemoveCommas(const std::string& text) const {
  icu::UnicodeString t = JoinSpacedThousands(FromUtf8(text));
  t = comma_number_re_.ReplaceAllFn(t, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode status = U_ZERO_ERROR;
    icu::UnicodeString whole = m.group(status);
    icu::UnicodeString out;
    for (int32_t i = 0; i < whole.length(); ++i) {
      if (whole[i] != u'.') out.append(whole[i]);
    }
    return out;
  });
  return ToUtf8(t);
}

std::string GermanUtils::ExpandDecimal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = german_decimal_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandGermanDecimalMatch(m); });
  t = decimal_number_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandDecimalPointMatch(m); });
  return ToUtf8(t);
}

std::string GermanUtils::ExpandOrdinal(const std::string& text) const {
  icu::UnicodeString t = FromUtf8(text);
  t = ordinal_dative_re_.ReplaceAllFn(
      t, [this](icu::RegexMatcher& m) { return ExpandOrdinalDativeMatch(m); });

  static const IcuRegex next_sentence = py::CompileRegex(
      u"^\\s+(?:Ich|Du|Er|Sie|Es|Wir|Ihr|Man|Der|Die|Das|Den|Dem|Ein|Eine|Einen|Dies|Diese|Dieser|Dieses|Und|Oder|Aber|Denn|"
      u"Dann|Da|Dort|Hier|Heute|Morgen|Gestern|Jetzt|Nun|In|Im|An|Am|Auf|Aus|Bei|Beim|Mit|Nach|Seit|Von|Vom|Zu|Zum|Zur|Für|"
      u"Um|Wenn|Weil|Als|Wie|Was|Wer|Wo|Wann|Warum|Ja|Nein|Nicht|Kein|Keine|Auch|Nur|So|Bitte|Mein|Meine|Sein|Seine|Unser|"
      u"Unsere|Danach|Davon|Dabei|Doch)(?![a-zA-ZäöüÄÖÜß])");
  static const IcuRegex article = py::CompileRegex(u"(?:^|[^a-zA-ZäöüÄÖÜß])(?:der|die|das|jeder|jede|jedes)\\s+$", py::kIgnoreCase);
  t = ordinal_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    const bool ends = !next_sentence.FindAll(icu::UnicodeString(m.input(), m.end(status), 16)).empty();
    return ends && !GermanOrdinalTakesN(m) ? m.group(status) : ExpandOrdinalGermanMatch(m);
  });
  t = ordinal_end_re_.ReplaceAllFn(t, [this](icu::RegexMatcher& m) {
    UErrorCode status = U_ZERO_ERROR;
    const bool ordinal = GermanOrdinalTakesN(m) || !article.FindAll(TextBefore(m)).empty();
    return ordinal ? ExpandOrdinalGermanMatch(m) : m.group(status);
  });
  return ToUtf8(t);
}

}

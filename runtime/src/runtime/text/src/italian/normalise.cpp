#include "normaliser/italian/normalise.h"

#include <stdexcept>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::italian {

ItalianNormaliser::ItalianNormaliser() {
  disjunction_word_ = u"o";

  num_lang_ = "it";
  decimal_sep_ = u",";
  thousands_sep_ = u".";
  decimal_word_ = u"virgola";
  range_word_ = u"a";
  minus_word_ = u"meno";
  percent_word_ = u"per cento";
  ampersand_word_ = u"e";
  degree_word_ = u"gradi";

  letter_names_ = {
      {u"A", u"a"},     {u"B", u"bi"},      {u"C", u"ci"},       {u"D", u"di"},
      {u"E", u"e"},     {u"F", u"effe"},    {u"G", u"gi"},       {u"H", u"acca"},
      {u"I", u"i"},     {u"J", u"i lunga"}, {u"K", u"cappa"},    {u"L", u"elle"},
      {u"M", u"emme"},  {u"N", u"enne"},    {u"O", u"o"},        {u"P", u"pi"},
      {u"Q", u"cu"},    {u"R", u"erre"},    {u"S", u"esse"},     {u"T", u"ti"},
      {u"U", u"u"},     {u"V", u"vu"},      {u"W", u"doppia vu"}, {u"X", u"ics"},
      {u"Y", u"i greca"}, {u"Z", u"zeta"},
  };

  keep_marks_ = {u';', u':', u'"'};
  keep_hyphen_ = true;
  lowercase_ = false;
  verbalise_digits_ = true;

  allowed_pattern_ = u"[^À-ɏa-zA-Z0-9\\s.,!?;:'\\\"-]+";

  punct_cleaner_pattern_ = u"([\\.,!\\?—]*)(([^!\\.,\\?—]+[.,]{0,1})+)([\\.,!\\?\"—]*)";

  FinalizeSetup();
}

namespace {

icu::UnicodeString Group(icu::RegexMatcher& m, int32_t g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.group(g, status);
}

bool Matched(icu::RegexMatcher& m, int32_t g) {
  UErrorCode status = U_ZERO_ERROR;
  return m.start(g, status) >= 0;
}

}

icu::UnicodeString ItalianNormaliser::Cardinal(const std::string& n) const {
  try {
    return FromUtf8(number_words::ItalianCardinal(n));
  } catch (const std::exception&) {
    return Digits(FromUtf8(n));
  }
}

icu::UnicodeString ItalianNormaliser::DigitWord(const icu::UnicodeString& d) const {
  try {
    return FromUtf8(number_words::ItalianCardinal(py::IntDigits(d)));
  } catch (const std::exception&) {
    return d;
  }
}

icu::UnicodeString ItalianNormaliser::Ordinal(const std::string& n, bool feminine) const {
  static const char* const kFirst[] = {"primo", "secondo", "terzo", "quarto", "quinto",
                                       "sesto", "settimo", "ottavo", "nono",  "decimo"};
  std::string words;
  try {
    const std::string digits = py::IntDigits(FromUtf8(n));
    if (digits == "0" || digits.size() > 6) return Cardinal(n);
    const int value = std::stoi(digits);
    if (value <= 10) {
      words = kFirst[value - 1];
    } else {
      words = number_words::ItalianCardinal(digits);
      const auto ends = [&words](const std::string& tail) {
        return words.size() >= tail.size() && words.compare(words.size() - tail.size(), tail.size(), tail) == 0;
      };
      if (ends("tré")) words = words.substr(0, words.size() - std::string("tré").size()) + "treesimo";
      else if (ends("sei")) words += "esimo";
      else if (ends("mila")) words = words.substr(0, words.size() - 4) + "millesimo";
      else words = words.substr(0, words.size() - 1) + "esimo";
    }
  } catch (const std::exception&) {
    return Cardinal(n);
  }
  if (feminine) words.back() = 'a';
  return FromUtf8(words);
}

icu::UnicodeString ItalianNormaliser::ExpandNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  const auto whole = [this](const icu::UnicodeString& digits) {
    icu::UnicodeString n = digits;
    n.findAndReplace(thousands_sep_, u"");
    return py::IntDigits(n);
  };

  static const icu::UnicodeString kMonths[] = {u"gennaio", u"febbraio", u"marzo",     u"aprile",
                                               u"maggio",  u"giugno",   u"luglio",    u"agosto",
                                               u"settembre", u"ottobre", u"novembre", u"dicembre"};
  static const IcuRegex date = py::CompileRegex(
      u"(?<![\\d.,/-])(0?[1-9]|[12]\\d|3[01])([/.-])(0?[1-9]|1[0-2])\\2(\\d{4}|\\d{2})(?!\\d|[/.,-]\\d)");
  text = date.ReplaceAllFn(text, [&](icu::RegexMatcher& m) {
    const std::string day = whole(Group(m, 1));
    const icu::UnicodeString& month = kMonths[std::stoi(whole(Group(m, 3))) - 1];
    return (day == "1" ? icu::UnicodeString(u"primo") : Cardinal(day)) + u" " + month + u" " + Cardinal(whole(Group(m, 4)));
  });

  static const IcuRegex money = py::CompileRegex(
      u"(?<![\\d.,])(?:"
      u"(€|US\\$|\\$|£)\\s?(\\d{1,3}(?:\\.\\d{3})+|\\d+)(?:,(\\d{1,2}))?(?!\\d|,\\d)"
      u"|(\\d{1,3}(?:\\.\\d{3})+|\\d+)(?:,(\\d{1,2}))?\\s?(€|\\$|£)"
      u"|(\\d{1,3}(?:\\.\\d{3})+|\\d+)(?:,(\\d{1,2}))?\\s+(euro)\\b)",
      py::kIgnoreCase);
  text = money.ReplaceAllFn(text, [&](icu::RegexMatcher& m) {
    const int32_t a = Matched(m, 2) ? 2 : Matched(m, 4) ? 4 : 7;
    const icu::UnicodeString sign = Group(m, a == 2 ? 1 : a == 4 ? 6 : 9);
    const bool pound = sign == u"£", dollar = !pound && sign.indexOf(u'$') >= 0;
    const std::string units = whole(Group(m, a));
    icu::UnicodeString cents_digits = Matched(m, a + 1) ? Group(m, a + 1) : icu::UnicodeString();
    if (cents_digits.length() == 1) cents_digits += u"0";
    const std::string cents = cents_digits.isEmpty() ? "0" : py::IntDigits(cents_digits);
    icu::UnicodeString out;
    if (units != "0" || cents == "0") {
      if (pound) out = units == "1" ? icu::UnicodeString(u"una sterlina") : Cardinal(units) + u" sterline";
      else if (dollar) out = units == "1" ? icu::UnicodeString(u"un dollaro") : Cardinal(units) + u" dollari";
      else out = (units == "1" ? icu::UnicodeString(u"un") : Cardinal(units)) + u" euro";
    }
    if (cents != "0") {
      if (!out.isEmpty()) out += u" e ";
      if (pound) out += cents == "1" ? icu::UnicodeString(u"un penny") : Cardinal(cents) + u" pence";
      else out += cents == "1" ? icu::UnicodeString(u"un centesimo") : Cardinal(cents) + u" centesimi";
    }
    return out;
  });

  const auto clock = [this, &whole](const icu::UnicodeString& h, const icu::UnicodeString& m) {
    const std::string hour = whole(h), minutes = whole(m);
    icu::UnicodeString out = hour == "1" ? icu::UnicodeString(u"una") : Cardinal(hour);
    if (minutes != "0") out += u" e " + Cardinal(minutes);
    return out;
  };
  static const IcuRegex colon = py::CompileRegex(u"(?<![\\d:.,])([01]?\\d|2[0-4]):([0-5]\\d)(?!\\d|:\\d)");
  text = colon.ReplaceAllFn(text, [&](icu::RegexMatcher& m) { return clock(Group(m, 1), Group(m, 2)); });
  static const IcuRegex dot = py::CompileRegex(
      u"(?<!\\w)((?:alle|dalle|delle|nelle|sulle|le|ore)\\s+)([01]?\\d|2[0-4])\\.([0-5]\\d)(?!\\d|[.,]\\d)", py::kIgnoreCase);
  text = dot.ReplaceAllFn(text, [&](icu::RegexMatcher& m) { return Group(m, 1) + clock(Group(m, 2), Group(m, 3)); });

  static const IcuRegex ac = py::CompileRegex(u"\\b([ad])\\.\\s?C\\.?(?!\\w)");
  text = ac.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    return Group(m, 1) == u"a" ? icu::UnicodeString(u"avanti Cristo") : icu::UnicodeString(u"dopo Cristo");
  });

  static const IcuRegex celsius = py::CompileRegex(u"(\\d)\\s?°\\s?([CF])\\b(?!['’])");
  text = celsius.ReplaceAllFn(text, [](icu::RegexMatcher& m) {
    return Group(m, 1) + (Group(m, 2) == u"C" ? icu::UnicodeString(u" gradi Celsius") : icu::UnicodeString(u" gradi Fahrenheit"));
  });

  static const IcuRegex degreeOrdinal = py::CompileRegex(
      u"(?:(?<=\\b(?:il|lo|la|al|allo|alla|del|dello|della|nel|nello|nella|dal|dallo|dalla|sul|sullo|sulla|un|uno|una)\\s)"
      u"|(?<=\\b[lL]['’])|(?<=\\b(?:all|dell|nell|dall|sull|un)['’]))"
      u"(\\d{1,6})°(?!\\s?[CF]\\b)",
      py::kIgnoreCase);
  text = degreeOrdinal.ReplaceAllFn(text, [&](icu::RegexMatcher& m) {
    const icu::UnicodeString n = Group(m, 1);
    UErrorCode st = U_ZERO_ERROR;
    const int32_t end = m.end(st);
    static const IcuRegex femNext = py::CompileRegex(u"^\\s+\\w*a\\b");
    const int32_t start = m.start(st);
    const icu::UnicodeString before(text, start >= 6 ? start - 6 : 0, start >= 6 ? 6 : start);
    static const IcuRegex femArticle = py::CompileRegex(u"\\b(?:la|alla|della|nella|dalla|sulla|una)\\s$", py::kIgnoreCase);
    static const IcuRegex elided = py::CompileRegex(u"\\b(?:[lL]|all|dell|nell|dall|sull|un)['’]$");
    const bool feminine = !femArticle.FindAll(before).empty() ||
                          (!elided.FindAll(before).empty() && !femNext.FindAll(icu::UnicodeString(text, end)).empty());
    return Ordinal(py::IntDigits(n), feminine);
  });

  static const IcuRegex roman = py::CompileRegex(u"(?<![\\w'’-])([MDCLXVI]{2,})(?![\\w'’-])");
  text = roman.ReplaceAllFn(text, [&](icu::RegexMatcher& m) -> icu::UnicodeString {
    const icu::UnicodeString tok = Group(m, 1);
    if (!IsRomanNumeral(tok) || tok == u"XL") return tok;
    static const std::pair<const char16_t*, int> kVal[] = {{u"M", 1000}, {u"CM", 900}, {u"D", 500}, {u"CD", 400}, {u"C", 100},
        {u"XC", 90}, {u"L", 50}, {u"XL", 40}, {u"X", 10}, {u"IX", 9}, {u"V", 5}, {u"IV", 4}, {u"I", 1}};
    int value = 0;
    for (int32_t i = 0; i < tok.length();) {
      for (const auto& [sym, v] : kVal) {
        const icu::UnicodeString s(sym);
        if (tok.compare(i, s.length(), s) == 0) { value += v; i += s.length(); break; }
      }
    }
    UErrorCode st = U_ZERO_ERROR;
    const int32_t start = m.start(st);
    const icu::UnicodeString before(text, start >= 30 ? start - 30 : 0, start >= 30 ? 30 : start);
    static const IcuRegex femBefore = py::CompileRegex(
        u"(?:\\b(?:la|regina|principessa|imperatrice|santa|papessa)\\s+(?:\\p{Lu}\\p{Ll}+\\s+)?"
        u"|\\b(?!(?:Andrea|Luca|Nicola|Mattia|Elia|Enea|Battista|Giosuè)\\s)\\p{Lu}\\p{Ll}*a\\s)$");
    return Ordinal(std::to_string(value), !femBefore.FindAll(before).empty());
  });

  static const IcuRegex pointed = py::CompileRegex(u"(?<![\\d.,])(\\d+(?:\\.\\d+)+)(?![\\d.,]*\\d)");
  static const IcuRegex thousands = py::CompileRegex(u"^\\d{1,3}(?:\\.\\d{3})+$");
  text = pointed.ReplaceAllFn(text, [&](icu::RegexMatcher& m) -> icu::UnicodeString {
    const icu::UnicodeString parts = Group(m, 1);
    if (!thousands.FindAll(parts).empty()) return parts;
    icu::UnicodeString out;
    int32_t from = 0;
    while (from <= parts.length()) {
      int32_t dot = parts.indexOf(u'.', from);
      if (dot < 0) dot = parts.length();
      const icu::UnicodeString part(parts, from, dot - from);
      if (from > 0) out += u" punto ";

      out += part.length() > 1 && part.charAt(0) == u'0' ? Digits(part) : Cardinal(py::IntDigits(part));
      from = dot + 1;
    }
    return out;
  });

  static const IcuRegex score = py::CompileRegex(u"(?<![\\d:.,])(\\d+)\\s?:\\s?(\\d+)(?![\\d:])");
  text = score.ReplaceAllFn(text, [&](icu::RegexMatcher& m) {
    return Cardinal(py::IntDigits(Group(m, 1))) + u" a " + Cardinal(py::IntDigits(Group(m, 2)));
  });

  static const IcuRegex decimalRange = py::CompileRegex(u"(?<![\\d.,])(\\d+,\\d+)\\s*[-–]\\s*(\\d+,\\d+)(?![\\d,])");
  text = decimalRange.ReplaceAll(text, u"$1 a $2");

  static const IcuRegex mixed = py::CompileRegex(u"(?<=[A-Z])(?=\\d)|(?<=\\d)(?=[A-Z](?![a-z]))");
  text = mixed.ReplaceAll(text, u" ");

  static const IcuRegex one = py::CompileRegex(
      u"(?<![\\d.,°])\\b1\\s+(?!(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|"
      u"dicembre)\\b)(?=([a-zà-ù]{2,}[oa])\\b)",
      py::kIgnoreCase);
  text = one.ReplaceAllFn(text, [](icu::RegexMatcher& m) -> icu::UnicodeString {
    const icu::UnicodeString noun = Group(m, 1);
    static const IcuRegex masculineA = py::CompileRegex(
        u"^(?:problema|sistema|programma|tema|schema|dramma|clima|diploma|panorama|pianeta|poeta|papa|cinema|"
        u"pigiama|telegramma|diagramma|enigma|dilemma|teorema|sintoma|idioma|stemma|carisma)$");
    static const IcuRegex impure = py::CompileRegex(u"^(?:s[b-df-hj-np-tv-z]|z|gn|ps|pn|x|y)");
    const UChar last = noun.charAt(noun.length() - 1);
    if (last == u'a' && masculineA.FindAll(noun).empty()) {
      static const IcuRegex vowel = py::CompileRegex(u"^[aeiouàèéìòù]");
      return vowel.FindAll(noun).empty() ? icu::UnicodeString(u"una ") : icu::UnicodeString(u"un'");
    }
    return impure.FindAll(noun).empty() ? icu::UnicodeString(u"un ") : icu::UnicodeString(u"uno ");
  });

  static const IcuRegex first = py::CompileRegex(
      u"(?<![\\d.,])0?1[°º]?(?=\\s+(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre"
      u"|novembre|dicembre)\\b)",
      py::kIgnoreCase);
  text = first.ReplaceAll(text, u"primo");

  static const IcuRegex sign_ordinal = py::CompileRegex(u"(?<![\\w.,])(\\d{1,6})([oa])(?=\\s+[^\\W\\d_])");
  text = sign_ordinal.ReplaceAllFn(text, [this, &whole](icu::RegexMatcher& m) {
    return Ordinal(whole(Group(m, 1)), Group(m, 2) == u"a");
  });

  static const IcuRegex leading_zero = py::CompileRegex(
      u"(?<![\\d.,])0\\d+(?!\\d|[.,]\\d|\\s+(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre"
      u"|ottobre|novembre|dicembre)\\b)",
      py::kIgnoreCase);
  text = leading_zero.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return Digits(Group(m, 0)); });

  return LightNormaliser::ExpandNumbers(text);
}

}

namespace normaliser::light {
std::unique_ptr<Normaliser> MakeItalianNormaliser() {
  return std::make_unique<italian::ItalianNormaliser>();
}
}

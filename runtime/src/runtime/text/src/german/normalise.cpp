#include "normaliser/german/normalise.h"

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/Symbols.h"
#include "normaliser/german/resources/Abbreviations.h"

namespace normaliser::german {

GermanNormaliser::GermanNormaliser()
    : serial_number_re_(py::CompileRegex(u"(PLZ|PLZ\\.)\\s+([0-9]{4,5})\\b")),
      double_section_re_(py::CompileRegex(u"§§")),
      section_re_(py::CompileRegex(u"§")),
      disallowed_re_(py::CompileRegex(u"[^a-zA-ZäöüÄÖÜß0-9'\",.?:;!\\s-]+")),
      dashes_re_(py::CompileRegex(u"[\\u2014\\u2013]")),
      whitespace_re_(py::CompileRegex(u"\\s+")) {
  cap_initial_number_ = true;
  hashtag_prefix_ = u"Nummer";
  version_prefix_ = u"Version";
  version_separator_ = u" Punkt ";
  sign_minus_word_ = u"minus";
  sign_ge_word_ = u"größer oder gleich";
  sign_le_word_ = u"kleiner oder gleich";
  dotted_numbers_ = true;
  year_range_word_ = u"bis";

  auto utils = std::make_unique<GermanUtils>();
  german_utils_ = utils.get();
  utils_ = std::move(utils);

  abbreviations_ = &Abbreviations();
  shortenings_ = &Shortenings();

  acronyms_ = AcronymsDict(std::string(NORMALISER_RESOURCES_DIR) + "/base/acronyms.txt",
                            std::string(NORMALISER_RESOURCES_DIR) + "/german/acronyms.txt");

  fractions_ = {
      {u"1/2", u"ein halb"},     {u"1/3", u"ein drittel"},  {u"2/3", u"zwei drittel"},
      {u"1/4", u"ein viertel"},  {u"3/4", u"drei viertel"}, {u"1/5", u"ein fünftel"},
      {u"2/5", u"zwei fünftel"}, {u"1/8", u"ein achtel"},   {u"3/8", u"drei achtel"},
  };

  acronym_no_period_pattern_ = u"(?:[A-ZÄÖÜ]){2,}";

  punct_cleaner_pattern_ =
      u"([\\.,!\\?:;—]*)(([^!\\.,\\?:;—]+[.,]{0,1})+)([\\.,!\\?:;\"—]*)";

  FinalizeSetup();
}

icu::UnicodeString GermanNormaliser::ExpandSerialContextMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString label = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString digits = m.group(2, s2);

  icu::UnicodeString out;
  for (int32_t i = 0; i < digits.length(); ++i) {
    UChar32 c = digits.char32At(i);
    if (c >= u'0' && c <= u'9') {
      if (!out.isEmpty()) out += u" ";
      out += FromUtf8(GermanExpandNumberWord(c - u'0'));
    }
  }
  return label + u" " + out;
}

icu::UnicodeString GermanNormaliser::ExpandSerialContexts(const icu::UnicodeString& text,
                                                            const IcuRegex& contextsRe) const {
  return contextsRe.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandSerialContextMatch(m); });
}

icu::UnicodeString GermanNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = ExpandYearRanges(text);
  text.findAndReplace(u"\n", u" ");
  text = ExpandHashtagNumbers(text);
  text = ExpandVersionNumbers(text);
  text = ExpandSerialContexts(text, serial_number_re_);
  text = FromUtf8(german_utils_->RemoveCommas(ToUtf8(text)));
  text = ExpandFractions(text);
  text = FromUtf8(money_.ExpandCurrency(ToUtf8(text)));
  text = FromUtf8(date_.ExpandDate(ToUtf8(text)));
  text = FromUtf8(book_.ExpandBook(ToUtf8(text)));
  text = ExpandRomanNumerals(text);
  text = FromUtf8(telephone_.ExpandPhone(ToUtf8(text)));
  text = FromUtf8(ranges_.ExpandRanges(ToUtf8(text)));
  text = FromUtf8(unit_.ExpandUnits(ToUtf8(text)));
  text = FromUtf8(electronic_.ExpandUrl(ToUtf8(text)));
  text = FromUtf8(time_.Normalise(ToUtf8(text)));
  text = FromUtf8(german_utils_->ExpandDecimal(ToUtf8(text)));
  text = FromUtf8(german_utils_->ExpandOrdinal(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandAlphaNumeric(ToUtf8(text)));
  text = FromUtf8(date_.ExpandMonth(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandNumber(ToUtf8(text)));
  return text;
}

icu::UnicodeString GermanNormaliser::ExpandSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = symbols::Multiply().ReplaceAll(text, u" mal ");
  text = symbols::Divide().ReplaceAll(text, u" geteilt durch ");
  text = symbols::Equals().ReplaceAll(text, u" gleich ");

  {
    static const IcuRegex variable = py::CompileRegex(u"(?:^|[^\\p{L}])\\p{L}$|[0-9)\\]]$");
    auto compare = [](const icu::UnicodeString& word) {
      return [word](icu::RegexMatcher& m) {
        UErrorCode st = U_ZERO_ERROR;
        const int32_t start = m.start(st);
        icu::UnicodeString before;
        m.input().extractBetween(start >= 20 ? start - 20 : 0, start, before);
        return (!variable.FindAll(before).empty() ? u" ist " : u" ") + word + u" ";
      };
    };
    text = symbols::LessThan().ReplaceAllFn(text, compare(u"kleiner als"));
    text = symbols::GreaterThan().ReplaceAllFn(text, compare(u"größer als"));
  }
  text = symbols::PlusMinus().ReplaceAll(text, u"plus minus ");
  text = symbols::Pi().ReplaceAll(text, u"pi");
  text = symbols::Infinity().ReplaceAll(text, u"unendlich");
  text = symbols::Copyright().ReplaceAll(text, u"Urheberrecht ");
  text = symbols::Trademark().ReplaceAll(text, u"Markenzeichen");
  text = symbols::Registered().ReplaceAll(text, u"eingetragene Marke");

  text.findAndReplace(u"°", u" Grad");

  text = double_section_re_.ReplaceAll(text, u" Paragrafen ");
  text = section_re_.ReplaceAll(text, u" Paragraf ");
  text = FromUtf8(utils_->BracketsToComma(ToUtf8(text)));
  text.findAndReplace(u"+", u" plus ");

  text.findAndReplace(u"/", u" ");
  text.findAndReplace(u"%", u" Prozent ");
  text.findAndReplace(u"&", u" und ");
  text.findAndReplace(u";", u",");
  text.findAndReplace(u":", u",");
  text.findAndReplace(u"  ", u" ");
  text.findAndReplace(u"... ", u"...");
  text.findAndReplace(u"...", u", ");
  return text;
}

icu::UnicodeString GermanNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {
  static const icu::UnicodeString kKeepAccents(u"äöüÄÖÜß");
  icu::UnicodeString text = TransliterateForeignAccents(text_in, kKeepAccents);
  text = disallowed_re_.ReplaceAll(text, u"");
  text = dashes_re_.ReplaceAll(text, u"");
  text = whitespace_re_.ReplaceAll(text, u" ");
  return text;
}

icu::UnicodeString GermanNormaliser::Speller(const icu::UnicodeString& input) const {

  icu::UnicodeString out;
  for (int32_t i = 0; i < input.length(); ++i) {
    if (i > 0) out += u" ";
    UChar32 c = input.char32At(i);
    out += c;
    if (c > 0xFFFF) ++i;
  }
  return out;
}

icu::UnicodeString GermanNormaliser::Dehyphen(const icu::UnicodeString& text) const {

  return text;
}

}

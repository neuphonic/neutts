#include "normaliser/french/normalise.h"

#include <array>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/Symbols.h"
#include "normaliser/french/resources/Abbreviations.h"

namespace normaliser::french {

namespace {

constexpr std::array<const char*, 10> kDigitWordsFr = {
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
};

int RomanToInt(const icu::UnicodeString& s) {
  static const std::array<std::pair<UChar32, int>, 7> table = {{
      {u'I', 1}, {u'V', 5}, {u'X', 10}, {u'L', 50}, {u'C', 100}, {u'D', 500}, {u'M', 1000},
  }};
  icu::UnicodeString upper = py::Upper(s);
  int total = 0, prev = 0;
  for (int32_t i = upper.length() - 1; i >= 0; --i) {
    UChar32 c = upper.char32At(i);
    int v = -1;
    for (const auto& [ch, val] : table) {
      if (ch == c) { v = val; break; }
    }
    if (v < 0) return -1;
    total += (v < prev) ? -v : v;
    prev = std::max(prev, v);
  }
  return total;
}

icu::UnicodeString IntToRoman(int n) {
  static const std::array<std::pair<int, const char*>, 13> table = {{
      {1000, "M"}, {900, "CM"}, {500, "D"}, {400, "CD"}, {100, "C"},
      {90, "XC"}, {50, "L"}, {40, "XL"}, {10, "X"}, {9, "IX"},
      {5, "V"}, {4, "IV"}, {1, "I"},
  }};
  icu::UnicodeString out;
  for (const auto& [v, sym] : table) {
    while (n >= v) {
      out += icu::UnicodeString(sym);
      n -= v;
    }
  }
  return out;
}

}

FrenchNormaliser::FrenchNormaliser()
    : postal_code_re_(py::CompileRegex(u"\\b(code\\s+postal)\\s+(\\d+)\\b", py::kIgnoreCase)),
      credit_card_re_(py::CompileRegex(u"\\b(\\d{4})\\s+(\\d{4})\\s+(\\d{4})\\s+(\\d{4})\\b")),
      roman_ordinal_re_(py::CompileRegex(u"(?<!\\w)([IVXLCDM]{2,})(ᵉ|ère|ème|èmes|er|re|es|e)(?!\\w)")),
      semicolon_colon_re_(py::CompileRegex(u"\\s*[;:]")),
      multi_space_re_(py::CompileRegex(u"  +")),
      dashes_re_(py::CompileRegex(u"[\\u2014\\u2013]")),
      disallowed_re_(py::CompileRegex(
          u"[^a-zA-ZàâæçéèêëîïôœùûüÿÀÂÆÇÉÈÊËÎÏÔŒÙÛÜŸ0-9'\",.?:;!\\s-]+")),
      whitespace_re_(py::CompileRegex(u"\\s+")) {
  skip_nfkc_ = true;
  cap_initial_number_ = true;
  hashtag_prefix_ = u"numéro";
  version_prefix_ = u"version";
  version_separator_ = u" point ";
  sign_minus_word_ = u"moins";
  sign_ge_word_ = u"supérieur ou égal à";
  sign_le_word_ = u"inférieur ou égal à";
  dotted_numbers_ = true;
  year_range_word_ = u"à";

  auto utils = std::make_unique<FrenchUtils>();
  french_utils_ = utils.get();
  utils_ = std::move(utils);

  abbreviations_ = &Abbreviations();
  shortenings_ = &Shortenings();
  multi_abbreviations_ = &MultiAbbreviations();

  acronyms_ = AcronymsDict(std::string(NORMALISER_RESOURCES_DIR) + "/base/acronyms.txt",
                            std::string(NORMALISER_RESOURCES_DIR) + "/french/acronyms.txt");

  fractions_ = {
      {u"1/2", u"un demi"},        {u"1/3", u"un tiers"},        {u"2/3", u"deux tiers"},
      {u"1/4", u"un quart"},       {u"3/4", u"trois quarts"},    {u"1/5", u"un cinquième"},
      {u"2/5", u"deux cinquièmes"}, {u"3/5", u"trois cinquièmes"}, {u"4/5", u"quatre cinquièmes"},
      {u"1/6", u"un sixième"},     {u"1/8", u"un huitième"},     {u"3/8", u"trois huitièmes"},
  };

  punct_cleaner_pattern_ =
      u"([\\.,!\\?\\-:;—]*)(([^!\\.,\\?:;—]+[.,]{0,1})+)([\\.,!\\?:;\"—]*)";

  FinalizeSetup();
}

icu::UnicodeString FrenchNormaliser::DigitsToWordsFr(const icu::UnicodeString& digits) {

  icu::UnicodeString out;
  for (int32_t i = 0; i < digits.length();) {
    UChar32 c = digits.char32At(i);
    if (i > 0) out += u" ";
    out += icu::UnicodeString::fromUTF8(kDigitWordsFr[py::IntDigits(icu::UnicodeString(c))[0] - '0']);
    i += U16_LENGTH(c);
  }
  return out;
}

icu::UnicodeString FrenchNormaliser::ExpandPostalCodeMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString label = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  return label + u" " + DigitsToWordsFr(m.group(2, s2));
}

icu::UnicodeString FrenchNormaliser::ExpandCreditCardMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString out;
  for (int g = 1; g <= 4; ++g) {
    if (g > 1) out += u", ";
    out += DigitsToWordsFr(m.group(g, status));
  }
  return out;
}

icu::UnicodeString FrenchNormaliser::ExpandRomanOrdinalMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString roman = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString suffix = m.group(2, s2);
  UErrorCode s3 = U_ZERO_ERROR;
  icu::UnicodeString whole = m.group(s3);

  icu::UnicodeString romanUpper = py::Upper(roman);

  static const std::set<icu::UnicodeString> denylist = {
      u"CD", u"DVD", u"MIX", u"ML", u"MC", u"MD", u"DI", u"LI", u"DC",
      u"CIV", u"DID", u"DIM", u"MID", u"MIL", u"LID", u"CILL", u"MILL", u"DILL",
  };
  if (denylist.count(romanUpper)) return whole;

  int n = RomanToInt(roman);
  if (n <= 0 || n > 3999 || IntToRoman(n) != romanUpper) return whole;

  bool feminine = (suffix == u"re" || suffix == u"ère");
  return FromUtf8(FrenchOrdinal(n, feminine));
}

icu::UnicodeString FrenchNormaliser::ExpandRomanOrdinals(const icu::UnicodeString& text) const {
  return roman_ordinal_re_.ReplaceAllFn(
      text, [this](icu::RegexMatcher& m) { return ExpandRomanOrdinalMatch(m); });
}

icu::UnicodeString FrenchNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = ExpandYearRanges(text);
  text.findAndReplace(u"\n", u" ");
  text = FromUtf8(date_.ExpandMonth(ToUtf8(text)));
  text = ExpandHashtagNumbers(text);
  text = ExpandVersionNumbers(text);

  static const IcuRegex sepPhone = py::CompileRegex(u"(?<![\\d.\\-])(0[1-9])([.\\-])(\\d{2})\\2(\\d{2})\\2(\\d{2})\\2(\\d{2})(?![\\d]|[.\\-]\\d)");
  text = sepPhone.ReplaceAll(text, u"$1 $3 $4 $5 $6");
  static const IcuRegex barePhone = py::CompileRegex(u"(?<![\\d.,\\-])(0[1-9])(\\d{2})(\\d{2})(\\d{2})(\\d{2})(?![\\d]|[.,]\\d)");
  text = barePhone.ReplaceAll(text, u"$1 $2 $3 $4 $5");
  text = postal_code_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandPostalCodeMatch(m); });
  text = credit_card_re_.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandCreditCardMatch(m); });
  text = FromUtf8(french_utils_->RemoveCommas(ToUtf8(text)));
  text = ExpandFractions(text);
  text = FromUtf8(money_.ExpandCurrency(ToUtf8(text)));
  text = FromUtf8(date_.ExpandDate(ToUtf8(text)));
  text = FromUtf8(book_.ExpandBook(ToUtf8(text)));
  text = ExpandRomanOrdinals(text);
  text = ExpandRomanNumerals(text);
  text = FromUtf8(telephone_.ExpandPhone(ToUtf8(text)));
  text = FromUtf8(ranges_.ExpandRanges(ToUtf8(text)));
  text = FromUtf8(unit_.ExpandUnits(ToUtf8(text)));
  text = FromUtf8(electronic_.ExpandUrl(ToUtf8(text)));
  text = FromUtf8(time_.Normalise(ToUtf8(text)));
  text = FromUtf8(french_utils_->ExpandDecimal(ToUtf8(text)));
  text = FromUtf8(french_utils_->ExpandOrdinal(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandAlphaNumeric(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandNumber(ToUtf8(text)));
  return text;
}

icu::UnicodeString FrenchNormaliser::ExpandSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = symbols::Multiply().ReplaceAll(text, u" fois ");
  text = symbols::Divide().ReplaceAll(text, u" divisé par ");
  text = symbols::Equals().ReplaceAll(text, u" égale ");

  {
    static const IcuRegex variable = py::CompileRegex(u"(?:^|[^\\p{L}])\\p{L}$|[0-9)\\]]$");
    static auto plural_of = [](const icu::UnicodeString& w) { if (w == u"inférieur à") return icu::UnicodeString(u"inférieurs à"); if (w == u"supérieur à") return icu::UnicodeString(u"supérieurs à"); return w; };
    auto compare = [](const icu::UnicodeString& word) {
      return [word](icu::RegexMatcher& m) {
        UErrorCode st = U_ZERO_ERROR;
        const int32_t start = m.start(st);
        icu::UnicodeString before;
        m.input().extractBetween(start >= 20 ? start - 20 : 0, start, before);
        if (!variable.FindAll(before).empty()) return u" est " + word + u" ";

        static const IcuRegex plural = py::CompileRegex(u"\\p{L}[sx]\\s*$");
        return u" " + (plural.FindAll(before).empty() ? word : plural_of(word)) + u" ";
      };
    };
    text = symbols::LessThan().ReplaceAllFn(text, compare(u"inférieur à"));
    text = symbols::GreaterThan().ReplaceAllFn(text, compare(u"supérieur à"));
  }
  text = symbols::PlusMinus().ReplaceAll(text, u"plus ou moins ");
  text = symbols::Pi().ReplaceAll(text, u"pi");
  text = symbols::Infinity().ReplaceAll(text, u"infini");
  text = symbols::Copyright().ReplaceAll(text, u"copyright ");
  text = symbols::Trademark().ReplaceAll(text, u"marque déposée");
  text = symbols::Registered().ReplaceAll(text, u"marque enregistrée");

  text.findAndReplace(u"°", u" degrés");
  text = FromUtf8(utils_->BracketsToComma(ToUtf8(text)));
  text.findAndReplace(u"&", u" et ");
  text.findAndReplace(u"+", u" plus ");
  text.findAndReplace(u"%", u" pour cent ");

  text = semicolon_colon_re_.ReplaceAll(text, u",");
  text = multi_space_re_.ReplaceAll(text, u" ");
  text.findAndReplace(u"... ", u"...");
  text.findAndReplace(u"...", u", ");
  return text;
}

icu::UnicodeString FrenchNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = dashes_re_.ReplaceAll(text_in, u" ");
  static const icu::UnicodeString kKeepAccents(
      u"àâæçéèêëîïôœùûüÿ"
      u"ÀÂÆÇÉÈÊËÎÏÔŒÙÛÜŸ");
  text = TransliterateForeignAccents(text, kKeepAccents);
  text = disallowed_re_.ReplaceAll(text, u"");
  text = whitespace_re_.ReplaceAll(text, u" ");
  return text;
}

icu::UnicodeString FrenchNormaliser::Speller(const icu::UnicodeString& input) const {

  icu::UnicodeString out;
  for (int32_t i = 0; i < input.length(); ++i) {
    if (i > 0) out += u" ";
    UChar32 c = input.char32At(i);
    out += c;
    if (c > 0xFFFF) ++i;
  }
  return out;
}

icu::UnicodeString FrenchNormaliser::Dehyphen(const icu::UnicodeString& text) const {

  return text;
}

icu::UnicodeString FrenchNormaliser::ExpandAbbreviations(const icu::UnicodeString& text) const {
  icu::UnicodeString t = text;
  for (const auto& [re, replacement] : *multi_abbreviations_) t = re.ReplaceAll(t, replacement);
  return normaliser::Normaliser::ExpandAbbreviations(t);
}

}

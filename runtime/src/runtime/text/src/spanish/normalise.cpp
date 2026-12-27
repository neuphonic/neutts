#include "normaliser/spanish/normalise.h"

#include <map>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/Symbols.h"
#include "normaliser/spanish/resources/Abbreviations.h"

namespace normaliser::spanish {

namespace {

const std::map<UChar32, icu::UnicodeString>& LetterNames() {
  static const std::map<UChar32, icu::UnicodeString> m = {
      {u'A', u"a"}, {u'B', u"be"}, {u'C', u"ce"}, {u'D', u"de"}, {u'E', u"e"},
      {u'F', u"efe"}, {u'G', u"ge"}, {u'H', u"hache"}, {u'I', u"i"}, {u'J', u"jota"},
      {u'K', u"ka"}, {u'L', u"ele"}, {u'M', u"eme"}, {u'N', u"ene"}, {u'O', u"o"},
      {u'P', u"pe"}, {u'Q', u"cu"}, {u'R', u"erre"}, {u'S', u"ese"}, {u'T', u"te"},
      {u'U', u"u"}, {u'V', u"uve"}, {u'W', u"doble uve"}, {u'X', u"equis"}, {u'Y', u"ye"},
      {u'Z', u"zeta"}, {u'Ñ', u"eñe"},
  };
  return m;
}

}

SpanishNormaliser::SpanishNormaliser()
    : serial_number_re_(py::CompileRegex(u"(CP|DNI|NIE)\\s+([0-9A-Z\\-]{4,12})\\b")) {
  skip_nfkc_ = true;
  hashtag_prefix_ = u"número";
  version_prefix_ = u"versión";
  version_separator_ = u" punto ";
  sign_minus_word_ = u"menos";
  sign_ge_word_ = u"mayor o igual que";
  sign_le_word_ = u"menor o igual que";
  dotted_numbers_ = true;
  year_range_word_ = u"a";

  auto utils = std::make_unique<SpanishUtils>();
  spanish_utils_ = utils.get();
  utils_ = std::move(utils);

  abbreviations_ = &Abbreviations();
  shortenings_ = &Shortenings();

  acronyms_ = AcronymsDict(std::string(NORMALISER_RESOURCES_DIR) + "/base/acronyms.txt",
                            std::string(NORMALISER_RESOURCES_DIR) + "/spanish/acronyms.txt");

  fractions_ = {
      {u"1/2", u"medio"},       {u"1/3", u"un tercio"},   {u"2/3", u"dos tercios"},
      {u"1/4", u"un cuarto"},   {u"3/4", u"tres cuartos"}, {u"1/5", u"un quinto"},
      {u"2/5", u"dos quintos"}, {u"3/5", u"tres quintos"}, {u"4/5", u"cuatro quintos"},
      {u"1/6", u"un sexto"},    {u"1/8", u"un octavo"},   {u"3/8", u"tres octavos"},
  };

  acronym_no_period_pattern_ = u"(?:[A-ZÁÉÍÓÚÜÑ]){2,}";

  FinalizeSetup();
}

icu::UnicodeString SpanishNormaliser::Speller(const icu::UnicodeString& input) const {

  icu::UnicodeString out;
  for (int32_t i = 0; i < input.length(); ++i) {
    if (i > 0) out += u" ";
    UChar32 c = input.char32At(i);

    icu::UnicodeString upper = py::Upper(icu::UnicodeString(c));
    auto it = (upper.countChar32() == 1) ? LetterNames().find(upper.char32At(0)) : LetterNames().end();
    if (it != LetterNames().end()) {
      out += it->second;
    } else {
      out += py::Lower(icu::UnicodeString(c));
    }
    if (c > 0xFFFF) ++i;
  }
  return out;
}

icu::UnicodeString SpanishNormaliser::ExpandMultiAbbreviations(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  for (const auto& [re, replacement] : MultiAbbreviations()) text = re.ReplaceAll(text, replacement);
  return text;
}

icu::UnicodeString SpanishNormaliser::ExpandAbbreviations(const icu::UnicodeString& text) const {
  icu::UnicodeString t = ExpandMultiAbbreviations(text);
  return normaliser::Normaliser::ExpandAbbreviations(t);
}

icu::UnicodeString SpanishNormaliser::ExpandSerialContextMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString label = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString code = m.group(2, s2);

  icu::UnicodeString out;
  for (int32_t i = 0; i < code.length(); ++i) {
    UChar32 c = code.char32At(i);
    if (c >= u'0' && c <= u'9') {
      if (!out.isEmpty()) out += u" ";
      out += FromUtf8(SpanishCardinal(c - u'0'));
    }
  }
  return label + u" " + out;
}

icu::UnicodeString SpanishNormaliser::ExpandSerialContexts(const icu::UnicodeString& text,
                                                             const IcuRegex& contextsRe) const {
  return contextsRe.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandSerialContextMatch(m); });
}

namespace {

icu::UnicodeString ExpandRegnalOrdinals(const icu::UnicodeString& text) {
  static const char16_t* const kMasc[] = {u"primero", u"segundo", u"tercero", u"cuarto", u"quinto", u"sexto", u"séptimo", u"octavo", u"noveno", u"décimo"};
  static const char16_t* const kFem[] = {u"primera", u"segunda", u"tercera", u"cuarta", u"quinta", u"sexta", u"séptima", u"octava", u"novena", u"décima"};
  static const IcuRegex regnal = py::CompileRegex(u"\\b(\\p{Lu}\\p{Ll}+)\\s+(III|II|IV|IX|VIII|VII|VI|V|X|I)(?![\\w'’-])(?!\\.\\w)");
  static const IcuRegex noun = py::CompileRegex(u"^(?:capítulo|siglo|tomo|volumen|parte|acto|fase|artículo|título|libro|canto|escena|nivel|clase|grado|tipo|categoría|edición|sección|apartado|punto|anexo|temporada|copa|juegos|guerra|liga|mundial|concilio|congreso|olimpiada|cumbre|premio|salón|bienal|festival|zona|región|distrito|grupo|anexo|tabla|figura|lección|tema|unidad)$", py::kIgnoreCase);
  static const IcuRegex femTitle = py::CompileRegex(u"\\b(?:reina|princesa|infanta|emperatriz|santa|doña)\\s+$", py::kIgnoreCase);
  static const IcuRegex femName = py::CompileRegex(u"^(?:Isabel|Leonor|Beatriz|Sofía|Carmen|Mercedes|\\p{Lu}\\p{Ll}*a)$");
  return regnal.ReplaceAllFn(text, [&text](icu::RegexMatcher& m) -> icu::UnicodeString {
    UErrorCode st = U_ZERO_ERROR;
    const icu::UnicodeString name = m.group(1, st), num = m.group(2, st);
    if (!noun.FindAll(name).empty()) return m.group(0, st);
    static const char16_t* const kRoman[] = {u"I", u"II", u"III", u"IV", u"V", u"VI", u"VII", u"VIII", u"IX", u"X"};
    int v = 0;
    for (int i = 0; i < 10; ++i) if (num == kRoman[i]) v = i + 1;
    if (v == 0 || (v == 1 && name.length() < 3)) return m.group(0, st);
    const int32_t start = m.start(st);
    const icu::UnicodeString before(text, start >= 25 ? start - 25 : 0, start >= 25 ? 25 : start);
    const bool fem = !femTitle.FindAll(before).empty() || !femName.FindAll(name).empty();
    return name + u" " + (fem ? kFem[v - 1] : kMasc[v - 1]);
  });
}
}

icu::UnicodeString SpanishNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = ExpandYearRanges(text);
  text.findAndReplace(u"\n", u" ");
  text = ExpandHashtagNumbers(text);
  text = ExpandVersionNumbers(text);
  text = ExpandSerialContexts(text, serial_number_re_);
  text = FromUtf8(spanish_utils_->RemoveCommas(ToUtf8(text)));
  text = ExpandFractions(text);
  text = FromUtf8(money_.ExpandCurrency(ToUtf8(text)));
  text = FromUtf8(date_.ExpandDate(ToUtf8(text)));
  text = FromUtf8(book_.ExpandBook(ToUtf8(text)));
  text = ExpandRegnalOrdinals(text);
  text = ExpandRomanNumerals(text);
  text = FromUtf8(telephone_.ExpandPhone(ToUtf8(text)));
  text = FromUtf8(time_.Normalise(ToUtf8(text)));
  text = FromUtf8(ranges_.ExpandRanges(ToUtf8(text)));
  text = FromUtf8(unit_.ExpandUnits(ToUtf8(text)));
  text = FromUtf8(electronic_.ExpandUrl(ToUtf8(text)));
  text = FromUtf8(spanish_utils_->ExpandDecimal(ToUtf8(text)));
  text = FromUtf8(date_.ExpandMonth(ToUtf8(text)));
  text = FromUtf8(spanish_utils_->ExpandOrdinal(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandAlphaNumeric(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandNumber(ToUtf8(text)));

  static const icu::UnicodeString nouns =
      u"(?= (?:mil|mill[oó]n|millones|bill[oó]n|billones|euros?|dólar|dólares|pesos?|céntimos?|centavos?)\\b)";
  static const IcuRegex veintiuno = py::CompileRegex(u"\\b([Vv]einti)uno" + nouns), uno = py::CompileRegex(u"\\b([Uu]n)o" + nouns);
  text = uno.ReplaceAll(veintiuno.ReplaceAll(text, u"$1ún"), u"$1");
  return text;
}

icu::UnicodeString SpanishNormaliser::ExpandSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = symbols::Multiply().ReplaceAll(text, u" por ");
  text = symbols::Divide().ReplaceAll(text, u" dividido entre ");
  text = symbols::Equals().ReplaceAll(text, u" igual a ");

  {
    static const IcuRegex variable = py::CompileRegex(u"(?:^|[^\\p{L}])\\p{L}$|[0-9)\\]]$");
    static auto plural_of = [](const icu::UnicodeString& w) { if (w == u"menor que") return icu::UnicodeString(u"menores que"); if (w == u"mayor que") return icu::UnicodeString(u"mayores que"); return w; };
    auto compare = [](const icu::UnicodeString& word) {
      return [word](icu::RegexMatcher& m) {
        UErrorCode st = U_ZERO_ERROR;
        const int32_t start = m.start(st);
        icu::UnicodeString before;
        m.input().extractBetween(start >= 20 ? start - 20 : 0, start, before);
        if (!variable.FindAll(before).empty()) return u" es " + word + u" ";

        static const IcuRegex plural = py::CompileRegex(u"\\p{L}[sx]\\s*$");
        return u" " + (plural.FindAll(before).empty() ? word : plural_of(word)) + u" ";
      };
    };
    text = symbols::LessThan().ReplaceAllFn(text, compare(u"menor que"));
    text = symbols::GreaterThan().ReplaceAllFn(text, compare(u"mayor que"));
  }
  text = symbols::PlusMinus().ReplaceAll(text, u"más o menos ");
  text = symbols::Pi().ReplaceAll(text, u"pi");
  text = symbols::Infinity().ReplaceAll(text, u"infinito");
  text = symbols::Copyright().ReplaceAll(text, u"derechos de autor ");
  text = symbols::Trademark().ReplaceAll(text, u"marca registrada");
  text = symbols::Registered().ReplaceAll(text, u"marca registrada");
  text.findAndReplace(u"°", u" grados");

  text.findAndReplace(u"¿", u"");
  text.findAndReplace(u"¡", u"");
  text = FromUtf8(utils_->BracketsToComma(ToUtf8(text)));

  static const IcuRegex leadingRaya = py::CompileRegex(u"^\\s*[—–]\\s*");
  text = leadingRaya.ReplaceAll(text, u"");
  static const IcuRegex rayaAfterPunct = py::CompileRegex(u"([!?.,;:])\\s*[—–]\\s*");
  text = rayaAfterPunct.ReplaceAll(text, u"$1 ");
  static const IcuRegex rayaBeforePunct = py::CompileRegex(u"\\s*[—–]\\s*([!?.,;:])");
  text = rayaBeforePunct.ReplaceAll(text, u"$1");
  static const IcuRegex rayaRemaining = py::CompileRegex(u"\\s*[—–]\\s*");
  text = rayaRemaining.ReplaceAll(text, u", ");

  static const IcuRegex ampBeforeI = py::CompileRegex(u"&\\s*([hH][iIeE]|\\b[iIíÍ])");
  text = ampBeforeI.ReplaceAll(text, u"e $1");
  text.findAndReplace(u"&", u" y ");
  text.findAndReplace(u"+", u" más ");
  text.findAndReplace(u"%", u" por ciento ");

  static const IcuRegex doubleSpace = py::CompileRegex(u"  +");
  text = doubleSpace.ReplaceAll(text, u" ");
  text.findAndReplace(u"... ", u"...");
  text.findAndReplace(u"...", u", ");
  return text;
}

icu::UnicodeString SpanishNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {
  static const icu::UnicodeString kKeepAccents(u"áéíóúüñÁÉÍÓÚÜÑ");
  icu::UnicodeString text = TransliterateForeignAccents(text_in, kKeepAccents);
  static const IcuRegex disallowed = py::CompileRegex(u"[^a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9'\",.?:;!\\s]+");
  text = disallowed.ReplaceAll(text, u"");
  static const IcuRegex dashes = py::CompileRegex(u"[\\u2014\\u2013]");
  text = dashes.ReplaceAll(text, u"");
  static const IcuRegex multiSpace = py::CompileRegex(u"\\s+");
  text = multiSpace.ReplaceAll(text, u" ");
  return text;
}

}

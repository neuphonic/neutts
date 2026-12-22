#include "normaliser/portuguese/normalise.h"

#include <map>

#include "normaliser/base/PyUnicode.h"
#include "normaliser/base/resources/Symbols.h"
#include "normaliser/portuguese/resources/Abbreviations.h"

namespace normaliser::portuguese {

namespace {

const std::map<UChar32, icu::UnicodeString>& LetterNames() {
  static const std::map<UChar32, icu::UnicodeString> m = {
      {u'A', u"a"}, {u'B', u"bê"}, {u'C', u"cê"}, {u'D', u"dê"}, {u'E', u"e"},
      {u'F', u"efe"}, {u'G', u"gê"}, {u'H', u"agá"}, {u'I', u"i"}, {u'J', u"jota"},
      {u'K', u"cá"}, {u'L', u"ele"}, {u'M', u"eme"}, {u'N', u"ene"}, {u'O', u"o"},
      {u'P', u"pê"}, {u'Q', u"quê"}, {u'R', u"erre"}, {u'S', u"esse"}, {u'T', u"tê"},
      {u'U', u"u"}, {u'V', u"vê"}, {u'W', u"dâblio"}, {u'X', u"xis"}, {u'Y', u"ípsilon"},
      {u'Z', u"zê"},
  };
  return m;
}

}

PortugueseNormaliser::PortugueseNormaliser()
    : serial_number_re_(py::CompileRegex(u"(CEP|CPF|CNPJ|RG)\\s+([0-9][\\d\\.\\-/]{3,}[0-9])")) {
  skip_nfkc_ = true;
  hashtag_prefix_ = u"número";
  version_prefix_ = u"versão";
  version_separator_ = u" ponto ";
  sign_minus_word_ = u"menos";
  sign_ge_word_ = u"maior ou igual a";
  sign_le_word_ = u"menor ou igual a";
  dotted_numbers_ = true;
  year_range_word_ = u"a";

  auto utils = std::make_unique<PortugueseUtils>();
  portuguese_utils_ = utils.get();
  utils_ = std::move(utils);

  abbreviations_ = &Abbreviations();
  shortenings_ = &Shortenings();

  acronyms_ = AcronymsDict(std::string(NORMALISER_RESOURCES_DIR) + "/base/acronyms.txt",
                            std::string(NORMALISER_RESOURCES_DIR) + "/portuguese/acronyms.txt");

  fractions_ = {
      {u"1/2", u"meio"},       {u"1/3", u"um terço"},    {u"2/3", u"dois terços"},
      {u"1/4", u"um quarto"},  {u"3/4", u"três quartos"}, {u"1/5", u"um quinto"},
      {u"2/5", u"dois quintos"}, {u"3/5", u"três quintos"}, {u"4/5", u"quatro quintos"},
      {u"1/6", u"um sexto"},   {u"1/8", u"um oitavo"},   {u"3/8", u"três oitavos"},
  };

  acronym_no_period_pattern_ = u"(?:[A-ZÁÉÍÓÚÂÊÔÃÕÀÜÇ]){2,}";

  punct_cleaner_pattern_ = u"([\\.,!\\?:;—]*)(([^!\\.,\\?:;—]+[.,]{0,1})+)([\\.,!\\?:;\"—]*)";

  FinalizeSetup();
}

std::string PortugueseNormaliser::operator()(const std::string& input) const {
  return ToUtf8(py::Lower(FromUtf8(normaliser::Normaliser::operator()(input))));
}

icu::UnicodeString PortugueseNormaliser::Speller(const icu::UnicodeString& input) const {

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

icu::UnicodeString PortugueseNormaliser::Dehyphen(const icu::UnicodeString& text) const {

  return text;
}

icu::UnicodeString PortugueseNormaliser::ExpandMultiAbbreviations(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  for (const auto& [re, replacement] : MultiAbbreviations()) text = re.ReplaceAll(text, replacement);
  return text;
}

icu::UnicodeString PortugueseNormaliser::ExpandAbbreviations(const icu::UnicodeString& text) const {
  icu::UnicodeString t = ExpandMultiAbbreviations(text);
  return normaliser::Normaliser::ExpandAbbreviations(t);
}

icu::UnicodeString PortugueseNormaliser::ExpandSerialContextMatch(icu::RegexMatcher& m) const {
  UErrorCode status = U_ZERO_ERROR;
  icu::UnicodeString label = m.group(1, status);
  UErrorCode s2 = U_ZERO_ERROR;
  icu::UnicodeString code = m.group(2, s2);

  icu::UnicodeString out;
  bool first = true;
  for (int32_t i = 0; i < code.length(); i = code.moveIndex32(i, 1)) {
    UChar32 c = code.char32At(i);
    if (!py::IsStrDigit(c)) continue;
    if (!first) out += u" ";
    first = false;
    if (c >= u'0' && c <= u'9') {
      out += FromUtf8(PortugueseNumberToWords(c - u'0'));
    } else {
      out.append(c);
    }
  }
  return label + u" " + out;
}

icu::UnicodeString PortugueseNormaliser::ExpandSerialContexts(const icu::UnicodeString& text,
                                                                 const IcuRegex& contextsRe) const {
  return contextsRe.ReplaceAllFn(text, [this](icu::RegexMatcher& m) { return ExpandSerialContextMatch(m); });
}

namespace {

icu::UnicodeString ExpandRegnalOrdinals(const icu::UnicodeString& text) {
  static const char16_t* const kMasc[] = {u"primeiro", u"segundo", u"terceiro", u"quarto", u"quinto", u"sexto", u"sétimo", u"oitavo", u"nono", u"décimo"};
  static const char16_t* const kFem[] = {u"primeira", u"segunda", u"terceira", u"quarta", u"quinta", u"sexta", u"sétima", u"oitava", u"nona", u"décima"};
  static const IcuRegex regnal = py::CompileRegex(u"\\b(\\p{Lu}\\p{Ll}+)\\s+(III|II|IV|IX|VIII|VII|VI|V|X|I)(?![\\w'’-])(?!\\.\\w)");
  static const IcuRegex noun = py::CompileRegex(u"^(?:capítulo|século|tomo|volume|parte|ato|fase|artigo|título|livro|canto|cena|nível|classe|grau|tipo|categoria|edição|seção|secção|ponto|anexo|temporada|copa|jogos|guerra|liga|mundial|concílio|congresso|olimpíada|cúpula|prêmio|bienal|festival|zona|região|distrito|grupo|tabela|figura|lição|tema|unidade)$", py::kIgnoreCase);
  static const IcuRegex femTitle = py::CompileRegex(u"\\b(?:rainha|princesa|infanta|imperatriz|santa|dona)\\s+$", py::kIgnoreCase);
  static const IcuRegex femName = py::CompileRegex(u"^(?:Isabel|Elizabeth|Leopoldina|Beatriz|Carmen|\\p{Lu}\\p{Ll}*a)$");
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

icu::UnicodeString PortugueseNormaliser::NormalizeNumbers(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = ExpandYearRanges(text);
  text.findAndReplace(u"\n", u" ");
  text = ExpandHashtagNumbers(text);
  text = ExpandVersionNumbers(text);
  text = ExpandSerialContexts(text, serial_number_re_);
  text = FromUtf8(portuguese_utils_->RemoveCommas(ToUtf8(text)));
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
  text = FromUtf8(portuguese_utils_->ExpandDecimal(ToUtf8(text)));
  text = FromUtf8(date_.ExpandMonth(ToUtf8(text)));
  text = FromUtf8(portuguese_utils_->ExpandOrdinal(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandAlphaNumeric(ToUtf8(text)));
  text = FromUtf8(utils_->ExpandNumber(ToUtf8(text)));
  return text;
}

icu::UnicodeString PortugueseNormaliser::ExpandSymbols(const icu::UnicodeString& text_in) const {
  icu::UnicodeString text = text_in;
  text = symbols::Multiply().ReplaceAll(text, u" vezes ");
  text = symbols::Divide().ReplaceAll(text, u" dividido por ");
  text = symbols::Equals().ReplaceAll(text, u" igual a ");

  {
    static const IcuRegex variable = py::CompileRegex(u"(?:^|[^\\p{L}])\\p{L}$|[0-9)\\]]$");
    static auto plural_of = [](const icu::UnicodeString& w) { if (w == u"menor que") return icu::UnicodeString(u"menores que"); if (w == u"maior que") return icu::UnicodeString(u"maiores que"); return w; };
    auto compare = [](const icu::UnicodeString& word) {
      return [word](icu::RegexMatcher& m) {
        UErrorCode st = U_ZERO_ERROR;
        const int32_t start = m.start(st);
        icu::UnicodeString before;
        m.input().extractBetween(start >= 20 ? start - 20 : 0, start, before);
        if (!variable.FindAll(before).empty()) return u" é " + word + u" ";

        static const IcuRegex plural = py::CompileRegex(u"\\p{L}[sx]\\s*$");
        return u" " + (plural.FindAll(before).empty() ? word : plural_of(word)) + u" ";
      };
    };
    text = symbols::LessThan().ReplaceAllFn(text, compare(u"menor que"));
    text = symbols::GreaterThan().ReplaceAllFn(text, compare(u"maior que"));
  }
  text = symbols::PlusMinus().ReplaceAll(text, u"mais ou menos ");
  text = symbols::Pi().ReplaceAll(text, u"pi");
  text = symbols::Infinity().ReplaceAll(text, u"infinito");
  text = symbols::Copyright().ReplaceAll(text, u"direitos reservados ");
  text = symbols::Trademark().ReplaceAll(text, u"marca registrada");
  text = symbols::Registered().ReplaceAll(text, u"marca registrada");
  text.findAndReplace(u"°", u" graus");
  text = FromUtf8(utils_->BracketsToComma(ToUtf8(text)));
  text.findAndReplace(u"&", u" e ");
  text.findAndReplace(u"+", u" mais ");
  text.findAndReplace(u"%", u" por cento ");

  text.findAndReplace(u";", u",");
  text.findAndReplace(u":", u",");
  static const IcuRegex doubleSpace = py::CompileRegex(u"  +");
  text = doubleSpace.ReplaceAll(text, u" ");
  text.findAndReplace(u"... ", u"...");
  text.findAndReplace(u"...", u", ");
  return text;
}

icu::UnicodeString PortugueseNormaliser::RemoveSymbols(const icu::UnicodeString& text_in) const {
  static const icu::UnicodeString kKeepAccents(u"áéíóúâêôãõàüçÁÉÍÓÚÂÊÔÃÕÀÜÇ");
  icu::UnicodeString text = TransliterateForeignAccents(text_in, kKeepAccents);
  static const IcuRegex dashes = py::CompileRegex(u"[—–]");
  text = dashes.ReplaceAll(text, u"");

  static const IcuRegex disallowed =
      py::CompileRegex(u"[^a-zA-ZáéíóúâêôãõàüçÁÉÍÓÚÂÊÔÃÕÀÜÇ0-9'\",.?:;!\\s-]+");
  text = disallowed.ReplaceAll(text, u"");
  static const IcuRegex multiSpace = py::CompileRegex(u"\\s+");
  text = multiSpace.ReplaceAll(text, u" ");
  return text;
}

}

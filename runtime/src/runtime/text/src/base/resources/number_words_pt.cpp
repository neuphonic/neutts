#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::number_words {
namespace {

constexpr std::string_view kSmall[] = {
    "",    "um",   "dois", "três",  "quatro",  "cinco",  "seis",      "sete",      "oito",    "nove",
    "dez", "onze", "doze", "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"};
constexpr std::string_view kTens[] = {"",          "",         "vinte",   "trinta",  "quarenta",
                                      "cinquenta", "sessenta", "setenta", "oitenta", "noventa"};
constexpr std::string_view kHundreds[] = {"",           "cento",      "duzentos",   "trezentos",  "quatrocentos",
                                          "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos"};

constexpr std::string_view kNouns[] = {"milh", "bili", "trili", "quatrili"};

constexpr std::string_view kOrdinalUnits[] = {"",       "primeiro", "segundo", "terceiro", "quarto",
                                              "quinto", "sexto",    "sétimo",  "oitavo",   "nono"};
constexpr std::string_view kOrdinalTens[] = {"",             "décimo",      "vigésimo",     "trigésimo",  "quadragésimo",
                                             "quinquagésimo", "sexagésimo", "septuagésimo", "octogésimo", "nonagésimo"};
constexpr std::string_view kOrdinalHundreds[] = {
    "",              "centésimo",     "ducentésimo",     "tricentésimo",   "quadringentésimo",
    "quingentésimo", "seiscentésimo", "septingentésimo", "octingentésimo", "nongentésimo"};

std::string BelowThousand(int n) {
  if (n == 100) return "cem";
  std::string out(kHundreds[n / 100]);
  n %= 100;
  if (n < 20) {
    detail::Append(out, " e ", kSmall[n]);
  } else {
    detail::Append(out, " e ", kTens[n / 10]);
    detail::Append(out, " e ", kSmall[n % 10]);
  }
  return out;
}

std::string BelowMillion(const detail::Block& block) {
  std::string out;
  if (block.thousands > 1) out = BelowThousand(block.thousands);
  if (block.thousands > 0) detail::Append(out, " ", "mil");
  const bool light = block.units <= 100 || block.units % 100 == 0;
  detail::Append(out, light ? " e " : " ", BelowThousand(block.units));
  return out;
}

bool BlockTakesE(const detail::Block& block, bool is_last) {
  const int first = block.thousands != 0 ? block.thousands : block.units;
  const bool ends_the_number = is_last && (block.thousands == 0 || block.units == 0);
  return first <= 100 || (first % 100 == 0 && ends_the_number);
}

}

std::string PortugueseCardinal(std::string_view digits) {
  const std::vector<detail::Block> blocks = detail::Blocks(digits);
  if (blocks.empty()) return "zero";
  std::size_t last = 0;
  while (blocks[last].empty()) ++last;
  std::string out;
  for (std::size_t i = blocks.size(); i-- > 0;) {
    if (blocks[i].empty()) continue;
    detail::Append(out, BlockTakesE(blocks[i], i == last) ? " e " : " ", BelowMillion(blocks[i]));
    if (i > 0) out.append(" ").append(kNouns[i - 1]).append(blocks[i].is_one() ? "ão" : "ões");
  }
  return out;
}

std::string PortugueseOrdinal(std::string_view digits) {
  constexpr std::string_view kPowers[] = {
      "", "milésimo", "milionésimo", "milésimo milionésimo", "bilionésimo", "milésimo bilionésimo"};
  const std::vector<int> groups = detail::Groups(digits, 18);
  std::string out;
  for (std::size_t i = groups.size(); i-- > 0;) {
    const int n = groups[i];
    if (n == 0) continue;

    const bool bare_power = n == 1 && i > 0 && i + 1 == groups.size();
    if (!bare_power) {
      detail::Append(out, " ", kOrdinalHundreds[n / 100]);
      detail::Append(out, " ", kOrdinalTens[n / 10 % 10]);
      detail::Append(out, " ", kOrdinalUnits[n % 10]);
    }
    detail::Append(out, " ", kPowers[i]);
  }
  return out;
}

}

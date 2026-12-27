#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::number_words {
namespace {

constexpr std::string_view kSmall[] = {
    "",           "uno",        "dos",          "tres",       "cuatro",      "cinco",
    "seis",       "siete",      "ocho",         "nueve",      "diez",        "once",
    "doce",       "trece",      "catorce",      "quince",     "dieciséis",   "diecisiete",
    "dieciocho",  "diecinueve", "veinte",       "veintiuno",  "veintidós",   "veintitrés",
    "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"};
constexpr std::string_view kTens[] = {"",          "",        "",        "treinta", "cuarenta",
                                      "cincuenta", "sesenta", "setenta", "ochenta", "noventa"};
constexpr std::string_view kHundreds[] = {"",           "ciento",      "doscientos",  "trescientos", "cuatrocientos",
                                          "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"};

constexpr std::string_view kNouns[] = {"mill", "bill", "trill", "cuatrill"};

std::string BelowThousand(int n) {
  if (n == 100) return "cien";
  std::string out(kHundreds[n / 100]);
  n %= 100;
  if (n < 30) {
    detail::Append(out, " ", kSmall[n]);
  } else {
    detail::Append(out, " ", kTens[n / 10]);
    detail::Append(out, n % 10 != 0 ? " y " : "", kSmall[n % 10]);
  }
  return out;
}

std::string Shortened(std::string count) {
  constexpr std::string_view kOne = "uno";
  if (!count.ends_with(kOne)) return count;
  const bool accent = count.ends_with("veintiuno");
  count.resize(count.size() - kOne.size());
  return count + (accent ? "ún" : "un");
}

std::string BelowMillion(const detail::Block& block) {
  std::string out;
  if (block.thousands > 1) out = Shortened(BelowThousand(block.thousands));
  if (block.thousands > 0) detail::Append(out, " ", "mil");
  detail::Append(out, " ", BelowThousand(block.units));
  return out;
}

}

std::string SpanishCardinal(std::string_view digits) {
  const std::vector<detail::Block> blocks = detail::Blocks(digits);
  if (blocks.empty()) return "cero";
  std::string out;
  for (std::size_t i = blocks.size(); i-- > 0;) {
    if (blocks[i].empty()) continue;
    const std::string count = BelowMillion(blocks[i]);
    detail::Append(out, " ", i > 0 ? Shortened(count) : count);
    if (i > 0) out.append(" ").append(kNouns[i - 1]).append(blocks[i].is_one() ? "ón" : "ones");
  }
  return out;
}

}

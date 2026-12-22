#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::number_words {
namespace {

constexpr std::string_view kSmall[] = {"",        "uno",         "due",      "tre",         "quattro",
                                       "cinque",  "sei",         "sette",    "otto",        "nove",
                                       "dieci",   "undici",      "dodici",   "tredici",     "quattordici",
                                       "quindici", "sedici",     "diciassette", "diciotto", "diciannove"};
constexpr std::string_view kTens[] = {"",          "",         "venti",    "trenta",  "quaranta",
                                      "cinquanta", "sessanta", "settanta", "ottanta", "novanta"};

struct Noun {
  std::string_view one;
  std::string_view many;
};
constexpr Noun kNouns[] = {{"milione", "milioni"},     {"miliardo", "miliardi"},   {"bilione", "bilioni"},
                           {"biliardo", "biliardi"},   {"trilione", "trilioni"},   {"triliardo", "triliardi"},
                           {"quadrilione", "quadrilioni"}};

std::string BelowHundred(int n) {
  if (n < 20) return std::string(kSmall[n]);
  std::string out(kTens[n / 10]);
  const int unit = n % 10;
  if (unit == 1 || unit == 8) out.pop_back();
  return out.append(kSmall[unit]);
}

std::string BelowThousand(int n) {
  std::string out;
  if (n >= 200) out = kSmall[n / 100];
  if (n >= 100) out += "cento";
  if (n % 100 == 0) return out;
  const std::string rest = BelowHundred(n % 100);
  if (!out.empty() && rest.front() == 'o') out.pop_back();
  return out + rest;
}

std::string Count(int n) {
  std::string out = BelowThousand(n);
  if (n > 20 && n < 100 && n % 10 == 1) out.pop_back();
  return out;
}

std::string BelowMillion(int thousands, int units) {
  std::string out;
  if (thousands == 1) out = "mille";
  if (thousands > 1) out = Count(thousands) + "mila";
  return out + BelowThousand(units);
}

std::string Stressed(std::string word) {
  constexpr std::string_view kTre = "tre";
  if (word.size() > kTre.size() && word.ends_with(kTre)) word.replace(word.size() - 1, 1, "é");
  return word;
}

}

std::string ItalianCardinal(std::string_view digits) {
  const std::vector<int> groups = detail::Groups(digits);
  if (groups.empty()) return "zero";
  std::string out;
  for (std::size_t i = groups.size(); i-- > 2;) {
    const int count = groups[i];
    if (count == 0) continue;
    const Noun& noun = kNouns[i - 2];
    detail::Append(out, " ", count == 1 ? "un " + std::string(noun.one) : Stressed(Count(count)) + " " + std::string(noun.many));
  }
  detail::Append(out, " ", Stressed(BelowMillion(groups.size() > 1 ? groups[1] : 0, groups[0])));
  return out;
}

}

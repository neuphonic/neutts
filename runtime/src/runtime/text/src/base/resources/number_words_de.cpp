#include "normaliser/base/resources/NumberWords.h"

namespace normaliser::number_words {
namespace {

constexpr std::string_view kSmall[] = {
    "",     "eins", "zwei",  "drei",     "vier",     "fünf",     "sechs",    "sieben",   "acht",     "neun",
    "zehn", "elf",  "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"};
constexpr std::string_view kTens[] = {"",        "",        "zwanzig", "dreißig", "vierzig",
                                      "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"};

constexpr std::string_view kNouns[] = {"million", "milliard", "billion", "billiard", "trillion", "trilliard", "quadrillion"};

std::string_view Prefix(int digit) { return digit == 1 ? "ein" : kSmall[digit]; }

std::string BelowThousand(int n, std::string_view one = "eins") {
  std::string out;
  if (n >= 100) out.append(Prefix(n / 100)).append("hundert");
  n %= 100;
  if (n == 1) return out.append(one);
  if (n < 20) return out.append(kSmall[n]);
  if (n % 10 != 0) out.append(Prefix(n % 10)).append("und");
  return out.append(kTens[n / 10]);
}

std::string BelowMillion(int n) {
  if (n < 1000) return BelowThousand(n);
  return BelowThousand(n / 1000, "ein") + "tausend" + BelowThousand(n % 1000);
}

std::string OrdinalBelowMillion(int n) {

  const int last = n % 100;
  const std::string rest = BelowMillion(n - last);
  switch (last) {
    case 0: return rest + "ste";
    case 1: return rest + "erste";
    case 3: return rest + "dritte";
    case 7: return rest + "siebte";
    case 8: return rest + "achte";
    default: return rest + BelowThousand(last) + (last < 20 ? "te" : "ste");
  }
}

int Remainder(const std::vector<int>& groups) {
  return (groups.size() > 1 ? groups[1] * 1000 : 0) + (groups.empty() ? 0 : groups[0]);
}

std::string Millions(const std::vector<int>& groups, std::size_t lowest, bool capitals) {
  std::string out;
  for (std::size_t i = groups.size(); i-- > lowest;) {
    if (groups[i] == 0) continue;
    std::string noun(kNouns[i - 2]);
    if (capitals) noun[0] -= 'a' - 'A';
    if (groups[i] > 1) {
      noun += "en";
    } else if (noun.back() == 'd') {
      noun += "e";
    }
    detail::Append(out, " ", BelowThousand(groups[i], "eine"));
    detail::Append(out, " ", noun);
  }
  return out;
}

}

std::string GermanCardinal(std::string_view digits) {
  const std::vector<int> groups = detail::Groups(digits);
  if (groups.empty()) return "null";
  std::string out = Millions(groups, 2, true);
  detail::Append(out, " ", BelowMillion(Remainder(groups)));
  return out;
}

std::string GermanOrdinal(std::string_view digits) {
  const std::vector<int> groups = detail::Groups(digits);
  if (groups.empty()) return "nullte";

  if (const int remainder = Remainder(groups); remainder != 0) {

    if (groups.size() <= 2 && remainder == 100) return "hundertste";
    if (groups.size() <= 2 && remainder == 1000) return "tausendste";
    std::string out = Millions(groups, 2, false);
    detail::Append(out, " ", OrdinalBelowMillion(remainder));
    return out;
  }

  std::size_t last = 2;
  while (groups[last] == 0) ++last;
  std::string out = Millions(groups, last + 1, false);
  if (!out.empty() || groups[last] > 1) detail::Append(out, " ", BelowThousand(groups[last], "ein"));
  return out.append(kNouns[last - 2]).append("ste");
}

}

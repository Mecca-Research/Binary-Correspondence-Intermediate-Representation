//===- bcir_asn1_values.hpp - what a value of an ASN.1 type is (PORT-9's private header) ------------------------===//
//
// The oracle's `bcir/asn1/values.py` as the lowering needs it: the two bases of a REAL (X.680 21.5), an OBJECT
// IDENTIFIER's internationalized resource identifiers (X.680 34, 35), the calendar every time type is held to
// (X.680 38, 46, 47), the bits of a BIT STRING with a NamedBitList (X.680 22.7), and the contents octets X.690 11
// makes of each. One predicate for each question, the oracle's words for each refusal; a `*_violation` answers with
// the empty string where there is none.
//
//===----------------------------------------------------------------------===//
#ifndef BCIR_ASN1_VALUES_HPP
#define BCIR_ASN1_VALUES_HPP

#include <charconv>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <system_error>

#include "bcir_asn1_model.hpp"

namespace bcir::asn1_lower {

// The first `width` characters of `repr(text)`: `f"{text!r:.{width}}"`.
inline S repr_cut(std::string_view text, std::size_t width, Mem *m) {
  S whole(m);
  put_repr(whole, text);
  std::size_t end = 0;
  for (std::size_t n = 0; n < width && end < whole.size(); ++n) next_cp(whole, end);
  whole.resize(end);
  return whole;
}
inline S text_of(Mem *m, std::initializer_list<std::string_view> parts) {
  S out(m);
  for (std::string_view p : parts) out += p;
  return out;
}

// --- decimal magnitudes to octets ----------------------------------------------------------------------------------

inline int low_zeros(std::uint64_t v) {  // the 0 bits below the lowest 1 of a value other than 0
  int n = 0;
  for (; !(v & 1); v >>= 1) ++n;
  return n;
}

// `mag` divided in place by `d`, at most 2^32; the remainder.
inline std::uint64_t mag_divmod(S &mag, std::uint64_t d) {
  std::uint64_t rem = 0;
  std::size_t kept = 0;
  for (char c : mag) {
    rem = rem * 10 + static_cast<std::uint64_t>(c - '0');
    char digit = static_cast<char>('0' + rem / d);
    if (kept || digit != '0') mag[kept++] = digit;
    rem %= d;
  }
  mag.resize(kept);
  if (mag.empty()) mag.push_back('0');
  return rem;
}
// The magnitude's octets, most significant first, at least one.
inline S mag_octets(std::string_view mag_in, Mem *m) {
  S mag(mag_in, m), out(m);
  while (mag != "0") {
    std::uint64_t four = mag_divmod(mag, 1ull << 32);
    for (int k = 0; k < 4; ++k, four >>= 8) out.push_back(static_cast<char>(four & 0xFF));
  }
  while (!out.empty() && out.back() == '\0') out.pop_back();
  if (out.empty()) out.push_back('\0');
  std::reverse(out.begin(), out.end());
  return out;
}

// --- 8.5: a REAL, by its base ----------------------------------------------------------------------------------------

constexpr long long kMaxRealExponent = 100'000'000'000'000'000;  // `MAX_REAL_EXPONENT`, 10^17

inline S real_text(bool neg, std::string_view mantissa, int base, long long exponent, Mem *m) {
  return text_of(m, {neg ? "-" : "", mantissa, base == 2 ? "*2^" : "*10^", big_of(exponent, m)});
}
// `base10_value`: the REAL that a decimal number writes in base 10, or the zero it is.
inline S base10_value(std::string_view text, Mem *m) {
  std::size_t i = 0;
  auto sign = [&] {
    bool minus = i < text.size() && text[i] == '-';
    if (i < text.size() && (text[i] == '-' || text[i] == '+')) ++i;
    return minus;
  };
  bool neg = sign();
  S digits(m);
  std::size_t fraction = 0;
  for (; i < text.size() && is_digit(text[i]); ++i) digits.push_back(text[i]);
  if (i < text.size() && text[i] == '.')
    for (++i; i < text.size() && is_digit(text[i]); ++i, ++fraction) digits.push_back(text[i]);
  bool below = false;
  std::string_view power;
  if (i < text.size()) {  // E
    ++i;
    below = sign();
    power = text.substr(i);
  }
  digits.erase(0, std::min(digits.find_first_not_of('0'), digits.size()));
  if (digits.empty()) return S(neg ? "-0" : "0", m);
  std::size_t written = digits.size();
  digits.resize(digits.find_last_not_of('0') + 1);
  while (!power.empty() && power[0] == '0') power.remove_prefix(1);
  long long exponent = 0;
  if (power.size() <= 18) {
    for (char c : power) exponent = exponent * 10 + (c - '0');
    if (below) exponent = -exponent;
    exponent += static_cast<long long>(written) - static_cast<long long>(digits.size() + fraction);
  }
  if (power.size() > 18 || exponent > kMaxRealExponent || exponent < -kMaxRealExponent)
    throw asn1_error(m, text_of(m, {"the exponent of the base-10 REAL ", repr_cut(text, 60, m),
                                    " is past the range this model holds"}));
  return real_text(neg, digits, 10, exponent, m);
}
// `real_key` of a binary64: its sign, its odd mantissa and its exponent (X.690 11.3.1).
inline S base2_key(double v, Mem *m) {
  if (v == 0) return S(std::signbit(v) ? "-0" : "0", m);
  int exponent = 0;
  auto mantissa = static_cast<std::uint64_t>(std::ldexp(std::frexp(std::fabs(v), &exponent), 53));
  int zeros = low_zeros(mantissa);
  return real_text(v < 0, big_of(static_cast<long long>(mantissa >> zeros), m), 2, exponent - 53 + zeros, m);
}
// `binary64`: the binary64 nearest a decimal number, which has to have one other than infinity or a zero it is not.
inline S binary64(std::string_view text, Mem *m) {
  double v = 0;
  auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  std::string_view significand = text.substr(0, text.find_first_of("eE"));
  bool zero = significand.find_first_of("123456789") == std::string_view::npos;
  if (ec != std::errc() || end != text.data() + text.size() || std::isinf(v) || (v == 0 && !zero))
    throw asn1_error(m, text_of(m, {"the REAL ", repr_cut(text, 60, m),
                                    " is outside binary64's range; this model carries a base-2 REAL as one and refuses "
                                    "a value it would turn into infinity or zero"}));
  return base2_key(v, m);
}
// `exact_binary64`: the binary64 that is exactly N x 2^E, N other than 0, or a refusal.
inline S exact_binary64(bool neg, std::string_view mantissa_in, std::string_view exponent_in, Mem *m) {
  S octets = mag_octets(mantissa_in, m);
  std::size_t last = octets.find_last_not_of('\0');
  int below = low_zeros(static_cast<unsigned char>(octets[last]));
  long long shift = static_cast<long long>(octets.size() - 1 - last) * 8 + below;  // N odd, its bits its precision
  long long width = static_cast<long long>(octets.size() - 1) * 8 - shift;
  for (unsigned lead = static_cast<unsigned char>(octets[0]); lead; lead >>= 1) ++width;
  long long exponent = 0;
  // the shift is at most the mantissa's bits, so an exponent past eighteen digits stays on its side of both bounds
  if (big_i64(exponent_in, exponent)) exponent += shift;
  else exponent = big_neg(exponent_in) ? -kMaxRealExponent : kMaxRealExponent;
  S why(m);
  if (exponent < -1074) why += "a bit below 2^-1074";
  else if (exponent + width - 1 > 1023) why += "a bit at or past 2^1024";
  else if (width > 53) why = text_of(m, {big_of(width, m), " significant bits, past 53"});
  if (!why.empty())
    throw asn1_error(m, text_of(m, {"the REAL value is not a binary64 number (", why,
                                    "); this model carries a REAL as one and refuses a value it would round"}));
  std::uint64_t mantissa = 0;  // at most 53 bits and the last octet's 0 bits below them
  for (std::size_t k = 0; k <= last; ++k) mantissa = mantissa << 8 | static_cast<unsigned char>(octets[k]);
  return real_text(neg, big_of(static_cast<long long>(mantissa >> below), m), 2, exponent, m);
}

// --- 8.6: the bits of a named BIT STRING -----------------------------------------------------------------------------

constexpr long long kMaxNamedBits = 1LL << 24;  // `MAX_NAMED_BITS`

inline long long bit_length(const Val *bits) { return static_cast<long long>(bits->s.size()) * 8 - bits->unused; }
// `padding_set`: whether a bit past the value's last is set.
inline bool padding_set(const Val *bits) {
  return bits->unused && !bits->s.empty() &&
         (static_cast<unsigned char>(bits->s.back()) & ((1u << bits->unused) - 1)) != 0;
}
// `trimmed_bits`: the value without its trailing 0 bits.
inline const Val *trimmed_bits(const Val *bits, Pool &pool) {
  Val *n = pool.make<Val>(VK::BitStr, pool.mem());
  n->s = bits->s;
  while (!n->s.empty() && n->s.back() == '\0') n->s.pop_back();
  n->unused = n->s.empty() ? 0 : low_zeros(static_cast<unsigned char>(n->s.back()));
  return n;
}
// `widened_bits`: the value with 0 bits added at its end until it has `length`.
inline const Val *widened_bits(const Val *bits, std::string_view length, Pool &pool) {
  Mem *m = pool.mem();
  if (big_cmp(length, big_of(bit_length(bits), m)) <= 0) return bits;
  long long n = 0;
  if (!big_i64(length, n) || n > kMaxNamedBits)
    throw asn1_error(m, text_of(m, {"a value of a BIT STRING with a NamedBitList is widened to at most ",
                                    big_of(kMaxNamedBits, m), " bits here, and its SIZE asks for ", length,
                                    " (X.691 16.3)"}));
  Val *out = pool.make<Val>(VK::BitStr, m);
  out->s = bits->s;
  out->s.resize(static_cast<std::size_t>((n + 7) / 8), '\0');
  out->unused = static_cast<int>(static_cast<long long>(out->s.size()) * 8 - n);
  return out;
}
// `settled_bits`: the value that stands for every one that differs from it in trailing 0 bits alone, the shortest its
// SIZE allows (X.691 16.2, 16.3); a value of any other type, or with a padding bit set, is itself.
inline const Val *settled_bits(const Ty *kind, const Val *bits, Pool &pool) {
  if (!kind->named_bits || bits->k != VK::BitStr || padding_set(bits)) return bits;
  const Val *brief = trimmed_bits(bits, pool);
  return widened_bits(brief, size_carrying(kind->constraint, big_of(bit_length(brief), pool.mem()), pool), pool);
}

// --- X.680 34, 35: OID-IRI and RELATIVE-OID-IRI ----------------------------------------------------------------------

// `_label_character`: RFC 3987 2.2's `iunreserved`, what a Unicode label is made of.
inline bool label_character(char32_t c) {
  if (c < 0x80) return is_ascii_alnum(c) || c == '-' || c == '.' || c == '_' || c == '~';
  if (c < 0x10000) return (c >= 0xA0 && c <= 0xD7FF) || (c >= 0xF900 && c <= 0xFDCF) || (c >= 0xFDF0 && c <= 0xFFEF);
  if (c < 0xE0000) return (c & 0xFFFF) <= 0xFFFD;
  return c >= 0xE1000 && c <= 0xEFFFD;
}
// `iri_violation`: why the text is not the notation of an OID-IRI (35) or a RELATIVE-OID-IRI (36).
inline S iri_violation(int universal, std::string_view text, Mem *m) {
  bool absolute = universal == 35;
  std::string_view name = absolute ? "an OID-IRI" : "a RELATIVE-OID-IRI";
  S shown(m);
  put_repr(shown, text);
  if ((!text.empty() && text[0] == '/') != absolute)
    return text_of(m, {shown, ": ", name, absolute ? " begins with" : " does not begin with",
                       " a solidus (X.680 34.3, 35.3)"});
  for (std::string_view rest = absolute ? text.substr(1) : text;;) {
    std::size_t slash = rest.find('/');
    std::string_view arc = rest.substr(0, slash);
    if (arc.empty()) return text_of(m, {shown, ": ", name, " has an empty arc (X.680 34.3)"});
    bool digits = std::all_of(arc.begin(), arc.end(), [](char c) { return is_digit(static_cast<unsigned char>(c)); });
    bool label = true;
    for (std::size_t i = 0; i < arc.size();) label = label_character(next_cp(arc, i)) && label;
    S quoted(m);
    put_repr(quoted, arc);
    if (digits && arc.size() > 1 && arc[0] == '0')
      return text_of(m, {shown, ": the arc ", quoted, " has a leading zero (X.680 12.26)"});
    if (!label) return text_of(m, {shown, ": the arc ", quoted, " is not a Unicode label (X.680 12.27)"});
    if (slash == std::string_view::npos) return S(m);
    rest.remove_prefix(slash + 1);
  }
}

// --- X.680 38, 46, 47: the time types ----------------------------------------------------------------------------------

constexpr std::size_t kMaxDecimalDigits = 4300;  // `MAX_DECIMAL_DIGITS`

// A time's text, read from its start by the shapes its notation has.
struct Digits {
  std::string_view t;
  std::size_t at = 0;
  bool number(int width, int &out) {  // exactly `width` digits; nothing taken when they are not there
    if (t.size() - at < static_cast<std::size_t>(width)) return false;
    int v = 0;
    for (int k = 0; k < width; ++k) {
      char c = t[at + static_cast<std::size_t>(k)];
      if (!is_digit(static_cast<unsigned char>(c))) return false;
      v = v * 10 + (c - '0');
    }
    at += static_cast<std::size_t>(width);
    out = v;
    return true;
  }
  bool take(char c) {
    if (at >= t.size() || t[at] != c) return false;
    ++at;
    return true;
  }
  bool fraction() {  // the digits after a decimal sign, at least one
    std::size_t from = at;
    while (at < t.size() && is_digit(static_cast<unsigned char>(t[at]))) ++at;
    return at > from;
  }
  bool done() const { return at == t.size(); }
};
inline bool day_ok(int year, int month, int day) {
  static constexpr int days[] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (month < 1 || month > 12 || day < 1) return false;
  if (month == 2 && day == 29) return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
  return day <= days[month - 1];
}
inline bool clock_ok(int hours, int minutes, int seconds) {  // 24:00:00 ends a day; a 60th second is a leap second's
  if (hours == 24) return minutes == 0 && seconds == 0;
  return hours <= 23 && minutes <= 59 && seconds <= 60;
}
// `Z`, or a `+hhmm` offset, whose minutes a GeneralizedTime may leave out (`brief`): false when it is neither.
inline bool zone(Digits &d, bool brief, bool &within) {
  if (d.take('Z')) return true;
  if (!d.take('+') && !d.take('-')) return false;
  int hours = 0, minutes = 0;
  if (!d.number(2, hours) || (!d.number(2, minutes) && !brief)) return false;
  within = within && hours <= 23 && minutes <= 59;
  return true;
}
inline bool date(Digits &d, int &year, int &month, int &day) {
  return d.number(4, year) && d.take('-') && d.number(2, month) && d.take('-') && d.number(2, day);
}
inline bool clock(Digits &d, int &hours, int &minutes, int &seconds) {
  return d.number(2, hours) && d.take(':') && d.number(2, minutes) && d.take(':') && d.number(2, seconds);
}

// `duration_parts`: the elements a DURATION writes, most significant first; none when the text is not one. Weeks
// alone, or any of the six others in order, those of a day after a `T`; the last alone may have a fraction.
struct DurationPart {
  char designator;
  bool in_day;
  std::string_view digits, fraction;
};
inline V<DurationPart> duration_parts(std::string_view text, Mem *m) {
  V<DurationPart> parts(m), none(m);
  Digits d{text};
  if (!d.take('P')) return none;
  bool in_day = false;
  std::string_view order = "YMWD";
  for (std::size_t next = 0; !d.done();) {
    if (!in_day && d.take('T')) {
      in_day = true;
      order = "HMS";
      next = 0;
      if (d.done()) return none;  // a `T` with no time after it
      continue;
    }
    DurationPart part{'\0', in_day, {}, {}};
    std::size_t from = d.at;
    if (!d.fraction()) return none;
    part.digits = text.substr(from, d.at - from);
    if (d.take('.') || d.take(',')) {
      from = d.at;
      if (!d.fraction()) return none;
      part.fraction = text.substr(from, d.at - from);
    }
    if (d.done()) return none;
    std::size_t place = order.find(text[d.at++], next);
    if (place == std::string_view::npos) return none;
    part.designator = order[place];
    next = place + 1;
    if (part.digits.size() > 1 && part.digits[0] == '0') return none;
    if (!parts.empty() && (!parts.back().fraction.empty() || parts.back().designator == 'W' || part.designator == 'W'))
      return none;
    parts.push_back(part);
  }
  if (in_day && !parts.empty() && parts[0].designator == 'W') return none;
  return parts;
}

// `time_violation`: the one calendar predicate every rail holds a time to.
inline S time_violation(int universal, std::string_view text, Mem *m) {
  S shown(m);
  put_repr(shown, text);
  Digits d{text};
  int year = 0, month = 0, day = 0, hours = 0, minutes = 0, seconds = 0;
  auto answer = [&](std::string_view why) { return text_of(m, {shown, why}); };
  switch (universal) {
    case 23: {  // UTCTime
      bool within = true;
      bool shape = d.number(2, year) && d.number(2, month) && d.number(2, day) && d.number(2, hours) &&
                   d.number(2, minutes);
      if (shape) d.number(2, seconds);
      if (!shape || !zone(d, false, within) || !d.done())
        return answer(" is not YYMMDDhhmm[ss] with Z or a +-hhmm offset (X.680 47.3)");
      year += year < 50 ? 2000 : 1900;
      if (!day_ok(year, month, day) || hours > 23 || minutes > 59 || seconds > 59 || !within)
        return answer(" names no instant of the calendar (X.680 47.3)");
      return S(m);
    }
    case 24: {  // GeneralizedTime
      bool within = true;
      bool shape = d.number(4, year) && d.number(2, month) && d.number(2, day) && d.number(2, hours);
      if (shape && d.number(2, minutes)) d.number(2, seconds);
      if (shape && (d.take('.') || d.take(','))) shape = d.fraction();
      if (shape && !d.done()) shape = zone(d, true, within) && d.done();
      if (!shape) return answer(" is not X.680 46.3's YYYYMMDDhh[mm[ss]][.f][Z|+-hh[mm]]");
      if (!day_ok(year, month, day) || hours > 23 || minutes > 59 || seconds > 59 || !within)
        return answer(" names no instant of the calendar (X.680 46.3)");
      return S(m);
    }
    case 31:  // DATE
      if (!date(d, year, month, day) || !d.done() || !day_ok(year, month, day))
        return answer(" is not a DATE (X.680 38.4.1, YYYY-MM-DD)");
      return S(m);
    case 32:  // TIME-OF-DAY
      if (!clock(d, hours, minutes, seconds) || !d.done() || !clock_ok(hours, minutes, seconds))
        return answer(" is not a TIME-OF-DAY (X.680 38.4.2, hh:mm:ss)");
      return S(m);
    case 33:  // DATE-TIME
      if (!date(d, year, month, day) || !d.take('T') || !clock(d, hours, minutes, seconds) || !d.done() ||
          !day_ok(year, month, day) || !clock_ok(hours, minutes, seconds))
        return answer(" is not a DATE-TIME (X.680 38.4.3, YYYY-MM-DDThh:mm:ss)");
      return S(m);
    case 34: {  // DURATION
      std::size_t length = cp_count(text);
      if (length > kMaxDecimalDigits)
        return text_of(m, {"a DURATION of ", big_of(static_cast<long long>(length), m),
                           " characters is longer than this model holds"});
      if (!duration_parts(text, m).empty()) return S(m);
      shown = repr_cut(text, 80, m);
      return answer(" is not a DURATION (X.680 38.4.4, PnYnMnDTnHnMnS or PnW)");
    }
    default: {
      const char *name = universal_name(universal);
      return text_of(m, {name ? name : "?", ": its value set is built from X.680 38 property settings, which this "
                                            "compiler does not model"});
    }
  }
}

// --- the contents octets X.690 11 makes of a value ---------------------------------------------------------------------

// `encode_integer`: two's complement in the fewest octets (8.3).
inline S integer_octets(std::string_view v, Mem *m) {
  if (!big_neg(v)) {
    S b = mag_octets(v, m);
    if (static_cast<unsigned char>(b[0]) & 0x80) b.insert(b.begin(), '\0');
    return b;
  }
  S b = mag_octets(big_step(big_mag(v), -1, m), m);  // of |v| - 1, each bit the other way
  for (char &c : b) c = static_cast<char>(~static_cast<unsigned char>(c));
  if (!(static_cast<unsigned char>(b[0]) & 0x80)) b.insert(b.begin(), static_cast<char>(0xFF));
  return b;
}
// `encode_real`: a base-10 value in 11.3.2's NR3 form, a base-2 one in 11.3.1's binary form.
inline S real_octets(std::string_view key, Mem *m) {
  RealParts r = real_parts(key);
  S out(m);
  if (!r.finite) {
    if (key == "nan") out.push_back(0x42);
    else if (key == "inf") out.push_back(0x40);
    else if (key == "-inf") out.push_back(0x41);
    else if (key == "-0") out.push_back(0x43);
    return out;
  }
  if (r.base == 10)
    return text_of(m, {"\x03", r.neg ? "-" : "", r.mantissa, ".E", r.exponent == "0" ? "+0" : r.exponent});
  S exponent = integer_octets(r.exponent, m);  // at most two octets for a binary64
  out.push_back(static_cast<char>(0x80 | (r.neg ? 0x40 : 0) | (exponent.size() - 1)));
  out += exponent;
  out += mag_octets(r.mantissa, m);
  return out;
}
// `encode_time_value`: 11.7's and 11.8's one form of a GeneralizedTime and a UTCTime, and 8.26's of the notation 11.9.1
// makes canonical for the others.
inline S time_octets(int universal, std::string_view text, Mem *m) {
  S shown(m);
  put_repr(shown, text);
  auto digits = [](std::string_view s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
  };
  if (universal == 23) {
    if (text.size() != 13 || text.back() != 'Z' || !digits(text.substr(0, 12)))
      throw asn1_error(m, text_of(m, {"DER UTCTime must be YYMMDDHHMMSSZ with seconds present (X.690 11.8.1-11.8.2), "
                                      "got ",
                                      shown}));
  } else if (universal == 24) {
    bool whole = text.size() >= 15 && text.back() == 'Z' && digits(text.substr(0, 14));
    std::string_view fraction = whole ? text.substr(14, text.size() - 15) : std::string_view();
    if (!whole || (!fraction.empty() && (fraction[0] != '.' || !digits(fraction.substr(1)))))
      throw asn1_error(m, text_of(m, {"DER GeneralizedTime must be YYYYMMDDHHMMSS[.f]Z (X.690 11.7.1-11.7.2), got ",
                                      shown}));
    if (!fraction.empty() && fraction.back() == '0')
      throw asn1_error(m, text_of(m, {"DER GeneralizedTime omits trailing fractional zeros and the bare decimal point "
                                      "(X.690 11.7.3), got ",
                                      shown}));
  }
  S problem = time_violation(universal, text, m);
  if (!problem.empty()) throw asn1_error(m, std::move(problem));
  S out(m);
  if (universal == 34) {  // `duration_text` without its P: a full stop before a fraction, no zero element but the last
    V<DurationPart> parts = duration_parts(text, m);
    bool in_day = false;
    for (std::size_t k = 0; k < parts.size(); ++k) {
      const DurationPart &p = parts[k];
      if (p.digits == "0" && k + 1 < parts.size()) continue;
      if (p.in_day && !in_day) out.push_back('T'), in_day = true;
      out += p.digits;
      if (!p.fraction.empty()) out.push_back('.'), out += p.fraction;
      out.push_back(p.designator);
    }
    return out;
  }
  bool separated = universal != 23 && universal != 24;
  for (char c : text)
    if (!separated || (c != '-' && c != ':' && c != 'T')) out.push_back(c);
  return out;
}

}  // namespace bcir::asn1_lower

#endif  // BCIR_ASN1_VALUES_HPP

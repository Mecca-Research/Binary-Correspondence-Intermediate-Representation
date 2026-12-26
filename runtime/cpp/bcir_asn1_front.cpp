//===- bcir_asn1_front.cpp - the ASN.1 front end's lexer, parser and printer (PORT-9, slice 1) -------------------===//
//
// The C ABI over the oracle's `lexer.py` and `parser.py` (`bcir_asn1_parse.hpp`) and `printer.py`
// (`bcir_asn1_print.hpp`): a module read and printed as BCIR writes one, or the refusal's words.
//
//===----------------------------------------------------------------------===//

#include "bcir_asn1_front.h"

#include <cstring>
#include <memory_resource>
#include <new>
#include <string_view>

#include "bcir_asn1_parse.hpp"
#include "bcir_asn1_print.hpp"
#include "bcir_solver.hpp"

using namespace bcir::asn1_front;

extern "C" bcir_af_status bcir_asn1_print_module(const char *text, size_t len, const char *source,
                                                 const bcir_host_allocator *allocator, char *out, size_t cap,
                                                 size_t *out_len) {
  if ((!text && len) || !out_len || (!out && cap)) return BCIR_AF_ERR_ARG;
  if (allocator && !bcir_host_allocator_valid(allocator)) return BCIR_AF_ERR_ARG;
  if (len > BCIR_AF_MAX_BYTES) return BCIR_AF_ERR_SIZE;
  std::string_view src = source ? std::string_view(source) : std::string_view("<asn1>");
  try {
    host_resource up(allocator);
    phase_arena arena(&up);
    V<char32_t> cps(&arena);
    if (!decode_utf8(reinterpret_cast<const unsigned char *>(text), len, cps)) return BCIR_AF_ERR_TEXT;
    S result(&arena);
    bcir_af_status status = BCIR_AF_OK;
    try {
      Lexer lex(cps, src, &arena);
      Parser parser(lex.tokens(), src, &arena, false);
      Module mod = parser.parse_module();
      if (parser.cur().kind != K::End) {
        S msg("unexpected ", &arena);
        put_repr(msg, parser.cur().text);
        msg += " after END";
        parser.fail(msg);
      }
      result = Printer(&arena).module(mod);
    } catch (const Syntax &refused) {
      result = refused.message;
      status = BCIR_AF_ERR_SYNTAX;
    }
    *out_len = result.size();
    if (result.size() >= cap) return result.size() == cap && cap ? (std::memcpy(out, result.data(), cap), status)
                                                                  : BCIR_AF_ERR_CAPACITY;
    std::memcpy(out, result.data(), result.size());
    out[result.size()] = '\0';
    return status;
  } catch (const TooDeep &) {
    return BCIR_AF_ERR_DEPTH;
  } catch (const std::bad_alloc &) {
    return BCIR_AF_ERR_NOMEM;
  } catch (...) {
    return BCIR_AF_ERR_NOMEM;
  }
}

/* IF-13: the driver around osmo-pcu's CSN.1 codec for the live differential (tools/csn1/live.py).
 *
 * BCIR's own code. It is built by hand, never by a gate or CI: it links osmo-pcu's csn1*.c and
 * gsm_rlcmac.c and libosmocore's bitvec.c (GPL-2.0-or-later), fetched by pinned commit and never
 * vendored, and `tools/csn1/live.py prepare` prints the command that builds it.
 *
 * Each input line is "U <hex>" or "D <hex>": an uplink or downlink RLC/MAC control block of 23
 * octets. Each output line is
 *
 *     <decode status> TAB <re-encoded hex, or -> TAB <the decoder's field trace>
 *
 * where the trace is osmo-pcu's own "name = value | " log of every field it decoded (its DCSN1
 * debug output, captured through the logging shim), and the re-encoding is osmo-pcu's encoder over
 * the structure its decoder filled, into a block prefilled with the padding octet 0x2b. */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <osmocom/core/bitvec.h>
#include <osmocom/core/utils.h>

#include "csn1.h"
#include "gsm_rlcmac.h"

FILE *csn1_trace;

const char *get_value_string(const struct value_string *vs, uint32_t val)
{
	for (; vs && vs->str; vs++)
		if (vs->value == val)
			return vs->str;
	return "unknown";
}

void osmo_panic(const char *fmt, ...)
{
	(void)fmt;
	fprintf(stderr, "osmo_panic\n");
	abort();
}

/* bitvec.c's bitvec_unhex calls it; the driver never calls bitvec_unhex */
int osmo_hexparse(const char *str, uint8_t *b, unsigned int max_len)
{
	(void)str;
	(void)b;
	(void)max_len;
	return -1;
}

static int unhex(const char *s, uint8_t *out, size_t n)
{
	size_t i;
	for (i = 0; i < n; i++) {
		unsigned v;
		if (sscanf(s + 2 * i, "%2x", &v) != 1)
			return -1;
		out[i] = (uint8_t)v;
	}
	return s[2 * n] == '\0' || s[2 * n] == '\n' || s[2 * n] == '\r' ? 0 : -1;
}

static void hex(const uint8_t *b, size_t n)
{
	size_t i;
	for (i = 0; i < n; i++)
		printf("%02x", b[i]);
}

int main(void)
{
	char line[256];
	setvbuf(stdout, NULL, _IOLBF, 0);
	while (fgets(line, sizeof line, stdin)) {
		uint8_t in[23], out[23];
		struct bitvec bv = { .cur_bit = 0, .data_len = sizeof in, .data = in };
		struct bitvec ob = { .cur_bit = 0, .data_len = sizeof out, .data = out };
		char *trace = NULL;
		size_t tlen = 0;
		int ret, eret = -1, uplink = line[0] == 'U';
		static RlcMacUplink_t ul;
		static RlcMacDownlink_t dl;

		if ((line[0] != 'U' && line[0] != 'D') || line[1] != ' ' || unhex(line + 2, in, sizeof in)) {
			printf("input\t-\t\n");
			continue;
		}
		csn1_trace = open_memstream(&trace, &tlen);
		memset(&ul, 0, sizeof ul);
		memset(&dl, 0, sizeof dl);
		ret = uplink ? decode_gsm_rlcmac_uplink(&bv, &ul) : decode_gsm_rlcmac_downlink(&bv, &dl);
		fclose(csn1_trace);
		csn1_trace = NULL;
		if (ret >= 0) {
			memset(out, 0x2b, sizeof out);
			eret = uplink ? encode_gsm_rlcmac_uplink(&ob, &ul) : encode_gsm_rlcmac_downlink(&ob, &dl);
		}
		printf("%d\t", ret);
		if (ret >= 0 && eret >= 0)
			hex(out, sizeof out);
		else
			printf("-");
		printf("\t");
		for (size_t i = 0; trace && i < tlen; i++)
			putchar(trace[i] == '\n' || trace[i] == '\t' ? ' ' : trace[i]);
		putchar('\n');
		free(trace);
	}
	return 0;
}

/* IF-9: the certificate workload's checks for BCIR's side (`bcir.compare.certs`).
 *
 * OpenSSL's side reads its own structures and calls `X509_verify`; BCIR's generated DER codec
 * reads the certificate, and these helpers do what remains -- over libcrypto for the signature,
 * so the crypto is the same function on both sides:
 *
 *   cert_tlv(p, n, &tag, &c, &cn)   a TLV's tag number and contents (an attribute value's)
 *   cert_time(s, n, utc, &v)        a UTCTime or GeneralizedTime as YYYYMMDDHHMMSS
 *   cert_small(p, n)                a small INTEGER's two's complement octets as a number
 *   cert_same(...)                  two AlgorithmIdentifiers equal (RFC 5280 4.1.1.2)
 *   cert_tbs(der, n, &tbs, &tn)     the octets the signature covers, as received
 *   cert_verify(spki, sn, oid, on, tbs, tn, sig, gn)
 *                                   1 verified, 0 not, -1 an algorithm or key not checkable
 */
#ifndef BCIR_COMPARE_CERT_CHECK_H
#define BCIR_COMPARE_CERT_CHECK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <openssl/evp.h>
#include <openssl/x509.h>

/* One TLV at p: its tag number (low form), contents and their length; 0, or -1 for none. */
static inline int cert_header(const uint8_t *p, size_t n, unsigned *tag, size_t *head, size_t *len) {
  size_t k, i, v = 0;
  if (n < 2u || (p[0] & 0x1Fu) == 0x1Fu) return -1;
  *tag = p[0] & 0x1Fu;
  if (p[1] < 0x80u) {
    *head = 2u;
    *len = p[1];
  } else {
    k = p[1] & 0x7Fu;
    if (k == 0u || k > 4u || n < 2u + k) return -1;
    for (i = 0; i < k; i++) v = (v << 8) | p[2u + i];
    *head = 2u + k;
    *len = v;
  }
  return *len <= n - *head ? 0 : -1;
}

static inline int cert_tlv(const uint8_t *p, size_t n, unsigned *tag, const uint8_t **c, size_t *cn) {
  size_t head, len;
  if (cert_header(p, n, tag, &head, &len) != 0) return -1;
  *c = p + head;
  *cn = len;
  return 0;
}

static inline int cert_digits(const uint8_t *s, size_t n, uint64_t *v) {
  size_t i;
  *v = 0;
  for (i = 0; i < n; i++) {
    if (s[i] < '0' || s[i] > '9') return -1;
    *v = *v * 10u + (uint64_t)(s[i] - '0');
  }
  return 0;
}

/* RFC 5280 4.1.2.5: UTCTime YYMMDDHHMMSSZ (YY below 50 the 2000s), GeneralizedTime
 * YYYYMMDDHHMMSSZ. */
static inline int cert_time(const uint8_t *s, size_t n, int utc, uint64_t *v) {
  uint64_t yy;
  if (utc) {
    if (n != 13u || s[12] != 'Z' || cert_digits(s, 12, v) != 0) return -1;
    yy = *v / 10000000000ULL;
    *v += (yy >= 50u ? 1900u : 2000u) * 10000000000ULL;
    return 0;
  }
  if (n != 15u || s[14] != 'Z') return -1;
  return cert_digits(s, 14, v);
}

static inline int64_t cert_small(const uint8_t *p, size_t n) {
  int64_t v;
  size_t i;
  if (n == 0u || n > 8u) return 0;
  v = (p[0] & 0x80u) ? -1 : 0;
  for (i = 0; i < n; i++) v = (int64_t)(((uint64_t)v << 8) | p[i]);
  return v;
}

static inline int cert_same(const uint8_t *a, size_t an, int ahas, const uint8_t *ap, size_t apn,
                     const uint8_t *b, size_t bn, int bhas, const uint8_t *bp, size_t bpn) {
  if (an != bn || memcmp(a, b, an) != 0 || !ahas != !bhas) return 0;
  return !ahas || (apn == bpn && memcmp(ap, bp, apn) == 0);
}

/* The TBSCertificate as received: the first element of the outer SEQUENCE, header and all. */
static inline int cert_tbs(const uint8_t *der, size_t n, const uint8_t **tbs, size_t *tn) {
  unsigned tag;
  size_t head, len, ihead, ilen;
  if (cert_header(der, n, &tag, &head, &len) != 0 || der[0] != 0x30u) return -1;
  if (cert_header(der + head, len, &tag, &ihead, &ilen) != 0 || der[head] != 0x30u) return -1;
  *tbs = der + head;
  *tn = ihead + ilen;
  return 0;
}

/* The signature algorithm, by its OBJECT IDENTIFIER's contents octets. */
static inline const EVP_MD *cert_md(const uint8_t *oid, size_t n) {
  static const struct {
    const char *der;
    size_t n;
    const EVP_MD *(*md)(void);
  } known[] = {
      {"\x2a\x86\x48\x86\xf7\x0d\x01\x01\x05", 9, EVP_sha1},   /* sha1WithRSAEncryption */
      {"\x2a\x86\x48\x86\xf7\x0d\x01\x01\x0e", 9, EVP_sha224}, /* sha224WithRSAEncryption */
      {"\x2a\x86\x48\x86\xf7\x0d\x01\x01\x0b", 9, EVP_sha256}, /* sha256WithRSAEncryption */
      {"\x2a\x86\x48\x86\xf7\x0d\x01\x01\x0c", 9, EVP_sha384}, /* sha384WithRSAEncryption */
      {"\x2a\x86\x48\x86\xf7\x0d\x01\x01\x0d", 9, EVP_sha512}, /* sha512WithRSAEncryption */
      {"\x2a\x86\x48\xce\x3d\x04\x01", 7, EVP_sha1},           /* ecdsa-with-SHA1 */
      {"\x2a\x86\x48\xce\x3d\x04\x03\x01", 8, EVP_sha224},     /* ecdsa-with-SHA224 */
      {"\x2a\x86\x48\xce\x3d\x04\x03\x02", 8, EVP_sha256},     /* ecdsa-with-SHA256 */
      {"\x2a\x86\x48\xce\x3d\x04\x03\x03", 8, EVP_sha384},     /* ecdsa-with-SHA384 */
      {"\x2a\x86\x48\xce\x3d\x04\x03\x04", 8, EVP_sha512},     /* ecdsa-with-SHA512 */
  };
  size_t i;
  for (i = 0; i < sizeof known / sizeof known[0]; i++)
    if (known[i].n == n && memcmp(known[i].der, oid, n) == 0) return known[i].md();
  return NULL;
}

static inline int cert_verify(const uint8_t *spki, size_t sn, const uint8_t *oid, size_t on,
                       const uint8_t *tbs, size_t tn, const uint8_t *sig, size_t gn) {
  const EVP_MD *md = cert_md(oid, on);
  const unsigned char *p = spki;
  EVP_PKEY *key;
  EVP_MD_CTX *ctx;
  int r = -1;
  if (!md) return -1;
  key = d2i_PUBKEY(NULL, &p, (long)sn);
  if (!key) return -1;
  ctx = EVP_MD_CTX_new();
  if (ctx && EVP_DigestVerifyInit(ctx, NULL, md, NULL, key) > 0) {
    r = EVP_DigestVerify(ctx, sig, gn, tbs, tn);
    r = r < 0 ? -1 : r;
  }
  EVP_MD_CTX_free(ctx);
  EVP_PKEY_free(key);
  return r;
}

#endif

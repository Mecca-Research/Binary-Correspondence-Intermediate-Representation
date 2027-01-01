/* IF-9: the ITS workload's verification, the same for every codec that runs it.
 *
 * A secured message's signature (ECDSA over NIST P-256 with SHA-256, ETSI TS 103 097 V1.1.1) is
 * checked here, by OpenSSL's libcrypto, for whichever codec decoded the message: the codec's own
 * work is its decode, and the crypto is one function both sides call with the same arguments --
 * the signer's compressed point, the octets the signature covers, and r and s.
 *
 *   its_verify(point, tbs, n, r, s)   1 verified, 0 a signature that does not verify, -1 a key or
 *                                     signature OpenSSL refuses to build
 */
#ifndef BCIR_COMPARE_ITS_VERIFY_H
#define BCIR_COMPARE_ITS_VERIFY_H

#include <stddef.h>
#include <stdint.h>

#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/ecdsa.h>
#include <openssl/evp.h>
#include <openssl/params.h>

static int its_verify(const uint8_t point[33], const uint8_t *tbs, size_t n, const uint8_t r[32],
                      const uint8_t s[32]) {
  uint8_t digest[32], der[80], *at = der;
  unsigned dlen = 0;
  int ok = -1, slen;
  EVP_PKEY *key = NULL;
  EVP_PKEY_CTX *build = NULL, *check = NULL;
  ECDSA_SIG *sig = NULL;
  BIGNUM *br = NULL, *bs = NULL;
  OSSL_PARAM params[3];
  params[0] = OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME, (char *)"prime256v1", 0);
  params[1] = OSSL_PARAM_construct_octet_string(OSSL_PKEY_PARAM_PUB_KEY, (void *)point, 33);
  params[2] = OSSL_PARAM_construct_end();
  if (!EVP_Digest(tbs, n, digest, &dlen, EVP_sha256(), NULL) || dlen != 32u) return -1;
  build = EVP_PKEY_CTX_new_from_name(NULL, "EC", NULL);
  if (!build || EVP_PKEY_fromdata_init(build) <= 0 ||
      EVP_PKEY_fromdata(build, &key, EVP_PKEY_PUBLIC_KEY, params) <= 0)
    goto done;
  sig = ECDSA_SIG_new();
  br = BN_bin2bn(r, 32, NULL);
  bs = BN_bin2bn(s, 32, NULL);
  if (!sig || !br || !bs || !ECDSA_SIG_set0(sig, br, bs)) goto done;
  br = bs = NULL; /* the signature owns them now */
  slen = i2d_ECDSA_SIG(sig, &at);
  if (slen <= 0) goto done;
  check = EVP_PKEY_CTX_new(key, NULL);
  if (!check || EVP_PKEY_verify_init(check) <= 0) goto done;
  ok = EVP_PKEY_verify(check, der, (size_t)slen, digest, 32) == 1 ? 1 : 0;
done:
  BN_free(br);
  BN_free(bs);
  ECDSA_SIG_free(sig);
  EVP_PKEY_CTX_free(check);
  EVP_PKEY_CTX_free(build);
  EVP_PKEY_free(key);
  return ok;
}

#endif

# Histórico da migração Deep ++ — daltoolboxdp

## Autoencoder denso (2026-11-27)

- `autoenc_e` e `autoenc_ed` passaram a construir as classes públicas de `pydaltoolboxdp`.
- Foi criado um helper único e cacheado para importação via `reticulate`.
- A comparação direta Python↔R confirmou loss, latente e reconstrução a `1e-7`.
- `inst/python/autoenc.py` foi removido após a validação; os backends das famílias ainda não
  migradas permanecem intactos.
- O pacote foi construído e verificado localmente; houve somente o warning conhecido de `.Rd`.

## Denoising (2026-11-27)

- `autoenc_denoise_e/ed` passaram a usar `AutoencDenoiseE/Ed` do pacote Python público.
- Os gates legado↔novo e Python↔R foram exatos a `1e-7`.
- `inst/python/autoenc_denoise.py` foi removido após a validação.
- As assinaturas `.Rd` desta família foram alinhadas ao código; as demais permanecem no backlog.

# Histórico da migração Deep ++ — daltoolboxdp

## Fundação

- Título e descrição passaram a adotar **Deep ++** e um helper central com diagnóstico
  importa `pydaltoolboxdp` via `reticulate`.
- O build 1.3.767 passou em instalação, carga, análise de código e exemplos; permaneceu
  apenas o warning conhecido das assinaturas `.Rd` das famílias ainda não migradas.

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

## Conv1D (2026-11-27)

- `autoenc_conv_e/ed` passaram a usar `AutoencConvE/Ed` do pacote Python público.
- O gate legado↔novo foi bit a bit e o gate Python↔R foi exato a `1e-7`.
- `inst/python/autoenc_conv.py` foi removido somente depois dos dois gates verdes.
- As assinaturas `.Rd` desta família foram alinhadas ao código; as demais permanecem no backlog.
- Os exemplos R foram alinhados aos pares Python em arquitetura, seed, épocas, batch e métricas
  e executados com a distribuição pública `pydaltoolboxdp==0.1.0` instalada localmente.

## LSTM (2026-11-27)

- `autoenc_lstm_e/ed` passaram a usar `AutoencLstmE/Ed` do pacote Python público.
- O gate legado↔novo foi bit a bit e o gate Python↔R foi exato a `1e-7` para encode e
  encode-decode; `inst/python/autoenc_lstm.py` foi removido somente depois dos gates.
- As assinaturas `.Rd` da família foram alinhadas e os exemplos R/Python 04/14 foram
  executados com arquitetura, seed, épocas, batch e métricas idênticos.

## Stacked (2026-11-27)

- `autoenc_stacked_e/ed` passaram a usar `AutoencStackedE/Ed` do pacote Python público.
- O gate legado↔novo foi bit a bit e o gate Python↔R foi exato a `1e-7` para encode e
  encode-decode; `inst/python/autoenc_stacked.py` foi removido somente depois dos gates.
- As assinaturas `.Rd` foram alinhadas e os exemplos R/Python 05/15 foram executados com
  arquitetura, seed, épocas, batch e métricas idênticos.

## VAE e AAE — autoencoders concluídos (2026-11-27)

- `autoenc_variational_e/ed` e `autoenc_adv_e/ed` passaram a usar as quatro classes públicas
  de `pydaltoolboxdp`; os gates Python↔R foram exatos a `1e-7`.
- Os backends `autoenc_variational.py` e `autoenc_adv.py` foram removidos somente após os
  gates legado↔novo e da ponte ficarem verdes.
- As assinaturas `.Rd` foram alinhadas e os exemplos R/Python 06/16 e 07/17 foram executados
  com arquitetura, seed, épocas, batch e métricas MSE/R² idênticos.
- A dependência Python 0.3.1 foi publicada no PyPI e reinstalada sem cache; os adaptadores R
  permaneceram validados por instalação local e pelos gates reticulate.

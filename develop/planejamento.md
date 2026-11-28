# Migração Deep ++ — daltoolboxdp

Este pacote R preserva os contratos S3 e delega a implementação Python pública ao
`pydaltoolboxdp` por `reticulate`. A migração ocorre família por família; nenhum backend
embarcado é removido antes dos gates legado↔novo e Python direto↔R ficarem verdes.

## Pendente

- integrar/publicar o marco Harbinger Deep somente após autorização explícita; os exemplos
  concretos já vivem neste pacote e as classes Python em pydaltoolboxdp.

Os exemplos concretos Deep ++ ficam em `daltoolboxdp` e `pydaltoolboxdp`. Se forem encontrados
em daltoolbox, tspredit ou harbinger, serão transferidos no marco da respectiva família.

As famílias previstas foram migradas e `inst/python` ficou vazio. Novas implementações
Python devem nascer em `pydaltoolboxdp`, mantendo aqui somente adaptadores reticulate.

Não publicar, commitar ou fazer push sem autorização explícita do Eduardo.

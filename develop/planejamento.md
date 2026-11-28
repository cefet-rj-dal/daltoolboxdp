# Migração Deep ++ — daltoolboxdp

Este pacote R preserva os contratos S3 e delega a implementação Python pública ao
`pydaltoolboxdp` por `reticulate`. A migração ocorre família por família; nenhum backend
embarcado é removido antes dos gates legado↔novo e Python direto↔R ficarem verdes.

## Pendente

- migrar `autoenc_stacked_e/ed` como próximo corte;
- migrar os demais autoencoders, modelos tabulares e temporais;
- remover as APIs scikit redundantes já existentes em daltoolbox/pydaltoolbox;
- terminar com `inst/python` vazio e removido.

Os exemplos concretos Deep ++ ficam em `daltoolboxdp` e `pydaltoolboxdp`. Se forem encontrados
em daltoolbox, tspredit ou harbinger, serão transferidos no marco da respectiva família.

Cada família deve corrigir sua própria documentação `.Rd` durante a migração, sem uma
alteração global antecipada que misture escopos.

Não publicar, commitar ou fazer push sem autorização explícita do Eduardo.

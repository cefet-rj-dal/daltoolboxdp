# Migração Deep ++ — daltoolboxdp

Este pacote R preserva os contratos S3 e delega a implementação Python pública ao
`pydaltoolboxdp` por `reticulate`. A migração ocorre família por família; nenhum backend
embarcado é removido antes dos gates legado↔novo e Python direto↔R ficarem verdes.

## Estado

- ✅ título e descrição adotam **Deep ++**;
- ✅ helper central importa `pydaltoolboxdp` com diagnóstico de instalação;
- ✅ `autoenc_e/autoenc_ed` usam `AutoencE/AutoencEd` e têm paridade exata a `1e-7`;
- ✅ `inst/python/autoenc.py` removido depois da validação;
- ✅ `autoenc_denoise_e/ed` migrados, documentados e validados a `1e-7`;
- 🔜 migrar `autoenc_conv_e/ed`;
- ⬜ migrar os demais autoencoders, modelos tabulares e temporais;
- ⬜ remover as APIs scikit redundantes já existentes em daltoolbox/pydaltoolbox;
- ⬜ terminar com `inst/python` vazio e removido.

Os exemplos concretos Deep ++ ficam em `daltoolboxdp` e `pydaltoolboxdp`. Se forem encontrados
em daltoolbox, tspredit ou harbinger, serão transferidos no marco da respectiva família.

## Validação

O build 1.3.767 e o `R CMD check --no-manual` passaram em instalação, carga, análise de código
e exemplos. Resta um warning de documentação: várias assinaturas `.Rd` antigas divergem dos
defaults atuais do código R. Cada família deve corrigir sua documentação durante a migração,
sem uma alteração global antecipada que misture escopos.

Não publicar, commitar ou fazer push sem autorização explícita do Eduardo.

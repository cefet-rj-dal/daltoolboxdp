# Migração Deep ++ — daltoolboxdp

Este pacote R preserva os contratos S3 e delega a implementação Python pública ao
`pydaltoolboxdp` por `reticulate`. Nenhum backend Python é embarcado: novas implementações
nascem em `pydaltoolboxdp` e aqui entram apenas adaptadores finos.

Não há itens de migração pendentes: as famílias Deep ++ e os 7 modelos pós-`1.0.0`
(`ts_gru`, `ts_tcn`, `ts_nbeats`, `ts_patchtst`, `torch_tab_resnet`, `torch_tab_fttransformer`,
`han_tranad`) foram migrados, `inst/python` foi removido e o pacote está em `1.10.717`
pareado com `pydaltoolboxdp 1.7.707`. Ver `historico.md`.

## Padrão de entrega — novo adaptador Deep ++

A cada modelo novo em `pydaltoolboxdp`, adicionar aqui o adaptador S3 fino (`fit` / `predict` /
`encode` / `detect` conforme a família) via `reticulate`, com documentação `.Rd` regenerada por
`roxygen2::roxygenise()`, `NAMESPACE` e `DESCRIPTION` atualizados (versão no padrão Boeing e
mínimo de `pydaltoolboxdp`), gate `reticulate` exato a `1e-7` em `develop/parity/`, testes
`testthat`, exemplos R pareados e `R CMD check` limpo.

## Regras permanentes

- Os exemplos concretos Deep ++ ficam em `daltoolboxdp` e `pydaltoolboxdp`; se aparecerem em
  `daltoolbox`, `tspredit` ou `harbinger`, são transferidos no marco da respectiva família.
- Implementações Python nascem em `pydaltoolboxdp`; aqui ficam apenas adaptadores `reticulate`.
- Bug em qualquer lado: localizar nos dois; pedir confirmação antes de corrigir.
- Mesma entrada/split/seed nos dois lados; gate exato a `1e-7`, com evidência.
- **Autoridade de documentação e paridade:** a documentação normativa de paridade
  (`../../pydaltoolbox/develop/parity.md` + `../../pydaltoolboxdp/develop/parity.md`) e de
  documentação/auditoria (`../../pydaltoolboxdp/develop/documentation_authority.md`) é governada
  pela versão em Python.
- **Versionamento conduzido pelo Python (Boeing):** o pacote Python (`pydaltoolboxdp`) lidera a
  sequência Boeing (sempre ao menos uma sequência à frente do R, salvo quando já adiante). A cada
  atualização do R no CRAN, a versão R sobe para igualar a versão Python vigente; o próximo avanço
  volta a iniciar no Python.
- Não publicar, commitar ou fazer push sem autorização explícita do Eduardo.

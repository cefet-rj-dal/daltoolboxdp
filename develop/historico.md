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

## Classificação e regressão (2026-11-27)

- `skcla_gb`, `torch_cla_mlp` e `torch_reg_mlp` passaram a delegar às classes públicas de
  `pydaltoolboxdp`; os gates reticulate foram exatos a `1e-7` e os backends foram removidos.
- As APIs scikit redundantes e os scripts `skimb_*` órfãos também foram removidos, deixando
  seus equivalentes nos pacotes-base.

## Séries temporais e fim de `inst/python` (2026-11-28)

- `torch_ts_mlp`, `ts_conv1d` e `ts_lstm` passaram a construir `TorchTsMlp`, `TsConv1D` e
  `TsLstm` do `pydaltoolboxdp>=0.5.0`.
- O gate conjunto cobriu loss, previsão one-step e multi-step e foi exato a `1e-7`; os três
  backends legados foram removidos somente depois dessa validação.
- As assinaturas `.Rd` foram regeneradas, os três exemplos multivariados Deep ++ foram
  transferidos do tspredit e `inst/python` ficou vazio.
- `R CMD check` terminou com status OK usando a árvore Python local. Após autorização, os
  três repositórios receberam commit, `pull --rebase` e push para `main`.
- O pacote foi instalado de `cefet-rj-dal/daltoolboxdp@main` em biblioteca R isolada; o
  smoke test carregou a versão 1.3.767 e executou `torch_ts_mlp` via reticulate contra o
  `pydaltoolboxdp==0.5.0` instalado do PyPI, produzindo previsões finitas.

## Exemplos Harbinger Deep (2026-11-28)

- Recebidos do harbinger 12 exemplos concretos Deep ++: dois `hanr_ml` com LSTM/Conv1D,
  sete variantes de `han_autoencoder` e três variantes de `hcp_waypoint`.
- Foram preservados Rmd, Markdown renderizado, scripts R e figuras; as URLs de seed passaram
  a apontar para este repositório. `harbinger` permaneceu como dependência sugerida.
- Os contratos genéricos `han_autoencoder()` e `hcp_waypoint()` continuam no harbinger;
  os autoencoders concretos permanecem nos adaptadores deste pacote e a implementação das
  duas orquestrações Python passou a viver em `pydaltoolboxdp>=0.6.0`.

## Reestruturação de notebooks e validação final (2026-11-28)

- As 54 fontes foram consolidadas de `Rmd/` para `notebooks/` sem perda; referências e
  índices foram atualizados, e `notebooks/conversor.R` regenerou Markdown, scripts R e
  figuras sob `examples/`.
- A inspeção estrita encontrou e corrigiu argumentos inteiros nos notebooks temporais; a
  regeneração final ficou sem blocos `## Error`, traceback ou links quebrados.
- Os 45 exemplos concretos R foram mapeados aos 36 notebooks Python. Nos eventos, os três
  notebooks Python agregam explicitamente as mesmas 12 configurações dos 12 exemplos R.
- Foram removidos 41 `.docx` obsoletos das seis árvores `examples/**/doc`, depois de
  confirmar que o conversor e os índices não os consomem. Os arquivos são recuperáveis
  pelo Git.
- A auditoria confirmou zero `source_python`, `system.file(..., "python", ...)` e arquivos
  sob `inst/python`. A implementação continua exclusivamente no pacote Python público.
- O pacote foi construído novamente do estado final e passou em `R CMD check --no-manual`
  com status OK numa biblioteca isolada, usando a wheel 0.6.0 em venv CPU. Todos os gates
  reticulate passaram a `1e-7`.
- `pydaltoolboxdp==0.6.0` foi publicado no PyPI com autorização explícita e reinstalado sem
  cache a partir do índice público. O worktree R foi integrado após revisão dos exemplos,
  índices, artefatos e documentação de compatibilidade.
- Removidos do rastreamento Git os artefatos de build `daltoolboxdp_1.3.767.tar.gz` e
  `daltoolboxdp.Rcheck/`, adicionando `*.tar.gz` e `*.Rcheck/` ao `.gitignore`.

## Aprendizado incremental (`incremental = TRUE`) — 1.3.787 (2026-12-04)

- Atualizadas as 20 classes R (`autoenc_*`, `skcla_gb`, `torch_cla_mlp`, `torch_reg_mlp`,
  `torch_ts_mlp`, `ts_conv1d`, `ts_lstm`) para expor o parâmetro `incremental = TRUE`
  (padrão), repassando-o para `pydaltoolboxdp >= 1.0.737`: `TRUE` preserva pesos/árvores
  entre chamadas consecutivas de `fit()`, enquanto `FALSE` reinicializa o modelo do zero.
- Atualizado `DESCRIPTION` (`Version: 1.3.787`, `pydaltoolboxdp >= 1.0.737`) e regenerada
  toda a documentação `man/*.Rd` via `roxygen2::roxygenise()`.
- Criados e renderizados 5 exemplos pareados com `pydaltoolboxdp` demonstrando aprendizado
  incremental (`autoencoder/23`, `classification/06`, `classification/09`, `regression/04` e
  `timeseries/23`), com atualização dos `README.Rmd` / `README.md` correspondentes.
- Adicionados testes unitários em `tests/testthat/test-incremental.R` validando
  `incremental = TRUE` vs `incremental = FALSE` via `reticulate` em autoencoders,
  classificadores PyTorch e scikit-learn (`skcla_gb`), regressor PyTorch e `ts_lstm`.
- Alterações enviadas ao GitHub, pacote reinstalado localmente via GitHub e validado com
  `testthat` sobre `pydaltoolboxdp 1.0.737`.

## GRU (`ts_gru`) — 1.4.707 (2026-12-04)

- Adicionado o adaptador S3 fino `ts_gru()` (`do_fit.ts_gru`, `do_predict.ts_gru`) em
  `R/ts_gru.R`, delegando via `reticulate` para `pydaltoolboxdp::TsGru` com suporte a
  `incremental = TRUE` (padrão), múltiplas camadas, dropout, bidirecionalidade e cabeça densa.
- Atualizado `DESCRIPTION` (`Version: 1.4.707`, `pydaltoolboxdp >= 1.1.707`) e regenerados
  `NAMESPACE` e `man/ts_gru.Rd` via `roxygen2::roxygenise()`.
- Atualizado o gate `develop/parity/timeseries_reticulate.R` (paridade exata a `1e-7`) e
  `tests/testthat/test-incremental.R` (21/21 PASS).
- Criados e renderizados os exemplos pareados `notebooks/timeseries/14_ts_gru.Rmd` e
  `notebooks/multivariate/19-stock-close-gru-regression.Rmd` (além dos `README.Rmd` / `README.md`).
- Corrigido também o `@param incremental` faltante em `R/autoenc_conv_ed.R` e regenerado
  `man/autoenc_conv_ed.Rd`; `R CMD check --no-manual` concluiu com status OK (0 warnings).
  Alterações integradas em `origin/main` com autorização explícita.

## TCN (`ts_tcn`) — 1.5.707 (2026-12-04)

- Adicionado o adaptador S3 fino `ts_tcn()` (`do_fit.ts_tcn`, `do_predict.ts_tcn`) em
  `R/ts_tcn.R`, delegando via `reticulate` para `pydaltoolboxdp::TsTcn` com convoluções
  causais dilatadas, blocos residuais e `incremental = TRUE` (padrão).
- Atualizado `DESCRIPTION` (`Version: 1.5.707`, `pydaltoolboxdp >= 1.2.707`) e regenerados
  `NAMESPACE` e `man/ts_tcn.Rd` via `roxygen2::roxygenise()`.
- Atualizado o gate `develop/parity/timeseries_reticulate.R` (paridade exata a `1e-7`) e
  `tests/testthat/test-incremental.R` (24/24 PASS).
- Criados e renderizados os exemplos pareados `notebooks/timeseries/15_ts_tcn.Rmd` e
  `notebooks/multivariate/20-stock-close-tcn-regression.Rmd` (além dos `README.Rmd` / `README.md`).
- `R CMD check --no-manual` concluiu com status OK (0 warnings). Alterações integradas em
  `origin/main` com autorização explícita.

## N-BEATS (`ts_nbeats`) — 1.6.707 (2026-12-04)

- Adicionado o adaptador S3 fino `ts_nbeats()` (`do_fit.ts_nbeats`, `do_predict.ts_nbeats`) em
  `R/ts_nbeats.R`, delegando via `reticulate` para `pydaltoolboxdp::TsNbeats` com pilhas
  genéricas e interpretáveis (`trend`/`seasonality`), `share_weights` e `incremental = TRUE`.
- Atualizado `DESCRIPTION` (`Version: 1.6.707`, `pydaltoolboxdp >= 1.3.707`) e regenerados
  `NAMESPACE` e `man/ts_nbeats.Rd` via `roxygen2::roxygenise()`.
- Atualizado o gate `develop/parity/timeseries_reticulate.R` (paridade exata a `1e-7`) e
  `tests/testthat/test-incremental.R` (27/27 PASS).
- Criados e renderizados os exemplos pareados `notebooks/timeseries/16_ts_nbeats.Rmd` e
  `notebooks/multivariate/21-stock-close-nbeats-regression.Rmd` (além dos `README.Rmd` / `README.md`).
- `R CMD check --no-manual` concluiu com status OK (0 warnings). Alterações integradas em
  `origin/main` com autorização explícita.

## PatchTST (`ts_patchtst`) — 1.7.707 (2026-12-05)

- Adicionado o adaptador S3 fino `ts_patchtst()` (`do_fit.ts_patchtst`, `do_predict.ts_patchtst`)
  em `R/ts_patchtst.R`, delegando via `reticulate` para `pydaltoolboxdp::TsPatchTst` com patches
  temporais, independência de canais e `incremental = TRUE` (padrão).
- Atualizado `DESCRIPTION` (`Version: 1.7.707`, `pydaltoolboxdp >= 1.4.707`) e regenerados
  `NAMESPACE` e `man/ts_patchtst.Rd` via `roxygen2::roxygenise()`.
- Atualizado o gate `develop/parity/timeseries_reticulate.R` (paridade exata a `1e-7`) e
  `tests/testthat/test-incremental.R` (30/30 PASS).
- Criados e renderizados os exemplos pareados `notebooks/timeseries/17_ts_patchtst.Rmd` e
  `notebooks/multivariate/22-stock-close-patchtst-regression.Rmd` (além dos `README.Rmd` / `README.md`).
- `R CMD check --no-manual` concluiu com status OK (0 warnings). Alterações integradas em
  `origin/main` com autorização explícita.

## Tabular ResNet (`torch_tab_resnet`) — 1.8.707 (2026-12-05)

- Adicionado o adaptador S3 fino `torch_tab_resnet()` (`fit.torch_tab_resnet`,
  `predict.torch_tab_resnet`) em `R/torch_tab_resnet.R`, especializando `classification` quando
  `slevels` é informado e `regression` quando `slevels = NULL`, delegando via `reticulate` para
  `pydaltoolboxdp::TorchTabResnet` com `incremental = TRUE` (padrão).
- Atualizado `DESCRIPTION` (`Version: 1.8.707`, `pydaltoolboxdp >= 1.5.707`) e regenerados
  `NAMESPACE` e `man/torch_tab_resnet.Rd` via `roxygen2::roxygenise()`.
- Atualizado o gate `develop/parity/supervised_reticulate.R` (paridade exata a `1e-7` em
  classificação e regressão) e `tests/testthat/test-incremental.R` (34/34 PASS).
- Criados e renderizados os exemplos pareados `notebooks/classification/10_torch_tab_resnet.Rmd`
  e `notebooks/regression/05_torch_tab_resnet.Rmd` (além dos `README.Rmd` / `README.md`).
- `R CMD check --no-manual` concluiu com status OK (0 warnings). Alterações integradas em
  `origin/main` com autorização explícita.

## Tabular FT-Transformer (`torch_tab_fttransformer`) — 1.9.707 (2026-12-05)

- Adicionado o adaptador S3 fino `torch_tab_fttransformer()` (`fit.torch_tab_fttransformer`,
  `predict.torch_tab_fttransformer`) em `R/torch_tab_fttransformer.R`, especializando
  `classification` quando `slevels` é informado e `regression` quando `slevels = NULL`,
  delegando via `reticulate` para `pydaltoolboxdp::TorchTabFtTransformer` com suporte a dados
  mistos (numéricos + categóricos) e `incremental = TRUE` (padrão).
- Atualizado `DESCRIPTION` (`Version: 1.9.707`, `pydaltoolboxdp >= 1.6.707`) e regenerados
  `NAMESPACE` e `man/torch_tab_fttransformer.Rd` via `roxygen2::roxygenise()`.
- Atualizado o gate `develop/parity/supervised_reticulate.R` (paridade exata a `1e-7` em
  classificação e regressão mistas) e `tests/testthat/test-incremental.R` (38/38 PASS).
- Criados e renderizados os exemplos pareados `notebooks/classification/11_torch_tab_fttransformer.Rmd`
  e `notebooks/regression/06_torch_tab_fttransformer.Rmd` (além dos `README.Rmd` / `README.md`).
- `R CMD check --no-manual` concluiu com status OK (0 warnings). Alterações integradas em
  `origin/main` com autorização explícita.

## TranAD (`han_tranad`) — 1.10.707 (2026-12-05)

- Adicionado o adaptador S3 fino `han_tranad()` (`fit.han_tranad`, `detect.han_tranad`
  registrado em `harbinger::detect`) em `R/han_tranad.R`, delegando via `reticulate` para
  `pydaltoolboxdp::HanTranAd` com reconstrução Transformer em duas fases condicionada ao foco
  de erro e `incremental = TRUE` (padrão).
- Atualizado `DESCRIPTION` (`Version: 1.10.707`, `Suggests: harbinger`, `pydaltoolboxdp >=
  1.7.707`) e regenerados `NAMESPACE` e `man/han_tranad.Rd` via `roxygen2::roxygenise()`.
- Criado o gate `develop/parity/tranad_reticulate.R` (paridade exata a `1e-7` em loss,
  resíduos, limiar e eventos) e atualizado `tests/testthat/test-incremental.R` (41/41 PASS).
- Criado e renderizado o exemplo pareado `notebooks/anomalies/87-transformer-han_tranad.Rmd`
  (além de `notebooks/anomalies/README.Rmd` / `README.md`).
- `R CMD check --no-manual` concluiu com status OK (0 warnings). Alterações integradas em
  `origin/main` com autorização explícita.

## Padrão de instalação `pak` e matriz de compatibilidade (2026-12-05)

- Migrado o padrão de instalação a partir do GitHub de `devtools` para `pak`: `pak::pak(...)`
  em `README.Rmd` / `README.md` (commit `1376b9e`) e `pak::local_install(dependencies = TRUE)`
  em `package.R` (commit `0ad29b4`).
- Atualizada a matriz de compatibilidade R↔Python no `README` (0.5.x → `pydaltoolboxdp 1.7.707`
  ↔ `daltoolboxdp 1.10.717`), incluindo os 7 modelos pós-`1.0.0` e `incremental = TRUE`, além
  das descrições das coleções de exemplos.
- `R CMD check --as-cran` (R 4.5.0, Windows) concluiu com status OK, sem ERROR nem WARNING;
  NOTE residual apenas de prazo de submissão ao CRAN (`Days since last update`).
- `develop/planejamento.md` enxugado para o padrão de entrega de adaptadores e as regras
  permanentes, sem itens de migração pendentes.

# cls.u-net

**Nowcasting por aprendizado profundo (25.u-net)**: previsão de curtíssimo prazo da precipitação de radar, de +10 a +60 min, a partir dos CAPPIs do 27.nowcast.

É a fase de DL do nowcasting do CLSim (`ncDeepLearning_UNet_v1.docx`, issues #228–#233). Ela compara **três backends nas mesmas condições**, isto é, mesmo manifesto de janelas, mesmo conjunto de teste e mesmas métricas:

| Backend | Modelo | Situação |
|---|---|---|
| `pytorch` | modelo próprio ICEA-Google, inspirado no MetNet (U-Net residual, condicionada ao lead, saída em classes de dBZ) | ativo |
| `rainnet` | RainNet v1.0 (porte PyTorch do original Keras, MIT) | ativo |
| `smaat` | SmaAt-UNet | **arquivado desde 2026-11**: não superou a persistência, e não tem licença (com partes derivadas de GPL). Ainda pode ser treinado à mão (`untTrain -b smaat`), mas não roda em operação |

A arquitetura definitiva só será escolhida depois dessa avaliação (e então reescrita sem o código de terceiros). O projeto **espelha o 25.oflow** (fase de fluxo óptico) de propósito: mesmas convenções, mesmo contrato de backend, mesmo runner, mesmas chaves no `verify.json` e mesmo esquema de GIFs e cron.

**A entrada é o 27.nowcast, só para leitura**: as tabelas `cappi_products`, `sequences` e `radar_sites` do `catalog.db` compartilhado (aberto com `mode=ro`) e os CAPPIs `.npy` (float32 em dBZ; −9999 = fora da cobertura, um pixel inválido, excluído de perdas e métricas; −32 = coberto, sem eco). `nwc250v2` tem 500² px e `nwc400v2` 600² px, ambos a 1 km/px.

O projeto tem dois ciclos, em máquinas diferentes.

**Operação** (cron, a cada 5 min, `unt_run.sh`). Para cada par radar/alcance do catálogo (até 3 em paralelo), o pipeline:

1. procura a sequência mais recente (4 CAPPIs de entrada) com um target novo, e ignora targets com mais de 2 h;

2. roda o `untMain.py`: cada backend com `atual.pt` faz a previsão de +10 a +60 min na grade inteira (PNG e `.npy` por passo); com `UNT_VERIFY=true` grava também o `verify.json` (CSI/POD/FAR/viés a 20/30/36/40 dBZ e FSS), contra o target e contra as previsões guardadas das passagens anteriores (verificação tardia dos leads +2 a +6);

3. monta os GIFs, um por backend e um mosaico com os backends lado a lado. O GIF anterior vira `_prv_`, e o backend que falhou recebe o GIF de "sem previsão";

4. com `UNT_VERIFY=true`, roda o `untMonitor.py`: compara cada backend com a persistência numa janela móvel do `verify.jsonl` e loga um `[warn]` se algum backend estiver abaixo dela.

**Treino** (host com GPU, fora do cron de 5 min, ex.: semanal, `unt_treino.sh`):

1. `untJanelas.py`: um manifesto de janelas (4 entradas + 6 alvos observados) de todos os pares, com split treino/validação/teste por dia UTC, sem quadros compartilhados entre os conjuntos;

2. `untTrain.py`: treina um **candidato** por backend (`<backend>_<UTC>.pt` + `.json`); o `atual.pt` não é tocado;

3. `untEval.py`: avalia candidatos, `atual.pt` e `referencia.pt` no conjunto de teste, ao lado da persistência e da extrapolação por fluxo óptico (pysteps Lucas-Kanade), com IC por bootstrap em blocos de dias;

4. `untPromove.py`: o portão. O candidato só vira `atual.pt` se não piorar o atual nem a referência além da tolerância, se vencer a persistência (e a extrapolação, se configurado) em CSI e FSS nos leads e limiares do `[promocao]`, e se ficar dentro da faixa de viés de frequência. O anterior vira `anterior.pt`;

5. `rsync` dos modelos para a máquina operacional (`UNT_DESTINO_MODELOS`).

Um ciclo interrompido é retomado na execução seguinte.

## Arquivos

- `unt_run.sh` - ponto de entrada da operação (cron): trava de instância (`flock -n`), validação do catálogo, venv, varredura dos pares e o monitor
- `unt_treino.sh` - ponto de entrada do treino (cron do host de GPU): manifesto → treino → avaliação → promoção → rsync, com trava e retomada próprias
- `unt_common.sh` - só funções: log, consultas ao catálogo, `executa_nowcast`, GIFs, monitor
- `unt_cfg.sh` - só ambiente (todas `UNT_*`): caminhos, backends, timeouts, treino e a trava `CLS_ENV=test`
- `config.ini` - o "como": `[janelas] [treino] [pytorch] [rainnet] [smaat] [promocao] [monitor] [avaliacao]`. Precedência: CLI > seção do backend > `[treino]` > padrões de `apps/work/unt_config.py`
- `apps/` - os programas:
  - `untJanelas.py`: `cappi_products` → manifesto de janelas (CSV + JSON)
  - `untTrain.py`: manifesto → checkpoint candidato (`--retoma`, `--sementes`)
  - `untEval.py`: manifesto + checkpoints → `comparacao.{json,csv}`
  - `untPromove.py`: portão de promoção e reversão (`--reverte`)
  - `untMain.py`: última sequência + `atual.pt` → previsões e `verify.json`
  - `untMakGIF.py`, `untListSeq.py`: scripts finos sobre o código comum
  - `untMonitor.py`: skill em operação × persistência
  - `untLatencia.py`: tempo de inferência por largura de rede e grade, para dimensionar a operação
- `apps/work/` - módulos de apoio, importados como `import work.unt_xxx`:
  - `unt_janelas.py`: associação dos volumes em slots, filtros e split
  - `unt_dados.py`, `unt_dataset.py`: pré-processamento de cada backend (o do seu artigo), recortes e augment
  - `unt_modelos.py`, `unt_rede_icea.py`: fábrica de redes, formato do checkpoint, o modelo próprio
  - `unt_treino.py`: laço de treino (AMP, retomada, seleção da época pela métrica, detecção de colapso e divergência)
  - `unt_inferencia.py` e `unt_pytorch.py`/`unt_rainnet.py`/`unt_smaat.py`: inferência e os backends do `untMain`
  - `unt_avaliacao.py`, `unt_bootstrap.py`, `unt_extrapolacao.py`, `unt_cache_extrapolacao.py`, `unt_nitidez.py`: avaliação, IC, a referência de fluxo óptico e a nitidez espectral
  - `unt_config.py`, `unt_device.py`: config e escolha do device
- `apps/rainnet/`, `apps/smaat/` - código de terceiros, cada um com seu `LEIA-ME.md` (origem e licença); alterações locais marcadas `[25.u-net]`
- `test/` - testes (pytest)

`cls_common.sh` (log, rotação, guarda de ambiente de teste) e o pacote Python `cls_common` vêm do repo `cls.common`, pelo `CLS_LIB`/`CLS_PYLIB` do `cls.env` da instalação. Os módulos comuns com o 25.oflow ficam lá, em `cls_common.nowcast` (catálogo, verificação, mapa, histórico de previsões, GIFs): uma mudança neles muda os dois projetos.

As decisões (`.doc/DECISOES.md`), o plano de treino (`.doc/plano_treino.md`), as medidas de latência (`.doc/latencia.md`) e o `CLAUDE.md` descrevem as regras, o mapa do código e as armadilhas.

## Dependências

`bash`, coreutils (inclusive `timeout`), `flock`, `sqlite3`; no host de treino, `rsync` ≥ 3.2.3 nas duas pontas se o destino for remoto.

Python 3 com torch, numpy, scipy, matplotlib, cartopy e pillow (`requirements.txt`); pysteps é opcional (a referência de extrapolação do `untEval`, exigida pelo portão se `[promocao] exige_extrapolacao`). Os scripts ativam o venv `UNT_VENV` (padrão `~/.venv`, o mesmo do 25.oflow e do 27.nowcast) se existir, senão usam o `python3` do sistema. No host de GPU, instale o torch da build CUDA adequada; sem GPU, a build CPU basta (`--device auto` escolhe cuda > mps > cpu).

O 27.nowcast rodando e alcançável: é ele que grava o `catalog.db` e os CAPPIs.

Para os testes: pytest, e o checkout de `cls.common` (variável `CLS_LIB` ou o diretório irmão).

## Instalação

1. Clone o repo e o `cls.common`. Copie `cls.common/etc/cls.env.example` para `~/.config/cls/cls.env` (ou aponte `CLS_ENV_FILE`) e defina `CLS_LIB` e `CLS_PYLIB`. Sem `CLS_LIB`, os scripts param com erro.

2. Ajuste `unt_cfg.sh` se preciso, ou sobreponha no `cls.env` (seção 25.u-net). Os caminhos de execução derivam de `UNT_PATH` (padrão `/home/<usuário>/Public/unet`); o banco e os CAPPIs vêm de `UNT_CATALOG_DB`/`UNT_CAPPI_DIR` ou, sem eles, de `CLS_DBASE_FILE`/`CLS_CAPPI_DIR`; os modelos de `UNT_MODELOS_DIR` (padrão `$UNT_PATH/data/modelos`). O ambiente e o `cls.env` têm precedência.

3. Crontab da máquina operacional:

   ```
   */5 * * * * bash <repo>/unt_run.sh > /dev/null 2>&1
   ```

   Se a execução anterior ainda estiver rodando, a nova sai com 0 sem fazer nada. O timeout de cada `untMain` é `UNT_TIMEOUT_SECS` (300 s).

4. Crontab do host de GPU, com `UNT_DESTINO_MODELOS` (`host:/caminho/modelos` ou um diretório local) apontando para o `UNT_MODELOS_DIR` da máquina operacional:

   ```
   0 3 * * 0 bash <repo>/unt_treino.sh > /dev/null 2>&1
   ```

**Atenção ao dimensionamento**: os modelos atuais foram treinados com `largura_base = 64`, e numa CPU de mesa (i7-3612QM, grade 600², 17 pares) isso custa ~119 s por par e ~2000 s por passagem, bem acima do timeout e do intervalo do cron. Com `largura_base = 16` cabe (~170 s por passagem). A máquina operacional precisa de GPU, de uma CPU bem mais rápida ou de um modelo mais estreito (decisão em aberto); meça com o `untLatencia.py`.

## Saídas

Operação (`$UNT_PATH/data/`):

- `output/<R>_<A>_now_<backend>.gif`, `<R>_<A>_prv_<backend>.gif`: a previsão atual e a anterior de cada backend;
- `output/<R>_<A>_now_mosaico.gif`, `_prv_mosaico.gif`: os backends lado a lado;
- `output/<R>_<A>_verify.jsonl`: uma linha por passagem (com `UNT_VERIFY=true`), com o lead +1 no topo e os leads +1 a +6 em `por_lead`;
- `output/<R>_<A>_monitor.json`: skill de cada backend × persistência, por lead;
- `state/last_target_<R>_<A>`, `state/hist_<R>_<A>/`: último target processado e as previsões guardadas para a verificação tardia.

Treino (`$UNT_PATH/data/`):

- `janelas/`: manifestos de cada ciclo;
- `modelos/<backend>/`: candidatos `<backend>_<UTC>.pt` + `.json` (escopo, sha256 do manifesto, commit), os links `atual.pt`, `anterior.pt` e `referencia.pt`, e `promocoes.jsonl` (cada decisão do portão, com as métricas);
- `avaliacao/<ts>/comparacao.{json,csv}`: backends + persistência + extrapolação × 6 leads, com IC, comparação entre sementes e nitidez;
- `cache/extrapolacao/`: métricas da extrapolação por janela (os dias de teste se repetem entre ciclos);
- `state/treino_ciclo/`: estado de um ciclo interrompido.

Os logs ficam em `$UNT_PATH/logs/` (`unt_main.log`/`.err` da operação, `unt_treino.log`/`.err` do treino), com rotação em 10 MB.

## Uso manual

```bash
source ~/.venv/bin/activate
export PYTHONPATH=apps:$CLS_PYLIB

# manifesto, treino de um backend e avaliação
python3 apps/untJanelas.py --catalog <catalog.db> --cappi-dir <cappi> -o data/janelas/janelas.csv
python3 apps/untTrain.py -b rainnet --janelas data/janelas/janelas.csv --cappi-dir <cappi> [--device auto]
python3 apps/untEval.py --janelas data/janelas/janelas.csv --cappi-dir <cappi> --split teste \
    --checkpoint rainnet_candidato=data/modelos/rainnet/rainnet_<UTC>.pt

# portão e reversão
python3 apps/untPromove.py -b rainnet --candidato <pt> --avaliacao <comparacao.json>
python3 apps/untPromove.py -b rainnet --reverte

# nowcast de um par, GIF, monitor e latência
python3 apps/untMain.py -r STI -a 250 --catalog <db> --cappi-dir <cappi> -s ./teste -p STI_250 --verify
python3 apps/untMakGIF.py -i ./teste -s ./out -f STI_250_now.gif
python3 apps/untMonitor.py -i <UNT_OUT>
python3 apps/untLatencia.py --larguras 16,32,64 --grades 500,600
```

Teste rápido de treino em CPU: `--epocas 2 --recorte 128 --largura-base 16 --workers 0`. A reversão deve ser feita no host de GPU, porque o rsync sobrescreve a máquina operacional.

## Testes

```bash
~/.venv/bin/python3 -m pytest              # ~2 min em CPU
bash -n unt_run.sh unt_treino.sh unt_common.sh unt_cfg.sh
shellcheck -x -S warning unt_run.sh unt_treino.sh
```

Uma mudança em `cls_common.nowcast` pede as três suítes: `cls.common`, 25.oflow e esta.

Para rodar de ponta a ponta sem tocar na produção (o banco é sempre aberto só para leitura):

```bash
UNT_PATH=/tmp/unet UNT_CATALOG_DB=<catalog.db> UNT_CAPPI_DIR=<cappi> \
    UNT_MODELOS_DIR=<modelos> UNT_VERIFY=true bash unt_run.sh
```

Os dados reais de teste ficam em `03.dat/tst/` (`mvol/data/dbase/catalog.db` e `nowcast/data/cappi`): cerca de um dia de STI, quase seco. Servem para validar o pipeline, não para treinar. Com um dia só, todas as janelas caem no mesmo split: num ini de rascunho, use `[janelas] bloco_split_s = 3600` e `[promocao] split = treino`.

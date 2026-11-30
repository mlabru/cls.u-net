# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

untEval

avaliação comparativa dos backends treinados (pytorch, rainnet, smaat), da
persistência e da extrapolação (optical flow, unt_extrapolacao), sobre as janelas de um conjunto do manifesto (padrão: teste), em todos
os passos (+10..+60 min), na grade inteira. Responde às questões de pesquisa do
relatório (seção 6.5): qualidade (CSI, POD, FAR, frequency bias, FSS, MAE) e custo
computacional (parâmetros, tempo de treino, tempo de inferência, memória).

agregação por backend e passo, no conjunto todo e, separadamente, por par
radar/alcance da janela (cada radar tem regime, sazonalidade e calibração próprios, e o
agregado é dominado pelos pares com mais eco):
  - categóricas: acertos/perdas/falsos SOMADOS em todas as janelas, e só então
    POD/FAR/CSI/bias (o CSI médio por janela exagera janelas com pouco eco);
  - FSS: termos somados em todas as janelas, e só então a razão (a média por janela
    vai em "fss_media_janelas", só como referência);
  - incerteza: bootstrap pareado dos blocos de tempo do split (unt_bootstrap,
    [avaliacao]); as somas por bloco vão em "somas_por_bloco" e os intervalos, com a
    diferença de cada backend para a persistência e para a extrapolação, em
    "bootstrap";
  - MAE/bias: média ponderada pelo número de pixels com eco;
  - nitidez (unt_nitidez, informativa): potência espectral por faixa de escala (2-8,
    8-32, 32-128 km) da previsão / do observado, somada nas janelas -- 1 = tão nítida
    quanto o observado, < 1 = borrada; em "nitidez".

fluxo de main():
  1. lê o manifesto e escolhe as janelas do conjunto;
  2. carrega o atual.pt de cada backend (os ausentes são pulados com aviso) e os
     checkpoints extras de --checkpoint ROTULO=CAMINHO (ex.: o candidato do untTrain,
     avaliado ao lado do atual para o untPromove);
  3. por janela: carrega entradas + alvos, prevê com cada backend (cronometrado) e
     compara cada passo com o alvo observado (nwc_verify.verifica_lead); a
     persistência repete a última entrada; a extrapolação (Lucas-Kanade + semi-
     lagrangiana do pySteps, portada do 25.oflow) desloca a última entrada com o
     movimento das entradas -- é a referência que o DL precisa vencer (sem pySteps, ou
     com --sem-extrapolacao, ela é pulada);
  4. grava <saida>/comparacao.json (agregados em "resultados", por par em
     "resultados_por_par", desempenho e parâmetros; com candidatos de um mesmo grupo de
     untTrain --sementes, a variação entre sementes em "sementes": média, desvio,
     mínimo e máximo de CSI/FSS por passo e da pontuação), <saida>/comparacao.csv (uma
     linha por backend x passo) e <saida>/comparacao_por_par.csv (uma linha por
     par x backend x passo), e loga um resumo (e, com mais de um par, um por par).

código de saída: 0 se avaliou ao menos uma janela; 1 caso contrário.

$ python untEval.py --janelas data/janelas/janelas.csv [--split teste]
                    [--cappi-dir ./data/cappi] [--modelos-dir ./data/modelos]
                    [--backends pytorch,rainnet,smaat] [--device auto]
                    [--saida data/avaliacao/<AAAAMMDDhhmmss>] [--max-janelas N]
                    [--checkpoint ROTULO=CAMINHO ...] [--config config.ini]
                    [--sem-extrapolacao] [--cache-extrapolacao DIR]

2026.nov  mlabru  --cache-extrapolacao (unt_cache_extrapolacao): métricas da
                  extrapolação por janela, reaproveitadas entre ciclos
2026.nov  mlabru  nitidez (unt_nitidez): razão de potência espectral por faixa
2026.nov  mlabru  --backends padrão: os ativos (sem o smaat, encerrado)
2026.nov  mlabru  referência de extrapolação (unt_extrapolacao, Lucas-Kanade do pySteps,
                  portado do 25.oflow); bootstrap também contra ela; --sem-extrapolacao
2026.nov  mlabru  "sementes": variação entre os candidatos de um grupo de --sementes
2026.out  mlabru  bootstrap por bloco (somas_por_bloco, bootstrap); --config
2026.out  mlabru  FSS agregado pelas somas dos termos (unt_avaliacao)
2026.out  mlabru  métricas por par radar/alcance (resultados_por_par, janelas_por_par,
                  comparacao_por_par.csv); "resultados" segue agregado (untPromove)
2026.out  mlabru  acumulador e agregação movidos para work/unt_avaliacao (comuns com a
                  seleção de época do treino)
2026.out  mlabru  --checkpoint ROTULO=CAMINHO (candidato ao lado do atual); arquivo,
                  backend e sha256 de cada checkpoint em "desempenho"
2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import argparse
import csv
import datetime
import logging
import os
import pathlib
import resource
import sys
import time
import typing

# numPy
import numpy as np

# pyTorch
import torch

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_catalog as oc
import cls_common.nowcast.nwc_verify as ov

# model
import work.unt_avaliacao as ua
import work.unt_cache_extrapolacao as ucx
import work.unt_bootstrap as ub
import work.unt_config as uc
import work.unt_dataset as uds
import work.unt_device as ue
import work.unt_extrapolacao as ux
import work.unt_inferencia as ui
import work.unt_janelas as uj
import work.unt_modelos as um
import work.unt_nitidez as un

# < constants >--------------------------------------------------------------------------

# nomes das referências no relatório
CS_PERSISTENCIA = "persistencia"
CS_EXTRAPOLACAO = "extrapolacao"
CT_REFERENCIAS = (CS_PERSISTENCIA, CS_EXTRAPOLACAO)

# chave, em fdct_tempos, das janelas de extrapolação lidas do cache (uma entrada por janela)
CS_CACHE_EXTRAPOLACAO = "extrapolacao_cache"

# arquivos de saída
CS_ARQUIVO_JSON = "comparacao.json"
CS_ARQUIVO_CSV = "comparacao.csv"
CS_ARQUIVO_CSV_POR_PAR = "comparacao_por_par.csv"

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < argumentos >-------------------------------------------------------------------------

def arg_parse(flst_argv: typing.Optional[list]=None) -> argparse.Namespace:
    """
    lê os argumentos da linha de comando.

    :param flst_argv: argumentos (None = sys.argv)

    :returns: argumentos lidos
    """
    lparser = argparse.ArgumentParser(
        description="Avaliação comparativa dos backends de Deep Learning e da "
                    "persistência sobre as janelas de um conjunto do manifesto")

    lparser.add_argument("--janelas", type=str, required=True,
                         help="manifesto de janelas (.csv do untJanelas)")
    lparser.add_argument("--split", type=str, default=uj.CS_SPLIT_TESTE, choices=uj.CT_SPLITS,
                         help="conjunto avaliado")
    lparser.add_argument("--cappi-dir", type=str, default=oc.diretorio_cappi_padrao("UNT"),
                         help="diretório dos CAPPI (.npy)")
    lparser.add_argument("--modelos-dir", type=str, default=um.diretorio_modelos_padrao(),
                         help="raiz dos checkpoints (<dir>/<backend>/atual.pt)")
    lparser.add_argument("--backends", type=str, default=",".join(um.CT_BACKENDS_ATIVOS),
                         help="backends avaliados, separados por vírgula")
    lparser.add_argument("--device", type=str, default="auto",
                         help="auto, cpu, cuda, cuda:N ou mps")
    lparser.add_argument("--saida", type=str, default=None,
                         help="diretório de saída (padrão data/avaliacao/<carimbo UTC>)")
    lparser.add_argument("--max-janelas", type=int, default=0,
                         help="avalia no máximo N janelas (0 = todas)")
    lparser.add_argument("--checkpoint", action="append", default=[],
                         metavar="ROTULO=CAMINHO",
                         help="checkpoint extra avaliado sob ROTULO (repetível), ex.: "
                              "rainnet_candidato=data/modelos/rainnet/rainnet_<UTC>.pt")
    lparser.add_argument("--config", type=str, default=None,
                         help="config.ini ([avaliacao] do bootstrap); padrão ./config.ini "
                              "se existir")
    lparser.add_argument("--sem-extrapolacao", action="store_true",
                         help="não avalia a referência de extrapolação (optical flow)")
    lparser.add_argument("--cache-extrapolacao", type=str,
                         default=os.environ.get("UNT_CACHE_EXTRAPOLACAO"),
                         help="diretório do cache das métricas da extrapolação por janela "
                              "(padrão $UNT_CACHE_EXTRAPOLACAO; sem ele, sem cache)")

    return lparser.parse_args(flst_argv)

# < passos de main() >-------------------------------------------------------------------

def checkpoints_extras(flst_especificacoes: list) -> dict:
    """
    --checkpoint ROTULO=CAMINHO -> {rótulo: caminho}.

    :raises ValueError: especificação sem "=", rótulo vazio/repetido ou que colide com um
                        backend ou com a persistência
    """
    ldct = {}

    for ls_especificacao in flst_especificacoes:
        ls_rotulo, ls_igual, ls_caminho = ls_especificacao.partition("=")
        ls_rotulo = ls_rotulo.strip()

        if not ls_igual or not ls_rotulo or not ls_caminho.strip():
            raise ValueError(f"--checkpoint inválido: {ls_especificacao} (use ROTULO=CAMINHO)")

        if ls_rotulo in ldct or ls_rotulo in um.CT_BACKENDS or ls_rotulo in CT_REFERENCIAS:
            raise ValueError(f"--checkpoint: rótulo repetido ou reservado: {ls_rotulo}")

        ldct[ls_rotulo] = ls_caminho.strip()

    return ldct

# -------------------------------------------------------------------------------------
def usa_extrapolacao(fb_sem_extrapolacao: bool) -> bool:
    """
    a referência de extrapolação entra na avaliação? Não com --sem-extrapolacao; sem
    pySteps, também não (com aviso: o portão com exige_extrapolacao vai recusar).
    """
    if fb_sem_extrapolacao:
        M_LOG.info("[=] --sem-extrapolacao: só a persistência como referência.")
        return False

    if not ux.disponivel():
        M_LOG.warning("[!] pySteps ausente: a referência de extrapolação não será avaliada.")
        return False

    return True

# -------------------------------------------------------------------------------------
def intervalos_relativos(fjanela, fi_intervalo_s: int) -> tuple:
    """
    duração de cada intervalo entre as entradas da janela, em passos nominais (a cadência
    real deriva de 594 a 622 s).
    """
    lnp_entradas = np.asarray(fjanela.entradas, dtype=np.float64)

    return tuple((np.diff(lnp_entradas) / float(fi_intervalo_s)).tolist())

# -------------------------------------------------------------------------------------
def carrega_modelos(fargs: argparse.Namespace) -> dict:
    """
    passo 2: atual.pt de cada backend pedido (ausentes são pulados com aviso) e os
    checkpoints extras (--checkpoint; ausente é erro).

    :returns: rótulo -> SModeloCarregado

    :raises FileNotFoundError: checkpoint extra ausente
    """
    ldevice = ue.escolhe_device(fargs.device)
    ue.configura_threads_cpu(ldevice)

    ldct_modelos = {}

    for ls_backend in [ls.strip() for ls in fargs.backends.split(",") if ls.strip()]:
        lpth_checkpoint = um.caminho_checkpoint_atual(fargs.modelos_dir, ls_backend)

        if not lpth_checkpoint.exists():
            M_LOG.warning(f"[!] {ls_backend}: sem checkpoint ({lpth_checkpoint}); pulado.")
            continue

        ldct_modelos[ls_backend] = _carrega_identificado(lpth_checkpoint, ldevice)

    for ls_rotulo, ls_caminho in checkpoints_extras(fargs.checkpoint).items():
        ldct_modelos[ls_rotulo] = _carrega_identificado(ls_caminho, ldevice)

    return ldct_modelos

# -------------------------------------------------------------------------------------
def _carrega_identificado(fpth_checkpoint, fdevice) -> um.SModeloCarregado:
    """
    carrega e anota o arquivo real e o sha256 (o untPromove confere que promove
    exatamente o que foi avaliado).
    """
    lpth_real = pathlib.Path(fpth_checkpoint).resolve()
    lmodelo = um.carrega_checkpoint(lpth_real, fdevice)

    lmodelo.checkpoint["arquivo"] = str(lpth_real)
    lmodelo.checkpoint["sha256"] = um.sha256_de_arquivo(lpth_real)

    return lmodelo

# -------------------------------------------------------------------------------------
def _sincroniza(fmodelo: um.SModeloCarregado) -> None:
    """
    espera a GPU terminar (cronometragem honesta em cuda).
    """
    if "cuda" == ui.device_do_modelo(fmodelo).type:
        torch.cuda.synchronize()

# -------------------------------------------------------------------------------------
def par_da_janela(fjanela) -> str:
    """
    par radar/alcance da janela, como no escopo dos checkpoints ("STI_250").
    """
    return f"{fjanela.radar}_{fjanela.alcance}"

# -------------------------------------------------------------------------------------
def bloco_da_janela(fjanela, fi_bloco_s: int) -> str:
    """
    bloco de tempo do split (unt_janelas.atribui_split) do último quadro de entrada,
    i.e. da emissão da previsão: a unidade independente do bootstrap.
    """
    return str(fjanela.entradas[-1] // fi_bloco_s)

# -------------------------------------------------------------------------------------
def avalia_janela(fs_cappi_dir: str, fjanela, fdct_modelos: dict, fdct_acumuladores: dict,
                  fdct_tempos: dict, fdct_acumuladores_par: typing.Optional[dict]=None,
                  fdct_acumuladores_bloco: typing.Optional[dict]=None,
                  fi_bloco_s: int=uj.CI_SEGUNDOS_POR_DIA,
                  fi_intervalo_s: typing.Optional[int]=None,
                  fdct_acumuladores_nitidez: typing.Optional[dict]=None,
                  fs_cache_extrapolacao: typing.Optional[str]=None) -> None:
    """
    passo 3: uma janela, todos os backends e as referências, todos os passos.

    :param fdct_acumuladores: rótulo -> passo -> AcumuladorLead do conjunto todo
    :param fdct_acumuladores_par: par -> rótulo -> passo -> AcumuladorLead (None = não
                                  separa por par)
    :param fdct_acumuladores_bloco: bloco -> rótulo -> passo -> AcumuladorLead (None =
                                    não separa por bloco)
    :param fi_bloco_s: tamanho do bloco (s), o do split do manifesto
    :param fi_intervalo_s: cadência nominal do manifesto (s); None = sem a extrapolação
    :param fdct_acumuladores_nitidez: rótulo -> passo -> un.AcumuladorNitidez (None = sem
                                      a nitidez)
    :param fs_cache_extrapolacao: diretório do cache da extrapolação (None = sem cache)
    """
    li_num_entradas = len(fjanela.entradas)

    lnp_quadros = uds.carrega_quadros(fs_cappi_dir, fjanela)
    lnp_entradas = lnp_quadros[:li_num_entradas]
    lnp_alvos = lnp_quadros[li_num_entradas:]
    li_num_passos = lnp_alvos.shape[0]

    ldct_persistencia = {CS_PERSISTENCIA: np.repeat(lnp_entradas[-1:], li_num_passos, axis=0)}

    # extrapolação: só métricas e potências (calculadas ou do cache), nunca a previsão
    ldct_extrapolacao = None
    if fi_intervalo_s is not None:
        ldct_extrapolacao = dados_da_extrapolacao(fjanela, lnp_entradas, lnp_alvos,
                                                  fi_intervalo_s, fs_cache_extrapolacao,
                                                  fdct_tempos)

    ldct_previsoes = {}
    for ls_backend, lmodelo in fdct_modelos.items():
        lf_inicio = time.perf_counter()
        ldct_previsoes[ls_backend] = ui.preve_dbz(lmodelo, lnp_entradas, li_num_passos)
        _sincroniza(lmodelo)
        fdct_tempos.setdefault(ls_backend, []).append(time.perf_counter() - lf_inicio)

    llst_acumuladores = [fdct_acumuladores]

    if fdct_acumuladores_par is not None:
        llst_acumuladores.append(fdct_acumuladores_par.setdefault(par_da_janela(fjanela), {}))

    if fdct_acumuladores_bloco is not None:
        llst_acumuladores.append(fdct_acumuladores_bloco.setdefault(
            bloco_da_janela(fjanela, fi_bloco_s), {}))

    # na ordem das saídas: referências, depois os modelos
    ua.acumula(ldct_persistencia, lnp_alvos, *llst_acumuladores)

    if ldct_extrapolacao is not None:
        ua.adiciona_metricas(CS_EXTRAPOLACAO, ldct_extrapolacao["metricas"], *llst_acumuladores)

    ua.acumula(ldct_previsoes, lnp_alvos, *llst_acumuladores)

    if fdct_acumuladores_nitidez is None:
        return

    un.acumula(ldct_persistencia, lnp_alvos, fdct_acumuladores_nitidez)

    if ldct_extrapolacao is not None:
        for li_passo, ldct in ldct_extrapolacao["potencias"].items():
            fdct_acumuladores_nitidez.setdefault(CS_EXTRAPOLACAO, {}).setdefault(
                li_passo, un.AcumuladorNitidez()).adiciona_potencias(ldct["previsto"],
                                                                      ldct["observado"])

    un.acumula(ldct_previsoes, lnp_alvos, fdct_acumuladores_nitidez)

# -------------------------------------------------------------------------------------
def dados_da_extrapolacao(fjanela, fnp_entradas: np.ndarray, fnp_alvos: np.ndarray,
                          fi_intervalo_s: int, fs_cache: typing.Optional[str],
                          fdct_tempos: dict) -> dict:
    """
    métricas e potências da extrapolação de uma janela: do cache, se houver, senão
    calculadas (e gravadas no cache). Só o cálculo entra no tempo de inferência.

    :returns: {"metricas": {passo: ...}, "potencias": {passo: ...}} (unt_cache_extrapolacao)
    """
    lpth_cache = None if fs_cache is None else ucx.caminho(fs_cache, fjanela)

    if lpth_cache is not None:
        ldct = ucx.le(lpth_cache)

        if ldct is not None:
            fdct_tempos.setdefault(CS_CACHE_EXTRAPOLACAO, []).append(1)
            return ldct

    lf_inicio = time.perf_counter()
    lnp_previsao = ux.preve_dbz(fnp_entradas, fnp_alvos.shape[0],
                                intervalos_relativos(fjanela, fi_intervalo_s))
    fdct_tempos.setdefault(CS_EXTRAPOLACAO, []).append(time.perf_counter() - lf_inicio)

    ldct = ucx.calcula(lnp_previsao, fnp_alvos, ua.metricas_por_passo)

    if lpth_cache is not None:
        ucx.grava(lpth_cache, ldct)

    return ldct

# -------------------------------------------------------------------------------------
def desempenho(fdct_modelos: dict, fdct_tempos: dict) -> dict:
    """
    custo computacional de cada backend.
    """
    ldct_desempenho = {}

    for ls_backend, lmodelo in fdct_modelos.items():
        llst_tempos = fdct_tempos.get(ls_backend, [])
        ldct_checkpoint = lmodelo.checkpoint

        ldct_desempenho[ls_backend] = {
            "backend": lmodelo.backend,
            "arquivo": ldct_checkpoint.get("arquivo"),
            "sha256": ldct_checkpoint.get("sha256"),
            "parametros": um.conta_parametros(lmodelo.rede),
            "checkpoint": ldct_checkpoint.get("criado_em"),
            "tempo_treino_s": ldct_checkpoint.get("tempo_treino_s"),
            "device_treino": ldct_checkpoint.get("device"),
            "melhor_epoca": ldct_checkpoint.get("epoca"),
            "inferencia_ms_media": 1000.0 * float(np.mean(llst_tempos)) if llst_tempos else None,
            "device_inferencia": str(ui.device_do_modelo(lmodelo)),
            "largura_base": lmodelo.hparams.get("largura_base"),
            "modo": lmodelo.hparams.get("modo")}

    return ldct_desempenho

# -------------------------------------------------------------------------------------
def desempenho_referencias(fdct_tempos: dict) -> dict:
    """
    custo da extrapolação (a persistência não custa nada), à parte do "desempenho" dos
    checkpoints.
    """
    llst_tempos = fdct_tempos.get(CS_EXTRAPOLACAO, [])
    li_do_cache = len(fdct_tempos.get(CS_CACHE_EXTRAPOLACAO, []))

    if not llst_tempos and not li_do_cache:
        return {}

    return {CS_EXTRAPOLACAO: {
        "inferencia_ms_media": 1000.0 * float(np.mean(llst_tempos)) if llst_tempos else None,
        "janelas_calculadas": len(llst_tempos),
        "janelas_do_cache": li_do_cache,
        "versao_cache": ucx.versao_metodo(),
        "metodo": "pysteps lucaskanade + semilagrangian",
        "limiar_movimento_dbz": ux.CF_LIMIAR_MOVIMENTO_DBZ}}

# -------------------------------------------------------------------------------------
def memoria_pico() -> dict:
    """
    pico de memória do processo (RSS, MB) e, com cuda, da GPU.
    """
    ldct = {"rss_pico_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}

    if torch.cuda.is_available():
        ldct["gpu_pico_mb"] = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    return ldct

# -------------------------------------------------------------------------------------
def linhas_csv(fdct_resultados: dict, fs_par: typing.Optional[str]=None) -> list:
    """
    uma linha por (backend, passo), métricas principais em colunas.

    :param fs_par: par radar/alcance, gravado na primeira coluna (None = sem a coluna)
    """
    llst_linhas = []

    for ls_nome, ldct_por_passo in fdct_resultados.items():
        for ls_passo, ldct in ldct_por_passo.items():
            ldct_linha = {} if fs_par is None else {"par": fs_par}
            ldct_linha.update({"backend": ls_nome, "passo": int(ls_passo),
                               "janelas": ldct["janelas"],
                               "mae_dbz": ldct["mae_dbz"], "bias_dbz": ldct["bias_dbz"]})

            for ls_limiar, ldct_lim in ldct["limiares"].items():
                for ls_chave in ("pod", "far", "csi", "freq_bias"):
                    ldct_linha[f"{ls_chave}{ls_limiar}"] = ldct_lim[ls_chave]

            for ls_limiar, ldct_escalas in ldct["fss"].items():
                for ls_escala, lf_fss in ldct_escalas.items():
                    ldct_linha[f"fss{ls_limiar}_{ls_escala}km"] = lf_fss

            llst_linhas.append(ldct_linha)

    return llst_linhas

# -------------------------------------------------------------------------------------
def linhas_csv_por_par(fdct_resultados_por_par: dict) -> list:
    """
    uma linha por (par, backend, passo).
    """
    llst_linhas = []

    for ls_par, ldct_resultados in fdct_resultados_por_par.items():
        llst_linhas.extend(linhas_csv(ldct_resultados, ls_par))

    return llst_linhas

# -------------------------------------------------------------------------------------
def grava_csv(flst_linhas: list, fpth_csv: pathlib.Path) -> None:
    """
    grava o CSV com a união das colunas (métricas ausentes ficam vazias).
    """
    llst_colunas = []
    for ldct in flst_linhas:
        for ls_coluna in ldct:
            if ls_coluna not in llst_colunas:
                llst_colunas.append(ls_coluna)

    with fpth_csv.open("w", newline="") as larq:
        lescritor = csv.DictWriter(larq, fieldnames=llst_colunas)
        lescritor.writeheader()
        lescritor.writerows(flst_linhas)

# -------------------------------------------------------------------------------------
def _fmt(fx_valor: typing.Optional[float], fs_formato: str=".2f") -> str:
    return "-" if fx_valor is None else format(fx_valor, fs_formato)

# -------------------------------------------------------------------------------------
def loga_resumo(fdct_resultados: dict) -> None:
    """
    tabela resumida no log: CSI30, FSS30@11 km e MAE por backend e passo.
    """
    M_LOG.info("[=] backend       passo  CSI20  CSI30  CSI36  CSI40  FSS30@11  MAE(dBZ)")

    for ls_nome, ldct_por_passo in fdct_resultados.items():
        for ls_passo, ldct in ldct_por_passo.items():
            ldct_lim = ldct["limiares"]
            lf_fss = ldct["fss"].get("30", {}).get("11")

            M_LOG.info(f"[=] {ls_nome:<13} +{int(ls_passo) * 10:>3}m  "
                       f"{_fmt(ldct_lim.get('20', {}).get('csi')):>5}  "
                       f"{_fmt(ldct_lim.get('30', {}).get('csi')):>5}  "
                       f"{_fmt(ldct_lim.get('36', {}).get('csi')):>5}  "
                       f"{_fmt(ldct_lim.get('40', {}).get('csi')):>5}  "
                       f"{_fmt(lf_fss):>8}  {_fmt(ldct['mae_dbz'], '.1f'):>8}")

# -------------------------------------------------------------------------------------
def _csi30(fdct_passo: dict) -> typing.Optional[float]:
    return fdct_passo.get("limiares", {}).get("30", {}).get("csi")

# -------------------------------------------------------------------------------------
def _fss30_11(fdct_passo: dict) -> typing.Optional[float]:
    return fdct_passo.get("fss", {}).get("30", {}).get("11")

# -------------------------------------------------------------------------------------
def loga_resumo_por_par(fdct_resultados_por_par: dict, fdct_janelas_por_par: dict) -> None:
    """
    tabela resumida por par no log: CSI30 e FSS30@11 km em +30 e +60 min por backend.
    """
    M_LOG.info("[=] par        backend       janelas  CSI30+30m  CSI30+60m  "
               "FSS30@11+30m  FSS30@11+60m")

    for ls_par, ldct_resultados in fdct_resultados_por_par.items():
        for ls_nome, ldct_por_passo in ldct_resultados.items():
            ldct_p3 = ldct_por_passo.get("3", {})
            ldct_p6 = ldct_por_passo.get("6", {})

            M_LOG.info(f"[=] {ls_par:<10} {ls_nome:<13} {fdct_janelas_por_par[ls_par]:>7}  "
                       f"{_fmt(_csi30(ldct_p3)):>9}  {_fmt(_csi30(ldct_p6)):>9}  "
                       f"{_fmt(_fss30_11(ldct_p3)):>12}  {_fmt(_fss30_11(ldct_p6)):>12}")

# -------------------------------------------------------------------------------------
def loga_nitidez(fdct_nitidez: dict) -> None:
    """
    tabela da nitidez no log: razão previsão / observado por faixa em +30 e +60 min.
    """
    llst_bandas = [un.chave_banda(lt) for lt in un.CT_BANDAS_KM]

    M_LOG.info("[=] nitidez (potência previsão / observado; 1 = nítida, < 1 = borrada)")
    ls_cabecalho = "  ".join(format(ls_banda + " km", ">11") for ls_banda in llst_bandas)
    M_LOG.info(f"[=] rótulo          passo  {ls_cabecalho}")

    for ls_rotulo, ldct_por_passo in fdct_nitidez.items():
        for ls_passo in ("3", "6"):
            ldct = ldct_por_passo.get(ls_passo, {})
            ls_valores = "  ".join(format(_fmt(ldct.get(ls_banda)), ">11")
                                   for ls_banda in llst_bandas)
            M_LOG.info(f"[=] {ls_rotulo:<15} +{int(ls_passo) * 10:>3}m  {ls_valores}")

# < bootstrap >--------------------------------------------------------------------------

def bootstrap(fdct_somas_por_bloco: dict, fs_config: typing.Optional[str],
              fi_bloco_s: int) -> dict:
    """
    intervalos de confiança por bootstrap dos blocos ([avaliacao] do config.ini).
    """
    lconfig = uc.carrega(fs_config)

    ldct_bootstrap = ub.resume(fdct_somas_por_bloco,
                               lconfig.inteiro("avaliacao", "reamostras"),
                               lconfig.real("avaliacao", "nivel_confianca"),
                               lconfig.inteiro("avaliacao", "semente"),
                               CS_PERSISTENCIA, (CS_EXTRAPOLACAO,))
    ldct_bootstrap["bloco_s"] = fi_bloco_s

    return ldct_bootstrap

# -------------------------------------------------------------------------------------
def _fmt_ic(fdct: typing.Optional[dict]) -> str:
    """
    "[+0.012, +0.054] p=0.98" de um {"ic", "p_melhor"} (ou "-").
    """
    if not fdct or fdct.get("ic") is None:
        return "-"

    lf_lo, lf_hi = fdct["ic"]

    return f"[{lf_lo:+.3f}, {lf_hi:+.3f}] p={fdct['p_melhor']:.2f}"

# -------------------------------------------------------------------------------------
def loga_bootstrap(fdct_bootstrap: dict, fs_config: typing.Optional[str]) -> None:
    """
    diferença para a persistência (CSI e FSS no limiar/escala do [promocao]) com o
    intervalo do bootstrap, por backend e passo; o mesmo para a extrapolação.
    """
    lconfig = uc.carrega(fs_config)
    ls_limiar = uc.chave_numerica(lconfig.texto("promocao", "limiar_dbz"))
    ls_escala = uc.chave_numerica(lconfig.texto("promocao", "escala_fss_km"))

    if fdct_bootstrap["blocos"] < lconfig.inteiro("promocao", "min_blocos"):
        M_LOG.warning(f"[!] só {fdct_bootstrap['blocos']} bloco(s): os intervalos do "
                      f"bootstrap não são confiáveis.")

    for ls_referencia in CT_REFERENCIAS:
        if ls_referencia not in fdct_bootstrap["resultados"]:
            continue

        M_LOG.info(f"[=] bootstrap: {fdct_bootstrap['blocos']} blocos de "
                   f"{fdct_bootstrap.get('bloco_s')} s, {fdct_bootstrap['reamostras']} "
                   f"reamostragens, IC {100 * fdct_bootstrap['nivel']:.0f}% da diferença "
                   f"para {ls_referencia} (p = fração em que o rótulo é melhor)")
        M_LOG.info(f"[=] rótulo             passo  {'CSI' + ls_limiar:<31}"
                   f"FSS{ls_limiar}@{ls_escala}km")

        for ls_rotulo, ldct_por_passo in fdct_bootstrap["resultados"].items():
            if ls_rotulo in CT_REFERENCIAS:
                continue

            for ls_passo, ldct_passo in ldct_por_passo.items():
                ldct_dif = ldct_passo.get(f"dif_{ls_referencia}", {})
                ldct_csi = ldct_dif.get("csi", {}).get(ls_limiar)
                ldct_fss = ldct_dif.get("fss", {}).get(ls_limiar, {}).get(ls_escala)

                M_LOG.info(f"[=] {ls_rotulo:<18} {ls_passo:>5}  {_fmt_ic(ldct_csi):<31}"
                           f"{_fmt_ic(ldct_fss)}")

# < variação entre sementes >----------------------------------------------------------

def _estatisticas(flst_valores: list) -> typing.Optional[dict]:
    """
    n, média, desvio (amostral), mínimo e máximo (None sem valores).
    """
    if not flst_valores:
        return None

    lnp = np.asarray(flst_valores, dtype=np.float64)

    return {"n": int(lnp.size),
            "media": float(lnp.mean()),
            "desvio": float(lnp.std(ddof=1)) if lnp.size > 1 else 0.0,
            "min": float(lnp.min()),
            "max": float(lnp.max())}

# -------------------------------------------------------------------------------------
def grupos_de_sementes(fdct_modelos: dict) -> dict:
    """
    rótulos avaliados que são candidatos de um mesmo grupo de untTrain --sementes
    ("grupo_sementes" do checkpoint); só grupos com ao menos 2 rótulos.

    :returns: grupo -> rótulos (ordenados)
    """
    ldct_grupos = {}

    for ls_rotulo, lmodelo in fdct_modelos.items():
        ls_grupo = lmodelo.checkpoint.get("grupo_sementes")

        if ls_grupo:
            ldct_grupos.setdefault(ls_grupo, []).append(ls_rotulo)

    return {ls: sorted(llst) for ls, llst in sorted(ldct_grupos.items()) if len(llst) > 1}

# -------------------------------------------------------------------------------------
def resumo_sementes(fdct_resultados: dict, fdct_modelos: dict, fs_limiar: str,
                    fs_escala: str) -> dict:
    """
    variação entre sementes: para cada grupo, CSI e FSS (limiar/escala do [promocao])
    por passo e a pontuação da seleção de época (unt_avaliacao.pontuacao) resumidos em
    média ± desvio. Comparar arquiteturas por um treino só confunde a arquitetura com a
    sorte da semente.

    :returns: grupo -> {"backend", "rotulos", "sementes", "passos", "pontuacao"}
    """
    ldct_resumo = {}

    for ls_grupo, llst_rotulos in grupos_de_sementes(fdct_modelos).items():
        llst_passos = sorted({ls for ls_rotulo in llst_rotulos
                              for ls in fdct_resultados.get(ls_rotulo, {})}, key=int)
        ldct_passos = {}

        for ls_passo in llst_passos:
            llst_csi = []
            llst_fss = []

            for ls_rotulo in llst_rotulos:
                ldct_passo = fdct_resultados.get(ls_rotulo, {}).get(ls_passo, {})
                llst_csi.append(ldct_passo.get("limiares", {}).get(fs_limiar, {}).get("csi"))
                llst_fss.append(ldct_passo.get("fss", {}).get(fs_limiar, {}).get(fs_escala))

            ldct_passos[ls_passo] = {
                "csi": _estatisticas([lf for lf in llst_csi if lf is not None]),
                "fss": _estatisticas([lf for lf in llst_fss if lf is not None])}

        llst_pontuacoes = [ua.pontuacao(fdct_resultados.get(ls_rotulo, {}), fs_limiar, fs_escala)
                           for ls_rotulo in llst_rotulos]

        ldct_resumo[ls_grupo] = {
            "backend": fdct_modelos[llst_rotulos[0]].backend,
            "rotulos": llst_rotulos,
            "sementes": [fdct_modelos[ls].hparams.get("semente") for ls in llst_rotulos],
            "limiar_dbz": fs_limiar,
            "escala_fss_km": fs_escala,
            "passos": ldct_passos,
            "pontuacao": _estatisticas([lf for lf in llst_pontuacoes if lf is not None])}

    return ldct_resumo

# -------------------------------------------------------------------------------------
def _fmt_estatistica(fdct: typing.Optional[dict]) -> str:
    """
    "0.271±0.012" de um _estatisticas (ou "-").
    """
    if not fdct:
        return "-"

    return f"{fdct['media']:.3f}±{fdct['desvio']:.3f}"

# -------------------------------------------------------------------------------------
def loga_sementes(fdct_sementes: dict) -> None:
    """
    um bloco por grupo de sementes: pontuação e CSI/FSS por passo em média ± desvio.
    """
    for ls_grupo, ldct in fdct_sementes.items():
        M_LOG.info(f"[=] sementes {ls_grupo} ({ldct['backend']}, sementes "
                   f"{ldct['sementes']}): pontuação {_fmt_estatistica(ldct['pontuacao'])}")

        for ls_passo, ldct_passo in ldct["passos"].items():
            M_LOG.info(f"[=]   passo {ls_passo:>2}  CSI{ldct['limiar_dbz']} "
                       f"{_fmt_estatistica(ldct_passo['csi']):<13}  "
                       f"FSS{ldct['limiar_dbz']}@{ldct['escala_fss_km']}km "
                       f"{_fmt_estatistica(ldct_passo['fss'])}")

# < main >-------------------------------------------------------------------------------

def main(flst_argv: typing.Optional[list]=None) -> int:
    """
    avalia e grava a comparação (ver o fluxo no topo do módulo).

    :returns: 0 se avaliou ao menos uma janela, 1 caso contrário
    """
    largs = arg_parse(flst_argv)

    # 1. janelas
    llst_janelas, ldct_manifesto = uj.le_manifesto(largs.janelas)
    llst_janelas = uj.filtra_split(llst_janelas, largs.split)

    if largs.max_janelas > 0:
        llst_janelas = llst_janelas[:largs.max_janelas]

    if not llst_janelas:
        M_LOG.error(f"[x] nenhuma janela no conjunto '{largs.split}' de {largs.janelas}.")
        return 1

    # 2. modelos
    try:
        ldct_modelos = carrega_modelos(largs)

    except (ValueError, FileNotFoundError) as le_erro:
        M_LOG.error(f"[x] {le_erro}")
        return 1

    if not ldct_modelos:
        M_LOG.warning("[!] nenhum backend treinado: só as referências serão avaliadas.")

    # 3. janelas
    ldct_acumuladores = {}
    ldct_acumuladores_par = {}
    ldct_acumuladores_bloco = {}
    ldct_acumuladores_nitidez = {}
    ldct_tempos = {}
    li_bloco_s = int(ldct_manifesto.get("bloco_split_s", uj.CI_SEGUNDOS_POR_DIA))
    li_intervalo_s = None

    if usa_extrapolacao(largs.sem_extrapolacao):
        li_intervalo_s = int(ldct_manifesto.get("intervalo_s",
                                                uj.SParametrosJanela().intervalo_s))

    for li_indice, ljanela in enumerate(llst_janelas, start=1):
        avalia_janela(largs.cappi_dir, ljanela, ldct_modelos, ldct_acumuladores, ldct_tempos,
                      ldct_acumuladores_par, ldct_acumuladores_bloco, li_bloco_s,
                      li_intervalo_s, ldct_acumuladores_nitidez, largs.cache_extrapolacao)

        if 0 == li_indice % 50:
            M_LOG.info(f"[+] {li_indice}/{len(llst_janelas)} janelas avaliadas...")

    ldct_resultados = ua.resume(ldct_acumuladores)
    ldct_nitidez = un.resume(ldct_acumuladores_nitidez)
    ldct_resultados_por_par = {ls_par: ua.resume(ldct_acumuladores_par[ls_par])
                               for ls_par in sorted(ldct_acumuladores_par)}

    ldct_somas_por_bloco = {ls_bloco: ua.somas(ldct_acumuladores_bloco[ls_bloco])
                            for ls_bloco in sorted(ldct_acumuladores_bloco)}
    ldct_bootstrap = bootstrap(ldct_somas_por_bloco, largs.config, li_bloco_s)

    lconfig = uc.carrega(largs.config)
    ldct_sementes = resumo_sementes(ldct_resultados, ldct_modelos,
                                    uc.chave_numerica(lconfig.texto("promocao", "limiar_dbz")),
                                    uc.chave_numerica(lconfig.texto("promocao", "escala_fss_km")))

    ldct_janelas_por_par = {}
    for ljanela in llst_janelas:
        ls_par = par_da_janela(ljanela)
        ldct_janelas_por_par[ls_par] = ldct_janelas_por_par.get(ls_par, 0) + 1

    # 4. saída
    ls_carimbo = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
    lpth_saida = pathlib.Path(largs.saida or f"./data/avaliacao/{ls_carimbo}")
    lpth_saida.mkdir(parents=True, exist_ok=True)

    ldct_comparacao = {"manifesto": str(largs.janelas),
                       "split": largs.split,
                       "janelas": len(llst_janelas),
                       "janelas_por_par": dict(sorted(ldct_janelas_por_par.items())),
                       "parametros_manifesto": ldct_manifesto,
                       "limiares_dbz": list(ov.CT_LIMIARES_DBZ),
                       "fss_escalas_km": list(ov.CT_ESCALAS_FSS_KM),
                       "desempenho": desempenho(ldct_modelos, ldct_tempos),
                       "desempenho_referencias": desempenho_referencias(ldct_tempos),
                       "memoria": memoria_pico(),
                       "resultados": ldct_resultados,
                       "resultados_por_par": ldct_resultados_por_par,
                       "somas_por_bloco": ldct_somas_por_bloco,
                       "bootstrap": ldct_bootstrap,
                       "sementes": ldct_sementes,
                       "nitidez": {"bandas_km": [list(lt) for lt in un.CT_BANDAS_KM],
                                   "resultados": ldct_nitidez},
                       "criado_em": ls_carimbo}

    ov.grava_json(ldct_comparacao, lpth_saida / CS_ARQUIVO_JSON)
    grava_csv(linhas_csv(ldct_resultados), lpth_saida / CS_ARQUIVO_CSV)
    grava_csv(linhas_csv_por_par(ldct_resultados_por_par), lpth_saida / CS_ARQUIVO_CSV_POR_PAR)

    loga_resumo(ldct_resultados)

    if len(ldct_resultados_por_par) > 1:
        loga_resumo_por_par(ldct_resultados_por_par, ldct_janelas_por_par)

    loga_nitidez(ldct_nitidez)
    loga_bootstrap(ldct_bootstrap, largs.config)
    loga_sementes(ldct_sementes)

    M_LOG.info(f"[✓] {len(llst_janelas)} janelas avaliadas; comparação em {lpth_saida}.")

    return 0

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(main())

# < the end >----------------------------------------------------------------------------

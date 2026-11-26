# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

unt_historico
histórico das previsões do untMain, para a verificação tardia de todos os leads.

o target da sequência só verifica o passo +1 (+10 min): quando uma previsão é
feita, os volumes dos passos seguintes ainda não existem. Cada passada guarda
então a sua previsão aqui e, nas passadas seguintes, o target novo é comparado
com TODAS as previsões guardadas que o alcançam -- a de 1 passada atrás no lead
+2, a de 2 passadas atrás no lead +3, ... até o horizonte (num_passos). É o que
permite ao untMonitor julgar em operação os leads +30/+60 do portão.

layout de um diretório de histórico (um por par radar/alcance):

    <diretorio>/<referencia>.npz   previsão em dBZ de cada backend
                                   (chave = nome do backend), comprimida
    <diretorio>/<referencia>.json  o referencia.json da passada (horário,
                                   passo, num_passos, preset, limiar, ...)

<referencia> = epoch UTC do último volume de entrada. O .json é gravado
DEPOIS do .npz: uma entrada só existe (é listada) quando está completa.
As duas gravações são atômicas (temporário + os.replace).

compressão: quase todo pixel previsto é "sem eco" (-32) ou NaN (fora da
cobertura), e o .npz comprimido fica muito menor que os .npy brutos (~26 MB
por passada na grade 600x600 com 3 backends).

2026.nov  mlabru  portado de 25.oflow (ofl_historico); CI_TOLERANCIA_PASSO_SEGUNDOS
                  aqui (o unt_catalog ainda não a tem)
2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import json
import logging
import os
import pathlib
import typing

# numPy
import numpy as np

# < constants >--------------------------------------------------------------------------

# extensões dos dois arquivos de uma entrada
CS_EXTENSAO_PREVISAO = ".npz"
CS_EXTENSAO_REFERENCIA = ".json"

# folga (s) entre o horário de um passo e o do volume observado: metade do passo
# nominal de 600 s, como o [janelas] tolerancia_s (a cadência dos radares deriva de
# 594 a 622 s por volume)
CI_TOLERANCIA_PASSO_SEGUNDOS = 300

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < tipos >------------------------------------------------------------------------------

class PrevisaoGuardada(typing.NamedTuple):
    """
    uma entrada do histórico (os arrays só são lidos quando necessário).
    """
    referencia: int
    dados_referencia: dict
    caminho_previsao: pathlib.Path

# < gravação >---------------------------------------------------------------------------

def _grava_atomico(fpth_destino: pathlib.Path, ff_grava) -> None:
    """
    grava num temporário oculto no mesmo diretório e renomeia (atômico no
    mesmo sistema de arquivos): quem lê nunca vê um arquivo pela metade.

    :param fpth_destino: arquivo final
    :param ff_grava: função que recebe um objeto de arquivo binário aberto
    """
    lpth_temporario = fpth_destino.with_name(f".{fpth_destino.name}.tmp")

    with open(lpth_temporario, "wb") as larq:
        ff_grava(larq)

    os.replace(lpth_temporario, fpth_destino)

# -------------------------------------------------------------------------------------
def guarda_previsao(fpth_diretorio: pathlib.Path, fdct_referencia: dict,
                    fdct_previsoes: dict) -> bool:
    """
    guarda a previsão de uma passada no histórico.

    :param fpth_diretorio: diretório do histórico do par (criado se preciso)
    :param fdct_referencia: o referencia.json da passada (precisa de
                            "referencia", "timestep_min" e "num_passos")
    :param fdct_previsoes: nome do backend -> previsão em dBZ
                           (passos, linhas, colunas)

    :returns: True se guardou; False (já logado) se não havia previsão
    """
    if not fdct_previsoes:
        M_LOG.info("[=] histórico: nenhuma previsão para guardar (sem chuva?).")
        return False

    fpth_diretorio.mkdir(parents=True, exist_ok=True)

    li_referencia = int(fdct_referencia["referencia"])

    ldct_arrays = {}
    for ls_nome_backend, lnp_previsao in fdct_previsoes.items():
        ldct_arrays[ls_nome_backend] = np.asarray(lnp_previsao, dtype=np.float32)

    lpth_previsao = fpth_diretorio / f"{li_referencia}{CS_EXTENSAO_PREVISAO}"
    _grava_atomico(lpth_previsao, lambda larq: np.savez_compressed(larq, **ldct_arrays))

    # o .json por último: marca a entrada como completa
    lby_json = json.dumps(fdct_referencia, ensure_ascii=False).encode("utf-8")
    lpth_json = fpth_diretorio / f"{li_referencia}{CS_EXTENSAO_REFERENCIA}"
    _grava_atomico(lpth_json, lambda larq: larq.write(lby_json))

    M_LOG.info(f"[=] histórico: previsão {li_referencia} guardada "
               f"({', '.join(ldct_arrays)}).")
    return True

# < leitura >----------------------------------------------------------------------------

def _le_entrada(fpth_json: pathlib.Path) -> typing.Optional[PrevisaoGuardada]:
    """
    lê o .json de uma entrada e confere que o .npz existe.

    :returns: a entrada, ou None (já logado) se incompleta/ilegível
    """
    lpth_previsao = fpth_json.with_suffix(CS_EXTENSAO_PREVISAO)

    if not lpth_previsao.is_file():
        M_LOG.warning(f"[!] histórico: {fpth_json.name} sem {lpth_previsao.name}.")
        return None

    try:
        ldct_referencia = json.loads(fpth_json.read_text())
        li_referencia = int(ldct_referencia["referencia"])

    except (OSError, ValueError, KeyError, TypeError) as le_erro:
        M_LOG.warning(f"[!] histórico: {fpth_json} ilegível: {le_erro}")
        return None

    return PrevisaoGuardada(li_referencia, ldct_referencia, lpth_previsao)

# -------------------------------------------------------------------------------------
def lista_previsoes(fpth_diretorio: pathlib.Path) -> list:
    """
    lista as entradas completas do histórico, da mais antiga para a mais
    nova.

    :param fpth_diretorio: diretório do histórico do par

    :returns: lista de PrevisaoGuardada (vazia se o diretório não existe)
    """
    if not fpth_diretorio.is_dir():
        return []

    llst_entradas = []

    # os temporários são ocultos (".<nome>.tmp") e não casam com "*.json"
    for lpth_json in fpth_diretorio.glob(f"*{CS_EXTENSAO_REFERENCIA}"):
        lt_entrada = _le_entrada(lpth_json)

        if lt_entrada is not None:
            llst_entradas.append(lt_entrada)

    llst_entradas.sort(key=lambda lt_entrada: lt_entrada.referencia)

    return llst_entradas

# -------------------------------------------------------------------------------------
def carrega_previsoes(ft_entrada: PrevisaoGuardada) -> dict:
    """
    lê os arrays de uma entrada.

    :param ft_entrada: entrada de lista_previsoes

    :returns: nome do backend -> previsão em dBZ (passos, linhas, colunas)
    """
    ldct_previsoes = {}

    with np.load(ft_entrada.caminho_previsao) as lnpz:
        for ls_nome_backend in lnpz.files:
            ldct_previsoes[ls_nome_backend] = lnpz[ls_nome_backend]

    return ldct_previsoes

# < limpeza >----------------------------------------------------------------------------

def calcula_alcance_segundos(fdct_referencia: dict) -> int:
    """
    até quantos segundos depois da referência a previsão vai (último passo).
    """
    return int(fdct_referencia["num_passos"]) * int(fdct_referencia["timestep_min"]) * 60

# -------------------------------------------------------------------------------------
def remove_previsoes_vencidas(fpth_diretorio: pathlib.Path, fi_observado_mais_novo: int,
                              fi_tolerancia_segundos: int) -> int:
    """
    apaga do histórico as previsões que não podem mais ser verificadas:

      - as que já passaram do horizonte (o último passo ficou mais de
        fi_tolerancia_segundos antes do volume observado mais novo);
      - as "do futuro" (referência depois do volume mais novo): só
        acontecem num replay/reset do ambiente de teste e nunca seriam
        verificadas nem apagadas pela regra acima.

    :param fpth_diretorio: diretório do histórico do par
    :param fi_observado_mais_novo: epoch UTC do volume observado mais novo
    :param fi_tolerancia_segundos: folga do espaçamento entre volumes

    :returns: quantas entradas foram apagadas
    """
    li_removidas = 0

    for lt_entrada in lista_previsoes(fpth_diretorio):
        li_fim_do_horizonte = (lt_entrada.referencia +
                               calcula_alcance_segundos(lt_entrada.dados_referencia))

        lb_vencida = fi_observado_mais_novo > li_fim_do_horizonte + fi_tolerancia_segundos
        lb_do_futuro = lt_entrada.referencia > fi_observado_mais_novo

        if not (lb_vencida or lb_do_futuro):
            continue

        # o .json primeiro: a entrada some da listagem antes do .npz
        lt_entrada.caminho_previsao.with_suffix(CS_EXTENSAO_REFERENCIA).unlink(missing_ok=True)
        lt_entrada.caminho_previsao.unlink(missing_ok=True)
        li_removidas += 1

    return li_removidas

# < the end >----------------------------------------------------------------------------

# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

unt_cache_extrapolacao

cache, por janela, das métricas da referência de extrapolação do untEval
(unt_extrapolacao): ela não depende dos modelos, custa ~3 s por janela 600x600 em CPU
e, como o split por bloco de dia é estável entre manifestos, os mesmos dias de teste
voltam a cada ciclo. Com um ano de dados (~30 mil janelas de teste) isso é ~1 dia por
avaliação na primeira vez e só as janelas novas depois.

guarda as MÉTRICAS (unt_verify.verifica_lead por passo) e as potências da nitidez
(unt_nitidez.potencias), não a previsão: 6 campos 600x600 por janela dariam centenas de
GB; as métricas são alguns KB.

layout: <diretorio>/<versao>/<R>_<A>/<preset>_<sha1 dos horários>.json, gravado de
forma atômica. <versao> é um hash de tudo que muda o resultado (parâmetros da
extrapolação, limiares/escalas da verificação, faixas da nitidez, CI_VERSAO_CACHE):
mudou o método, o cache antigo simplesmente deixa de ser lido. Arquivo ilegível =
recalcula.

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import hashlib
import json
import logging
import os
import pathlib
import typing

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_verify as ov

# model
import work.unt_extrapolacao as ux
import work.unt_nitidez as un

# < constants >--------------------------------------------------------------------------

# INCREMENTAR se o conteúdo gravado mudar de formato ou de significado sem que os
# parâmetros de versao_metodo() mudem
CI_VERSAO_CACHE = 1

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < chave >------------------------------------------------------------------------------

def versao_metodo() -> str:
    """
    hash curto de tudo que muda as métricas da extrapolação.
    """
    ldct = {"versao": CI_VERSAO_CACHE,
            "limiar_movimento_dbz": ux.CF_LIMIAR_MOVIMENTO_DBZ,
            "chuva_minima_db_mm_h": ux.CF_CHUVA_MINIMA_DB_MM_H,
            "valor_zero_db": ux.CF_VALOR_ZERO_DB,
            "limiares_dbz": list(ov.CT_LIMIARES_DBZ),
            "escalas_fss_km": list(ov.CT_ESCALAS_FSS_KM),
            "eco_dbz": ov.CF_ECHO_DBZ,
            "bandas_km": [list(lt) for lt in un.CT_BANDAS_KM]}

    return hashlib.sha1(json.dumps(ldct, sort_keys=True).encode()).hexdigest()[:12]

# -------------------------------------------------------------------------------------
def caminho(fs_diretorio: str, fjanela) -> pathlib.Path:
    """
    arquivo do cache de uma janela (unt_janelas.SJanela): todos os horários de entrada e
    de alvo entram na chave.
    """
    ls_horarios = ",".join(str(li) for li in tuple(fjanela.entradas) + tuple(fjanela.alvos))
    ls_hash = hashlib.sha1(ls_horarios.encode()).hexdigest()[:20]

    return (pathlib.Path(fs_diretorio) / versao_metodo() / f"{fjanela.radar}_{fjanela.alcance}" /
            f"{fjanela.preset}_{ls_hash}.json")

# < leitura e gravação >-----------------------------------------------------------------

def le(fpth: pathlib.Path) -> typing.Optional[dict]:
    """
    :returns: {"metricas": {passo: ...}, "potencias": {passo: {"previsto", "observado"}}}
              com os passos como int, ou None (ausente ou ilegível: recalcula)
    """
    try:
        ldct = json.loads(fpth.read_text())

        return {"metricas": {int(lk): lv for lk, lv in ldct["metricas"].items()},
                "potencias": {int(lk): lv for lk, lv in ldct["potencias"].items()}}

    except FileNotFoundError:
        return None

    except (OSError, ValueError, KeyError, TypeError, AttributeError) as le_erro:
        M_LOG.warning(f"[!] cache da extrapolação ilegível ({fpth}): {le_erro}; recalculando.")
        return None

# -------------------------------------------------------------------------------------
def grava(fpth: pathlib.Path, fdct: dict) -> None:
    """
    grava de forma atômica (temporário oculto + os.replace). Falha só gera aviso: o
    cache é otimização, nunca condição.
    """
    try:
        fpth.parent.mkdir(parents=True, exist_ok=True)

        lpth_temporario = fpth.with_name(f".{fpth.name}.{os.getpid()}.tmp")
        lpth_temporario.write_text(json.dumps(fdct))
        os.replace(lpth_temporario, fpth)

    except OSError as le_erro:
        M_LOG.warning(f"[!] cache da extrapolação não gravado ({fpth}): {le_erro}")

# < cálculo >----------------------------------------------------------------------------

def calcula(fnp_previsao_dbz, fnp_alvos_dbz, fs_metricas_por_passo) -> dict:
    """
    métricas e potências de uma previsão de extrapolação, no formato do cache.

    :param fnp_previsao_dbz: previsão (passos, H, W)
    :param fnp_alvos_dbz: alvos observados (passos, H, W)
    :param fs_metricas_por_passo: unt_avaliacao.metricas_por_passo (injetada: evita
                                  importar o unt_avaliacao, que importa o torch)
    """
    ldct_potencias = {}

    for li_passo in range(1, min(fnp_previsao_dbz.shape[0], fnp_alvos_dbz.shape[0]) + 1):
        lt = un.potencias(fnp_previsao_dbz[li_passo - 1], fnp_alvos_dbz[li_passo - 1])

        if lt is not None:
            ldct_potencias[li_passo] = {"previsto": lt[0], "observado": lt[1]}

    return {"metricas": fs_metricas_por_passo(fnp_previsao_dbz, fnp_alvos_dbz),
            "potencias": ldct_potencias}

# < the end >----------------------------------------------------------------------------

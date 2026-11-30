# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

unt_extrapolacao

referência de extrapolação (persistência lagrangiana) do untEval: optical flow de
Lucas-Kanade + extrapolação semi-lagrangiana do pySteps, portado de 25.oflow
(ofl_pysteps.py, o backend de melhor CSI36 do oflow nos sintéticos). A persistência
euleriana (repetir o último quadro) é uma referência fraca: o que justifica o Deep
Learning é ganhar da extrapolação do movimento, não do campo parado.

diferenças em relação ao ofl_pysteps, para a comparação com os backends de DL:
  - extrapola o campo INTEIRO (todo pixel válido, em mm/h), não só o que passa do
    limiar de chuva do oflow (36 dBZ): a verificação usa 20/30/36 dBZ;
  - o movimento é estimado sobre a chuva em dB dos pixels >= limiar de movimento
    (CF_LIMIAR_MOVIMENTO_DBZ, o padrão do oflMain), como no oflow;
  - o que entra pela borda da grade vem como "sem eco" (outval = 0 mm/h), não NaN, e
    os pixels fora da cobertura do último quadro saem NaN -- o mesmo que o
    unt_inferencia.preve_dbz faz com as redes, para que a máscara da verificação seja
    a mesma;
  - Z-R do unt_dados (200/1.6), não a conversão do pySteps.

pySteps é opcional: disponivel() diz se ele pode ser importado (o untEval pula a
referência com aviso se não).

2026.nov  mlabru  initial version (Linux/Python), portado de 25.oflow (ofl_pysteps)
"""
# < imports >----------------------------------------------------------------------------

# python library
import functools
import logging
import typing

# numPy
import numpy as np

# model
import work.unt_dados as ud

# < constants >--------------------------------------------------------------------------

# o movimento é estimado sobre os pixels >= este valor (dBZ): o campo amplo, com textura
# e mais estável que os núcleos (oflow: CF_LIMIAR_MOVIMENTO_DBZ_PADRAO)
CF_LIMIAR_MOVIMENTO_DBZ = 20.0

# chuva em dB para o Lucas-Kanade (recomendação do pySteps, como no ofl_pysteps): abaixo
# de CF_CHUVA_MINIMA_DB_MM_H vale CF_VALOR_ZERO_DB
CF_CHUVA_MINIMA_DB_MM_H = 0.1
CF_VALOR_ZERO_DB = -15.0

# o Lucas-Kanade do pySteps precisa de pelo menos 3 quadros
CI_MINIMO_QUADROS = 3

# menor intervalo relativo aceito (intervalo nulo dividiria o movimento por zero)
CF_INTERVALO_RELATIVO_MINIMO = 1e-3

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < pySteps >----------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _pysteps():
    """
    o módulo pysteps (importado uma vez; ImportError se ausente).
    """
    import pysteps

    return pysteps

# -------------------------------------------------------------------------------------
def disponivel() -> bool:
    """
    True se o pySteps pode ser importado.
    """
    try:
        _pysteps()

    except ImportError:
        return False

    return True

# < passos >-----------------------------------------------------------------------------

def chuva_em_db(fnp_chuva_mm_h: np.ndarray) -> np.ndarray:
    """
    10*log10(R), com CF_VALOR_ZERO_DB onde R < CF_CHUVA_MINIMA_DB_MM_H (o dB_transform do
    pySteps).
    """
    lnp_db = np.full(fnp_chuva_mm_h.shape, CF_VALOR_ZERO_DB, dtype=np.float64)
    lnp_chuva = fnp_chuva_mm_h >= CF_CHUVA_MINIMA_DB_MM_H
    lnp_db[lnp_chuva] = 10.0 * np.log10(fnp_chuva_mm_h[lnp_chuva])

    return lnp_db

# -------------------------------------------------------------------------------------
def campo_de_movimento(fnp_entradas_dbz: np.ndarray, ff_limiar_movimento_dbz: float) -> np.ndarray:
    """
    sequência em dB para o Lucas-Kanade: chuva só nos pixels >= limiar de movimento.

    :param fnp_entradas_dbz: (quadros, H, W) em dBZ, NaN fora da cobertura
    :returns: (quadros, H, W) em dB
    """
    with np.errstate(invalid="ignore"):
        lnp_acima = fnp_entradas_dbz >= ff_limiar_movimento_dbz

    lnp_chuva_mm_h = np.where(lnp_acima, ud.dbz_para_mm_h(fnp_entradas_dbz), 0.0)

    return chuva_em_db(lnp_chuva_mm_h)

# -------------------------------------------------------------------------------------
def intervalo_medio(ft_intervalos_relativos: typing.Optional[typing.Sequence],
                    fi_num_quadros: int) -> float:
    """
    duração média dos intervalos entre entradas, em passos nominais (o Lucas-Kanade junta
    os vetores de todos os pares; ofl_pysteps divide pela média).

    :param ft_intervalos_relativos: fi_num_quadros - 1 valores, ou None (série regular)

    :raises ValueError: número de intervalos errado ou intervalo não positivo
    """
    if ft_intervalos_relativos is None:
        return 1.0

    lnp_intervalos = np.asarray(ft_intervalos_relativos, dtype=np.float64)

    if lnp_intervalos.size != fi_num_quadros - 1:
        raise ValueError(f"{lnp_intervalos.size} intervalos para {fi_num_quadros} quadros")

    if np.any(lnp_intervalos < CF_INTERVALO_RELATIVO_MINIMO):
        raise ValueError(f"intervalo relativo não positivo: {lnp_intervalos.tolist()}")

    return float(lnp_intervalos.mean())

# -------------------------------------------------------------------------------------
def estima_movimento(fnp_entradas_dbz: np.ndarray, ff_limiar_movimento_dbz: float,
                     ft_intervalos_relativos: typing.Optional[typing.Sequence]=None) -> np.ndarray:
    """
    vetores (u, v) por pixel, em pixels por passo nominal; zero sem eco >= limiar.

    :returns: (2, H, W)
    """
    lnp_db = campo_de_movimento(fnp_entradas_dbz, ff_limiar_movimento_dbz)

    if not np.any(lnp_db > CF_VALOR_ZERO_DB):
        return np.zeros((2,) + fnp_entradas_dbz.shape[-2:])

    lf_lucas_kanade = _pysteps().motion.get_method("lucaskanade")
    lnp_vetores = lf_lucas_kanade(lnp_db)

    return lnp_vetores / intervalo_medio(ft_intervalos_relativos, fnp_entradas_dbz.shape[0])

# -------------------------------------------------------------------------------------
def preve_dbz(fnp_entradas_dbz: np.ndarray, fi_num_passos: int,
              ft_intervalos_relativos: typing.Optional[typing.Sequence]=None,
              ff_limiar_movimento_dbz: float=CF_LIMIAR_MOVIMENTO_DBZ) -> np.ndarray:
    """
    previsão por extrapolação do último quadro, no formato do unt_inferencia.preve_dbz.

    :param fnp_entradas_dbz: (quadros, H, W) em dBZ, do mais antigo para o mais novo,
                             NaN fora da cobertura
    :param fi_num_passos: passos nominais previstos
    :param ft_intervalos_relativos: duração de cada intervalo entre entradas, em passos
                                    nominais (None = série regular)
    :param ff_limiar_movimento_dbz: limiar do campo de movimento

    :returns: (passos, H, W) float32 em dBZ ("sem eco" = -32), NaN fora da cobertura do
              último quadro

    :raises ValueError: menos de CI_MINIMO_QUADROS entradas
    """
    if fnp_entradas_dbz.ndim != 3 or fnp_entradas_dbz.shape[0] < CI_MINIMO_QUADROS:
        raise ValueError(f"extrapolação: precisa de (>= {CI_MINIMO_QUADROS}, H, W), "
                         f"recebeu {fnp_entradas_dbz.shape}")

    lnp_vetores = estima_movimento(fnp_entradas_dbz, ff_limiar_movimento_dbz,
                                   ft_intervalos_relativos)

    lf_extrapolacao = _pysteps().nowcasts.get_method("extrapolation")
    lnp_previsao_mm_h = lf_extrapolacao(ud.dbz_para_mm_h(fnp_entradas_dbz[-1]), lnp_vetores,
                                        fi_num_passos, extrap_kwargs={"outval": 0.0})

    lnp_previsao_dbz = ud.mm_h_para_dbz(lnp_previsao_mm_h)
    lnp_previsao_dbz[:, ~ud.mascara_valida(fnp_entradas_dbz[-1])] = np.nan

    return lnp_previsao_dbz

# < the end >----------------------------------------------------------------------------

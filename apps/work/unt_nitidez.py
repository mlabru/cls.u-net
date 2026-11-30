# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

unt_nitidez

nitidez da previsão pelo espectro de potência radial (RAPSD, como o pysteps.utils.
spectral.rapsd): a potência do campo em cada faixa de comprimento de onda, na previsão e
no observado. A razão previsão / observado por faixa diz quanto da variabilidade
naquela escala a previsão preserva: 1 = tão nítida quanto o observado; < 1 = borrada
(a rede trocou detalhe por média); > 1 = ruído a mais.

por que: CSI/FSS em escala grande e o MAE premiam o borrão. Um modelo que espalha a
chuva acerta "na média" e perde os núcleos -- exatamente o que se viu no 2026-11
(pytorch com bias36 0,13 a +60). A nitidez é informativa no untEval (não entra no
portão).

campo: dBZ com o "sem eco" e tudo abaixo de 0 dBZ em 0, e 0 também fora da cobertura
(dos DOIS campos, para que a borda seja a mesma na previsão e no observado). Grade de
CF_KM_POR_PIXEL (1 km/pixel).

agregação (untEval): a potência de cada faixa é SOMADA em todas as janelas, na previsão
e no observado, e só então dividida (somas antes da razão, como o FSS).

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import typing

# numPy
import numpy as np

# < constants >--------------------------------------------------------------------------

# faixas de comprimento de onda (km): detalhe (núcleos), células, sistemas
CT_BANDAS_KM = ((2.0, 8.0), (8.0, 32.0), (32.0, 128.0))

# resolução da grade dos CAPPIs
CF_KM_POR_PIXEL = 1.0

# < espectro >---------------------------------------------------------------------------

def chave_banda(ft_banda: tuple) -> str:
    """
    (2.0, 8.0) -> "2-8".
    """
    return f"{ft_banda[0]:g}-{ft_banda[1]:g}"

# -------------------------------------------------------------------------------------
def prepara_campo(fnp_dbz: np.ndarray, fnp_valido: np.ndarray) -> np.ndarray:
    """
    dBZ -> campo do espectro: NaN, fora da cobertura comum e abaixo de 0 dBZ viram 0.

    :param fnp_dbz: campo 2D em dBZ
    :param fnp_valido: máscara 2D da cobertura comum (previsão e observado)
    """
    lnp = np.where(fnp_valido, np.nan_to_num(fnp_dbz, nan=0.0), 0.0)

    return np.maximum(lnp, 0.0).astype(np.float64)

# -------------------------------------------------------------------------------------
def comprimento_de_onda_km(ft_shape: tuple, ff_km_por_pixel: float=CF_KM_POR_PIXEL) -> np.ndarray:
    """
    comprimento de onda (km) de cada coeficiente da FFT 2D (inf no termo constante).
    """
    lnp_fy = np.fft.fftfreq(ft_shape[0], d=ff_km_por_pixel)
    lnp_fx = np.fft.fftfreq(ft_shape[1], d=ff_km_por_pixel)
    lnp_k = np.hypot(*np.meshgrid(lnp_fy, lnp_fx, indexing="ij"))

    with np.errstate(divide="ignore"):
        return np.where(lnp_k > 0.0, 1.0 / lnp_k, np.inf)

# -------------------------------------------------------------------------------------
def potencia_por_banda(fnp_campo: np.ndarray,
                       ft_bandas_km: typing.Sequence=CT_BANDAS_KM) -> dict:
    """
    potência espectral (|FFT|² / N) somada em cada faixa de comprimento de onda; a média
    do campo é removida antes (o termo constante não é escala nenhuma).

    :param fnp_campo: campo 2D já preparado (prepara_campo)

    :returns: {"2-8": potência, ...}
    """
    lnp_anomalia = fnp_campo - fnp_campo.mean()
    lnp_potencia = np.abs(np.fft.fft2(lnp_anomalia)) ** 2 / lnp_anomalia.size
    lnp_lambda = comprimento_de_onda_km(fnp_campo.shape)

    return {chave_banda(lt): float(lnp_potencia[(lnp_lambda >= lt[0]) & (lnp_lambda < lt[1])].sum())
            for lt in ft_bandas_km}

# -------------------------------------------------------------------------------------
def potencias(fnp_previsto_dbz: np.ndarray,
              fnp_observado_dbz: np.ndarray) -> typing.Optional[tuple]:
    """
    potência por faixa da previsão e do observado, na cobertura comum.

    :returns: (previsto, observado), cada um faixa -> potência; None sem pixel em comum
    """
    lnp_valido = np.isfinite(fnp_previsto_dbz) & np.isfinite(fnp_observado_dbz)

    if not lnp_valido.any():
        return None

    return (potencia_por_banda(prepara_campo(fnp_previsto_dbz, lnp_valido)),
            potencia_por_banda(prepara_campo(fnp_observado_dbz, lnp_valido)))

# < acumulação >-------------------------------------------------------------------------

class AcumuladorNitidez:
    """
    somas da potência por faixa, na previsão e no observado, de um (rótulo, passo).
    """
    def __init__(self):
        self.previsto = {}
        self.observado = {}
        self.janelas = 0

    def adiciona(self, fnp_previsto_dbz: np.ndarray, fnp_observado_dbz: np.ndarray) -> None:
        """
        :param fnp_previsto_dbz: previsão 2D em dBZ (NaN fora da cobertura)
        :param fnp_observado_dbz: observado 2D em dBZ (NaN fora da cobertura)
        """
        lt_potencias = potencias(fnp_previsto_dbz, fnp_observado_dbz)

        if lt_potencias is not None:
            self.adiciona_potencias(*lt_potencias)

    def adiciona_potencias(self, fdct_previsto: dict, fdct_observado: dict) -> None:
        """
        soma potências já calculadas (potencias(), ou lidas do cache da extrapolação).
        """
        for ldct_soma, ldct in ((self.previsto, fdct_previsto), (self.observado, fdct_observado)):
            for ls_banda, lf in ldct.items():
                ldct_soma[ls_banda] = ldct_soma.get(ls_banda, 0.0) + lf

        self.janelas += 1

    def razoes(self) -> dict:
        """
        previsão / observado por faixa (None se o observado não tem potência na faixa).
        """
        return {ls_banda: (self.previsto[ls_banda] / lf_obs if lf_obs > 0.0 else None)
                for ls_banda, lf_obs in self.observado.items()}

# -------------------------------------------------------------------------------------
def acumula(fdct_previsoes: dict, fnp_alvos: np.ndarray, fdct_acumuladores: dict) -> None:
    """
    soma a potência de cada rótulo e passo.

    :param fdct_previsoes: rótulo -> previsão (passos, H, W) em dBZ
    :param fnp_alvos: alvos observados (passos, H, W) em dBZ
    :param fdct_acumuladores: rótulo -> passo -> AcumuladorNitidez (atualizado aqui)
    """
    for ls_rotulo, lnp_previsao in fdct_previsoes.items():
        for li_passo in range(1, min(lnp_previsao.shape[0], fnp_alvos.shape[0]) + 1):
            lacum = fdct_acumuladores.setdefault(ls_rotulo, {}).setdefault(
                li_passo, AcumuladorNitidez())
            lacum.adiciona(lnp_previsao[li_passo - 1], fnp_alvos[li_passo - 1])

# -------------------------------------------------------------------------------------
def resume(fdct_acumuladores: dict) -> dict:
    """
    rótulo -> passo (texto) -> faixa -> razão previsão / observado.
    """
    return {ls_rotulo: {str(li_passo): lacum.razoes()
                        for li_passo, lacum in sorted(ldct_por_passo.items())}
            for ls_rotulo, ldct_por_passo in fdct_acumuladores.items()}

# < the end >----------------------------------------------------------------------------

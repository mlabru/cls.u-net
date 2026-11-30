# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_unt_extrapolacao
testes da referência de extrapolação do untEval (Lucas-Kanade + semi-lagrangiana do
pySteps): translação pura bem prevista, máscara de cobertura igual à das redes, campo
sem eco, intervalos irregulares e entradas inválidas

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# numPy
import numpy as np

# pytest
import pytest

pytest.importorskip("pysteps")

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_verify as ov

# model
import work.unt_extrapolacao as ux

# < helpers >----------------------------------------------------------------------------

CI_LADO = 96


def _nucleo(fi_coluna: int) -> np.ndarray:
    """
    núcleo de 45 dBZ sobre eco fraco texturizado, centrado na coluna dada; o resto é
    "sem eco" (-32).
    """
    lnp_lin, lnp_col = np.mgrid[:CI_LADO, :CI_LADO]
    lnp_dist2 = (lnp_lin - 48) ** 2 + (lnp_col - fi_coluna) ** 2

    lnp = np.full((CI_LADO, CI_LADO), -32.0, dtype=np.float32)
    lnp[lnp_dist2 < 400] = 25.0 + (lnp_col[lnp_dist2 < 400] % 5)
    lnp[lnp_dist2 < 60] = 45.0

    return lnp


def _sequencia(fi_inicio: int, fi_quadros: int, fi_passo_px: int) -> np.ndarray:
    return np.stack([_nucleo(fi_inicio + li * fi_passo_px) for li in range(fi_quadros)])

# < testes >-----------------------------------------------------------------------------

def test_translacao_ganha_da_persistencia():
    lnp_todos = _sequencia(20, 10, 3)
    lnp_entradas, lnp_alvos = lnp_todos[:4], lnp_todos[4:]

    lnp_previsao = ux.preve_dbz(lnp_entradas, 6)
    assert (6, CI_LADO, CI_LADO) == lnp_previsao.shape
    assert np.float32 == lnp_previsao.dtype

    lnp_persistencia = np.repeat(lnp_entradas[-1:], 6, axis=0)
    ldct_extr = ov.verifica_lead(lnp_previsao, lnp_alvos[5], 6)
    ldct_pers = ov.verifica_lead(lnp_persistencia, lnp_alvos[5], 6)

    lf_extr = ldct_extr["limiares"]["36"]["csi"]
    lf_pers = ldct_pers["limiares"]["36"]["csi"]
    assert lf_extr > 0.6 and lf_extr > lf_pers + 0.3


def test_fora_da_cobertura_sai_nan_e_borda_entra_sem_eco():
    lnp_entradas = _sequencia(20, 4, 3)
    lnp_entradas[:, :, :8] = np.nan

    lnp_previsao = ux.preve_dbz(lnp_entradas, 3)

    assert np.all(np.isnan(lnp_previsao[:, :, :8]))
    # dentro da cobertura, nada de NaN: o que entra pela borda é "sem eco"
    assert np.all(np.isfinite(lnp_previsao[:, :, 8:]))
    assert np.nanmin(lnp_previsao) == pytest.approx(-32.0)


def test_sem_eco_acima_do_limiar_de_movimento_e_persistencia():
    lnp_entradas = np.full((4, 32, 32), -32.0, dtype=np.float32)
    lnp_entradas[:, 10:14, 10:14] = 15.0

    assert not np.any(ux.estima_movimento(lnp_entradas, ux.CF_LIMIAR_MOVIMENTO_DBZ))

    lnp_previsao = ux.preve_dbz(lnp_entradas, 2)
    np.testing.assert_allclose(lnp_previsao[1], lnp_entradas[-1], atol=1e-3)


def test_intervalos_irregulares_dividem_o_movimento():
    lnp_entradas = _sequencia(20, 4, 4)

    lnp_regular = ux.estima_movimento(lnp_entradas, ux.CF_LIMIAR_MOVIMENTO_DBZ)
    lnp_lento = ux.estima_movimento(lnp_entradas, ux.CF_LIMIAR_MOVIMENTO_DBZ, (2.0, 2.0, 2.0))

    np.testing.assert_allclose(lnp_lento, lnp_regular / 2.0)


def test_entradas_invalidas():
    with pytest.raises(ValueError, match="precisa de"):
        ux.preve_dbz(_sequencia(20, 2, 3), 6)

    with pytest.raises(ValueError, match="intervalos"):
        ux.intervalo_medio((1.0, 1.0), 4)

    with pytest.raises(ValueError, match="não positivo"):
        ux.intervalo_medio((1.0, 0.0, 1.0), 4)

    assert 1.0 == ux.intervalo_medio(None, 4)
    assert ux.disponivel()

# < the end >----------------------------------------------------------------------------

# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_unt_nitidez
testes da nitidez por espectro de potência (unt_nitidez): campo igual = 1, campo
borrado < 1 nas escalas pequenas, máscara de cobertura comum e agregação por somas

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# numPy
import numpy as np

# sciPy
from scipy import ndimage

# model
import work.unt_nitidez as un

# < helpers >----------------------------------------------------------------------------

def _campo(fi_semente: int=0, fi_lado: int=128) -> np.ndarray:
    """
    eco texturizado (ruído suavizado) em dBZ, com "sem eco" (-32) onde fraco.
    """
    lrng = np.random.default_rng(fi_semente)
    lnp = ndimage.gaussian_filter(lrng.normal(size=(fi_lado, fi_lado)), 2.0) * 60.0 + 20.0
    lnp[lnp < 10.0] = -32.0

    return lnp.astype(np.float32)

# < testes >-----------------------------------------------------------------------------

def test_campo_igual_tem_razao_1():
    lacum = un.AcumuladorNitidez()
    lacum.adiciona(_campo(), _campo())

    for lf in lacum.razoes().values():
        assert abs(lf - 1.0) < 1e-12


def test_campo_borrado_perde_potencia_nas_escalas_pequenas():
    lnp_obs = _campo()
    lnp_borrado = ndimage.gaussian_filter(lnp_obs, 3.0)

    lacum = un.AcumuladorNitidez()
    lacum.adiciona(lnp_borrado, lnp_obs)
    ldct = lacum.razoes()

    # o borrão some com o detalhe (2-8 km) muito mais que com as escalas grandes
    assert ldct["2-8"] < 0.2
    assert ldct["2-8"] < ldct["8-32"] <= ldct["32-128"] + 1e-9


def test_fora_da_cobertura_de_qualquer_campo_nao_conta():
    lnp_obs = _campo()
    lnp_prev = lnp_obs.copy()
    lnp_prev[:, :40] = np.nan        # previsão sem dado à esquerda
    lnp_obs_alterado = lnp_obs.copy()
    lnp_obs_alterado[:, :40] = 99.0  # o observado muda onde a previsão não tem dado

    lacum = un.AcumuladorNitidez()
    lacum.adiciona(lnp_prev, lnp_obs_alterado)

    # a cobertura comum é a mesma nos dois: o resto é idêntico, razão 1
    for lf in lacum.razoes().values():
        assert abs(lf - 1.0) < 1e-12

    # sem nenhum pixel em comum: a janela não conta
    lacum_vazio = un.AcumuladorNitidez()
    lacum_vazio.adiciona(np.full((8, 8), np.nan), _campo(fi_lado=8))
    assert 0 == lacum_vazio.janelas and {} == lacum_vazio.razoes()


def test_acumula_soma_antes_da_razao():
    lnp_a, lnp_b = _campo(1), _campo(2)
    ldct_acum = {}

    # rótulo "x": passo 1 igual ao observado, passo 2 nulo (sem eco)
    lnp_prev = np.stack([lnp_a, np.full_like(lnp_a, -32.0)])
    un.acumula({"x": lnp_prev}, np.stack([lnp_a, lnp_b]), ldct_acum)
    ldct = un.resume(ldct_acum)

    assert ["1", "2"] == list(ldct["x"])
    assert abs(ldct["x"]["1"]["2-8"] - 1.0) < 1e-12
    assert 0.0 == ldct["x"]["2"]["2-8"]
    assert "2-8" == un.chave_banda((2.0, 8.0))

# < the end >----------------------------------------------------------------------------

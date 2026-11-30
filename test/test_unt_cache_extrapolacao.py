# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_unt_cache_extrapolacao
testes do cache das métricas da extrapolação (unt_cache_extrapolacao): chave por
horários, versão do método, ida e volta, arquivo ilegível

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import json
import logging

# pytest
import pytest

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_verify as ov

# model
import work.unt_cache_extrapolacao as ucx
import work.unt_janelas as uj

# < helpers >----------------------------------------------------------------------------

def _janela(fi_inicio: int=1000) -> uj.SJanela:
    return uj.SJanela("STI", 250, "nwc250v2", tuple(fi_inicio + 600 * li for li in range(4)),
                      tuple(fi_inicio + 600 * li for li in range(4, 10)), 0, "teste")

# < testes >-----------------------------------------------------------------------------

def test_caminho_depende_dos_horarios_e_da_versao(tmp_path, monkeypatch):
    lpth_a = ucx.caminho(str(tmp_path), _janela(1000))

    assert lpth_a == ucx.caminho(str(tmp_path), _janela(1000))
    assert lpth_a != ucx.caminho(str(tmp_path), _janela(1600))
    assert "STI_250" == lpth_a.parent.name
    assert lpth_a.name.startswith("nwc250v2_")

    # mudou o método (ex.: um limiar novo na verificação): outro diretório de versão
    monkeypatch.setattr(ov, "CT_LIMIARES_DBZ", ov.CT_LIMIARES_DBZ + (45.0,))
    assert lpth_a.parent.parent.name != ucx.caminho(str(tmp_path), _janela(1000)).parent.parent.name


def test_ida_e_volta_com_passos_inteiros(tmp_path):
    lpth = ucx.caminho(str(tmp_path), _janela())
    ldct = {"metricas": {1: {"lead": 1}, 6: {"lead": 6}},
            "potencias": {1: {"previsto": {"2-8": 1.0}, "observado": {"2-8": 2.0}}}}

    assert ucx.le(lpth) is None
    ucx.grava(lpth, ldct)

    assert ldct == ucx.le(lpth)
    # sem temporários sobrando
    assert [lpth.name] == [lp.name for lp in lpth.parent.iterdir()]


def test_arquivo_ilegivel_recalcula(tmp_path, caplog):
    lpth = ucx.caminho(str(tmp_path), _janela())
    lpth.parent.mkdir(parents=True)
    lpth.write_text("{quebrado")

    with caplog.at_level(logging.WARNING):
        assert ucx.le(lpth) is None
    assert "ilegível" in caplog.text

    lpth.write_text(json.dumps({"metricas": {}}))
    assert ucx.le(lpth) is None

# < the end >----------------------------------------------------------------------------

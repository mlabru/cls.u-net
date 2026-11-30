# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

untListSeq

ferramenta de diagnóstico: NÃO gera nowcast, só inspeciona o catálogo SQLite (o mesmo
que o untMain.py lê) e mostra quais sequências estão prontas para os backends (CAPPIs
presentes, radar catalogado, target mais novo que --max-age). Script fino: o código é o
de cls_common.nowcast.nwc_listseq, o mesmo do oflListSeq do 25.oflow, no modo por
sequência (o untMain.py não tem o modo operacional do oflow) e com as variáveis
UNT_CATALOG_DB / UNT_CAPPI_DIR como padrão.

$ python untListSeq.py [--catalog catalog.db] [--cappi-dir ./data/cappi]
                       [-r CGU] [-a 250] [--all] [--max-age 7200]

2026.nov  mlabru  código movido para cls_common.nowcast.nwc_listseq (era uma cópia do
                  oflListSeq)
2026.out  mlabru  portado de 25.oflow (oflListSeq), sem mudança de lógica.
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging
import sys

# diagnóstico do catálogo (pacote comum cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_listseq as nls

# < constants >--------------------------------------------------------------------------

# prefixo das variáveis de ambiente do projeto (UNT_CATALOG_DB, UNT_CAPPI_DIR)
CS_PREFIXO = "UNT"

# -------------------------------------------------------------------------------------
def main() -> int:
    """
    lista as sequências e diz quais estão prontas (modo por sequência).

    :returns: 0 se há ao menos uma válida, 1 caso contrário
    """
    return nls.main(fs_prefixo=CS_PREFIXO, fb_operacional=False)

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(main())

# < the end >----------------------------------------------------------------------------

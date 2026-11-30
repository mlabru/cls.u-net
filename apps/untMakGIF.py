# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

untMakGIF

monta os GIFs animados a partir dos frames PNG gravados pelo untMain.py: um GIF por
backend (<nome>_<backend>.gif) e o GIF montado (<nome>_mosaico.gif). Script fino: o
código é o de cls_common.nowcast.nwc_makgif, o mesmo do oflMakGIF do 25.oflow.

$ python untMakGIF.py -i ./saida -s ./out -f nowcast.gif [--idade-minima 0]

2026.nov  mlabru  código movido para cls_common.nowcast.nwc_makgif (era uma cópia do
                  oflMakGIF; a correção do --idade-minima não chegava ao oflow, nem o
                  painel de persistência ao u-net)
2026.nov  mlabru  imports cls_common.* (pacote do repo cls.common, via CLS_PYLIB)
2026.out  mlabru  portado de 25.oflow (oflMakGIF); backends pytorch, rainnet e smaat
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging
import sys

# GIFs (pacote comum cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_makgif as nmg

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(nmg.main())

# < the end >----------------------------------------------------------------------------

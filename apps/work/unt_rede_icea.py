# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

unt_rede_icea

rede própria do backend "pytorch" (linha de pesquisa ICEA-Google, issue #231), com os
princípios das sessões de capacitação (relatório, seção 7.3.3):
  (i)   U-Net: downsampling em 4 níveis + upsampling com skip connections (blocos
        próprios: Sobe/SaidaConv1x1, desde 2026.nov; antes Up/OutConv do pytorch_unet
        vendorizado, GPL-3.0 -- os nomes dos parâmetros são os mesmos, então os
        checkpoints antigos carregam sem conversão);
  (ii)  blocos residuais em cada nível (fluxo do gradiente);
  (iii) lead time como entrada: one-hot dos passos em canais constantes empilhados
        ("codificação temporal por canais empilhados", 2ª sessão), então UM modelo
        cobre +10..+60 min, previsão direta (sem recursão);
  (iv)  saída em logits de bins de intensidade, treinada com entropia cruzada
        (unt_treino) em vez de MSE;
  (v)   cabeças de saída por variável: por ora só "refletividade"; descargas
        elétricas entram com a issue #226 (canais_extras na entrada idem).

PROTÓTIPO para a avaliação comparativa: a arquitetura final será consolidada depois
das próximas sessões da parceria.

2026.nov  mlabru  DuplaConv/Sobe/SaidaConv1x1 próprios no lugar de Up/OutConv do
                  pytorch_unet (GPL-3.0): a rede própria não depende mais de código GPL
2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# pyTorch
import torch
from torch import nn


# < blocos >-----------------------------------------------------------------------------

class BlocoResidual(nn.Module):
    """
    conv3x3-BN-ReLU-conv3x3-BN + atalho (1x1 se o número de canais muda), ReLU no fim.
    """
    def __init__(self, fi_entrada: int, fi_saida: int):
        super().__init__()

        self.ramo = nn.Sequential(
            nn.Conv2d(fi_entrada, fi_saida, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fi_saida),
            nn.ReLU(inplace=True),
            nn.Conv2d(fi_saida, fi_saida, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fi_saida))

        if fi_entrada == fi_saida:
            self.atalho = nn.Identity()
        else:
            self.atalho = nn.Sequential(nn.Conv2d(fi_entrada, fi_saida, kernel_size=1, bias=False),
                                        nn.BatchNorm2d(fi_saida))

        self.ativacao = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ativacao(self.ramo(x) + self.atalho(x))

# -------------------------------------------------------------------------------------
def _pilha_residual(fi_entrada: int, fi_saida: int, fi_blocos: int) -> nn.Sequential:
    """
    fi_blocos blocos residuais; o primeiro ajusta o número de canais.
    """
    llst_blocos = [BlocoResidual(fi_entrada, fi_saida)]

    for _ in range(fi_blocos - 1):
        llst_blocos.append(BlocoResidual(fi_saida, fi_saida))

    return nn.Sequential(*llst_blocos)

# -------------------------------------------------------------------------------------
class DuplaConv(nn.Module):
    """
    (conv3x3-BN-ReLU) x 2, a primeira com fi_meio canais de saída. O Sequential se chama
    double_conv para que o state_dict tenha as chaves dos checkpoints feitos com o Up do
    pytorch_unet (sobeN.conv.double_conv.{0,1,3,4}.*).
    """
    def __init__(self, fi_entrada: int, fi_saida: int, fi_meio: int):
        super().__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(fi_entrada, fi_meio, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fi_meio),
            nn.ReLU(inplace=True),
            nn.Conv2d(fi_meio, fi_saida, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fi_saida),
            nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)

# -------------------------------------------------------------------------------------
class Sobe(nn.Module):
    """
    um nível do decodificador: upsampling bilinear x2 da entrada profunda, concatenação
    com o skip (skip primeiro) e DuplaConv com fi_entrada // 2 canais no meio.

    :param fi_entrada: canais depois da concatenação (profunda + skip)
    """
    def __init__(self, fi_entrada: int, fi_saida: int):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DuplaConv(fi_entrada, fi_saida, fi_entrada // 2)

    def forward(self, fprofunda: torch.Tensor, fskip: torch.Tensor) -> torch.Tensor:
        lsubida = self.up(fprofunda)

        # grade ímpar num nível (não acontece com múltiplos de 32): completa com zeros
        li_falta_h = fskip.shape[-2] - lsubida.shape[-2]
        li_falta_w = fskip.shape[-1] - lsubida.shape[-1]

        if li_falta_h or li_falta_w:
            lsubida = nn.functional.pad(lsubida, [li_falta_w // 2, li_falta_w - li_falta_w // 2,
                                                  li_falta_h // 2, li_falta_h - li_falta_h // 2])

        return self.conv(torch.cat([fskip, lsubida], dim=1))

# -------------------------------------------------------------------------------------
class SaidaConv1x1(nn.Module):
    """
    conv 1x1 para os logits (o atributo conv mantém a chave cabecas.<var>.conv.*).
    """
    def __init__(self, fi_entrada: int, fi_saida: int):
        super().__init__()

        self.conv = nn.Conv2d(fi_entrada, fi_saida, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

# < rede >-------------------------------------------------------------------------------

class RedeICEA(nn.Module):
    """
    U-Net residual condicionada ao lead time.

    forward(x, lead): x (B, quadros + 1 máscara + canais_extras, H, W); lead (B,) int64
    em [0, num_leads). Devolve logits (B, num_classes, H, W). H e W múltiplos de 16.
    """
    def __init__(self, fi_canais_entrada: int=5, fi_num_leads: int=6, fi_num_classes: int=10,
                 fi_largura_base: int=32, fi_blocos_por_nivel: int=2, fi_canais_extras: int=0):
        super().__init__()

        self.num_leads = fi_num_leads

        l1, l2, l3, l4, l5 = (fi_largura_base * m for m in (1, 2, 4, 8, 16))
        li_entrada = fi_canais_entrada + fi_canais_extras + fi_num_leads

        self.inicio = _pilha_residual(li_entrada, l1, fi_blocos_por_nivel)

        self.pool = nn.MaxPool2d(2)
        self.desce1 = _pilha_residual(l1, l2, fi_blocos_por_nivel)
        self.desce2 = _pilha_residual(l2, l3, fi_blocos_por_nivel)
        self.desce3 = _pilha_residual(l3, l4, fi_blocos_por_nivel)
        # upsampling bilinear => o fundo tem metade dos canais
        self.desce4 = _pilha_residual(l4, l5 // 2, fi_blocos_por_nivel)

        self.sobe1 = Sobe(l5, l4 // 2)
        self.sobe2 = Sobe(l4, l3 // 2)
        self.sobe3 = Sobe(l3, l2 // 2)
        self.sobe4 = Sobe(l2, l1)
        self.refina = _pilha_residual(l1, l1, 1)

        # cabeças por variável prevista
        self.cabecas = nn.ModuleDict({"refletividade": SaidaConv1x1(l1, fi_num_classes)})

    def _canais_de_lead(self, flead: torch.Tensor, ft_shape: tuple) -> torch.Tensor:
        """
        one-hot do lead em canais constantes: (B, num_leads, H, W).
        """
        lone_hot = nn.functional.one_hot(flead, self.num_leads).to(dtype=torch.float32)

        return lone_hot[:, :, None, None].expand(-1, -1, ft_shape[-2], ft_shape[-1])

    def forward(self, x: torch.Tensor, flead: torch.Tensor) -> torch.Tensor:
        lcanais_lead = self._canais_de_lead(flead, x.shape).to(dtype=x.dtype)
        x = torch.cat([x, lcanais_lead], dim=1)

        x1 = self.inicio(x)
        x2 = self.desce1(self.pool(x1))
        x3 = self.desce2(self.pool(x2))
        x4 = self.desce3(self.pool(x3))
        x5 = self.desce4(self.pool(x4))

        x = self.sobe1(x5, x4)
        x = self.sobe2(x, x3)
        x = self.sobe3(x, x2)
        x = self.refina(self.sobe4(x, x1))

        return self.cabecas["refletividade"](x)

# < the end >----------------------------------------------------------------------------

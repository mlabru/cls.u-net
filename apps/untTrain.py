# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

untTrain

treina UM backend (pytorch, rainnet ou smaat) sobre um manifesto de janelas
(untJanelas) e grava o checkpoint CANDIDATO em <modelos>/<backend>/. O atual.pt (o que
a produção usa) não muda: a promoção é do untPromove, depois do untEval. --promove
aponta atual.pt direto para o candidato (só para dev/testes).

roda com ou sem GPU: --device auto escolhe cuda se houver, senão cpu. Em cpu, use
recortes menores e redes estreitas (ex.: --recorte 128 --largura-base 16); no host de
treino com GPU, os valores do config.ini (recorte 256, largura 64 = artigos).

fluxo de main():
  1. lê o manifesto e os hiperparâmetros (CLI > config.ini > defaults);
  2. monta os datasets de treino e validação (unt_dataset); peso_bins = auto (pytorch)
     é calculado aqui, das frequências dos alvos de treino;
  3. treina (unt_treino): seleção da melhor época pela métrica do rollout na validação
     (ou pela perda), estado gravado a cada época em
     <modelos>/<backend>/<backend>.retomada.pt (--retoma continua dali);
  4. grava o checkpoint (pesos da época escolhida, hiperparâmetros, transformação,
     histórico, tempo de treino, passos, device, escopo radar/alcance, sha256 do
     manifesto, commit git) e o resumo .json ao lado; apaga o arquivo de retomada.

várias sementes (--sementes 42,44,45): treina um candidato por semente, um depois do
outro, sobre os MESMOS manifesto, datasets e hiperparâmetros. Comparar arquiteturas
pede a variação entre sementes: em 2026-10 a métrica do rainnet oscilou de 0,14 a 0,39
entre épocas e ~1/3 das sementes colapsa. Os candidatos levam no checkpoint e no .json
o grupo ("grupo_sementes": backend + hash de hparams, manifesto e lista de sementes,
estável entre execuções) e a "semente_pedida"; o untEval, com os candidatos em
--checkpoint, resume o grupo em média ± desvio ("sementes" do comparacao.json). Cada
semente tem a sua retomada (<backend>.s<N>.retomada.pt); com --retoma, as sementes do
grupo já gravadas são puladas. Uma semente cuja semente EFETIVA já foi usada no grupo
(o reinício após colapso anda de 1 em 1: 42 -> 43 -> 44) é pulada, e os reinícios
também pulam as já usadas: dois candidatos nunca saem da mesma semente.

código de saída: 0 se gravou o(s) checkpoint(s); 1 se algum falhou.

$ python untTrain.py -b rainnet --janelas data/janelas/janelas.csv
                     [--cappi-dir ./data/cappi] [--modelos-dir ./data/modelos]
                     [--config config.ini] [--device auto] [--epocas N] [--batch N]
                     [--lr X] [--recorte PX] [--largura-base N] [--workers N]
                     [--amostras-por-epoca N] [--semente N | --sementes N,N,...]
                     [--selecao metrica|perda] [--clip-grad X] [--retoma] [--promove]

2026.nov  mlabru  --sementes: um candidato por semente, com grupo_sementes e
                  semente_pedida no checkpoint (resumo média ± desvio no untEval)
2026.out  mlabru  semente fixada antes de construir a rede (inicialização reprodutível);
                  rede colapsada no início -> recomeça com a semente seguinte
2026.out  mlabru  treino interrompido por lotes não finitos (TreinoDivergiu) -> rc 1
2026.out  mlabru  --retoma (estado por época), --selecao, --clip-grad, peso_bins = auto;
                  métrica e passos no log, no checkpoint e no .json
2026.out  mlabru  grava candidato sem promover (--promove só em dev); escopo e
                  proveniência no checkpoint e no .json
2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import argparse
import hashlib
import json
import logging
import pathlib
import sys
import typing

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_catalog as oc

# model
import work.unt_config as uc
import work.unt_dataset as uds
import work.unt_device as ue
import work.unt_janelas as uj
import work.unt_modelos as um
import work.unt_treino as ut

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < argumentos >-------------------------------------------------------------------------

def arg_parse(flst_argv: typing.Optional[list]=None) -> argparse.Namespace:
    """
    lê os argumentos da linha de comando. Os opcionais de treino ficam None quando
    omitidos, para que valha o config.ini.

    :param flst_argv: argumentos (None = sys.argv)

    :returns: argumentos lidos
    """
    lparser = argparse.ArgumentParser(
        description="Treina um backend de nowcasting por Deep Learning "
                    "(pytorch, rainnet ou smaat) sobre um manifesto de janelas")

    lparser.add_argument("-b", "--backend", type=str, required=True, choices=um.CT_BACKENDS,
                         help="backend a treinar")
    lparser.add_argument("--janelas", type=str, required=True,
                         help="manifesto de janelas (.csv do untJanelas)")
    lparser.add_argument("--cappi-dir", type=str, default=oc.diretorio_cappi_padrao("UNT"),
                         help="diretório dos CAPPI (.npy)")
    lparser.add_argument("--modelos-dir", type=str, default=um.diretorio_modelos_padrao(),
                         help="raiz dos checkpoints (<dir>/<backend>/)")
    lparser.add_argument("--config", type=str, default=None,
                         help="config.ini; padrão ./config.ini se existir")
    lparser.add_argument("--device", type=str, default=None,
                         help="auto, cpu, cuda, cuda:N ou mps")
    lparser.add_argument("--epocas", type=int, default=None)
    lparser.add_argument("--batch", type=int, default=None)
    lparser.add_argument("--lr", type=float, default=None)
    lparser.add_argument("--paciencia", type=int, default=None)
    lparser.add_argument("--recorte", dest="recorte_px", type=int, default=None,
                         help="lado do recorte (px, múltiplo de 32; 0 = grade inteira)")
    lparser.add_argument("--largura-base", type=int, default=None,
                         help="largura do 1º nível da rede (64 = artigos)")
    lparser.add_argument("--workers", type=int, default=None,
                         help="processos do DataLoader")
    lparser.add_argument("--amostras-por-epoca", type=int, default=None,
                         help="itens de treino por época (0 = todos)")
    lparser.add_argument("--semente", type=int, default=None)
    lparser.add_argument("--sementes", type=str, default=None,
                         help="várias sementes, separadas por vírgula: um candidato por "
                              "semente (variação entre sementes no untEval)")
    lparser.add_argument("--threads", type=int, default=0,
                         help="threads do torch em cpu (0 = todas as CPUs)")
    lparser.add_argument("--selecao", type=str, default=None,
                         choices=(um.CS_SELECAO_METRICA, um.CS_SELECAO_PERDA),
                         help="critério da melhor época / early stopping")
    lparser.add_argument("--clip-grad", type=float, default=None,
                         help="norma máxima do gradiente (0 = sem corte)")
    lparser.add_argument("--retoma", action="store_true",
                         help="continua o treino interrompido "
                              "(<modelos>/<backend>/<backend>.retomada.pt), se existir")
    lparser.add_argument("--promove", action="store_true",
                         help="aponta atual.pt para o checkpoint gravado, sem passar "
                              "pelo untEval/untPromove (só dev/testes)")

    return lparser.parse_args(flst_argv)

# < passos de main() >-------------------------------------------------------------------

def lista_sementes(fargs: argparse.Namespace) -> typing.Optional[list]:
    """
    --sementes -> lista de inteiros distintos (None = uma semente só, a de sempre).

    :raises ValueError: lista inválida, repetida, com uma só semente, ou junto de
                        --semente/--promove
    """
    if fargs.sementes is None:
        return None

    try:
        llst = [int(ls) for ls in fargs.sementes.split(",") if ls.strip()]

    except ValueError as le_erro:
        raise ValueError(f"--sementes inválido: {fargs.sementes}") from le_erro

    if len(llst) < 2 or len(set(llst)) != len(llst):
        raise ValueError(f"--sementes: ao menos 2 sementes distintas ({fargs.sementes})")

    if fargs.semente is not None or fargs.promove:
        raise ValueError("--sementes não combina com --semente nem com --promove")

    return llst

# -------------------------------------------------------------------------------------
def sobrescritos_da_cli(fargs: argparse.Namespace) -> dict:
    """
    hiperparâmetros dados na linha de comando (None = não dado).
    """
    return {"device": fargs.device,
            "epocas": fargs.epocas,
            "batch": fargs.batch,
            "lr": fargs.lr,
            "paciencia": fargs.paciencia,
            "recorte_px": fargs.recorte_px,
            "largura_base": fargs.largura_base,
            "workers": fargs.workers,
            "amostras_por_epoca": fargs.amostras_por_epoca,
            "semente": fargs.semente,
            "selecao": fargs.selecao,
            "clip_grad": fargs.clip_grad}

# -------------------------------------------------------------------------------------
def caminho_retomada(fs_modelos_dir: str, fs_backend: str) -> pathlib.Path:
    """
    <modelos>/<backend>/<backend>.retomada.pt (um por backend; apagado no fim).
    """
    return pathlib.Path(fs_modelos_dir) / fs_backend / f"{fs_backend}.retomada.pt"

# -------------------------------------------------------------------------------------
def caminho_retomada_semente(fs_modelos_dir: str, fs_backend: str,
                             fi_semente: int) -> pathlib.Path:
    """
    <modelos>/<backend>/<backend>.s<semente>.retomada.pt (--sementes: uma por semente;
    não casa com <backend>_*.pt, o padrão dos candidatos no unt_treino.sh).
    """
    return (pathlib.Path(fs_modelos_dir) / fs_backend /
            f"{fs_backend}.s{fi_semente}.retomada.pt")

# -------------------------------------------------------------------------------------
def grupo_sementes(fdct_hparams: dict, fs_manifesto_sha256: str, flst_sementes: list) -> str:
    """
    identificador do grupo de --sementes: backend + hash dos hiperparâmetros (sem a
    semente), do manifesto e da lista de sementes. O mesmo comando dá o mesmo grupo, o
    que permite ao --retoma pular as sementes já gravadas.
    """
    ldct_hparams = {ls: lx for ls, lx in fdct_hparams.items() if "semente" != ls}
    ls_texto = json.dumps([ldct_hparams, fs_manifesto_sha256, sorted(flst_sementes)],
                          sort_keys=True, default=str)

    return f"{fdct_hparams['backend']}-{hashlib.sha1(ls_texto.encode()).hexdigest()[:12]}"

# -------------------------------------------------------------------------------------
def sementes_gravadas(fs_modelos_dir: str, fs_backend: str, fs_grupo: str) -> dict:
    """
    candidatos já gravados de um grupo de --sementes (lidos dos .json).

    :returns: semente pedida -> semente efetiva
    """
    ldct = {}

    for lpth_json in (pathlib.Path(fs_modelos_dir) / fs_backend).glob(f"{fs_backend}_*.json"):
        try:
            ldct_resumo = json.loads(lpth_json.read_text())

        except (OSError, ValueError):
            continue

        if fs_grupo == ldct_resumo.get("grupo_sementes"):
            ldct[ldct_resumo["semente_pedida"]] = ldct_resumo["hparams"]["semente"]

    return ldct

# -------------------------------------------------------------------------------------
def resolve_peso_bins(fargs: argparse.Namespace, fds_treino, fdct_hparams: dict) -> None:
    """
    passo 2b: peso_bins = auto -> pesos das frequências dos alvos de treino (gravados
    nos hparams, logo no checkpoint).

    :raises ValueError: alvos sem nenhum pixel válido
    """
    if um.CS_PESO_BINS_AUTO != fdct_hparams.get("peso_bins"):
        return

    fdct_hparams["peso_bins"] = uds.calcula_pesos_bins(fds_treino.janelas, fargs.cappi_dir,
                                                       fdct_hparams["bins_dbz"])

# -------------------------------------------------------------------------------------
def monta_datasets(fargs: argparse.Namespace, flst_janelas: list, fdct_hparams: dict,
                   ftransformacao) -> tuple:
    """
    passo 2: datasets de treino (aleatório) e de validação (determinístico).
    """
    lds_treino = uds.JanelasDataset(uj.filtra_split(flst_janelas, uj.CS_SPLIT_TREINO),
                                    fargs.cappi_dir, fdct_hparams, ftransformacao,
                                    fb_treino=True)
    lds_validacao = uds.JanelasDataset(uj.filtra_split(flst_janelas, uj.CS_SPLIT_VALIDACAO),
                                       fargs.cappi_dir, fdct_hparams, ftransformacao,
                                       fb_treino=False)

    M_LOG.info(f"[+] {fdct_hparams['backend']}: {len(lds_treino)} itens de treino, "
               f"{len(lds_validacao)} de validação (modo {fdct_hparams['modo']}).")

    return lds_treino, lds_validacao

# -------------------------------------------------------------------------------------
def loga_epoca(fdct_registro: dict) -> None:
    """
    uma linha de log por época.
    """
    lf_val = fdct_registro["perda_validacao"]
    ls_val = "-" if lf_val is None else f"{lf_val:.5f}"

    lf_metrica = fdct_registro["metrica_validacao"]
    ls_metrica = "-" if lf_metrica is None else f"{lf_metrica:.4f}"

    M_LOG.info(f"[=] época {fdct_registro['epoca']:3d}  treino={fdct_registro['perda_treino']:.5f}  "
               f"val={ls_val}  métrica={ls_metrica}  lr={fdct_registro['lr']:.2e}  "
               f"passos={fdct_registro['passos']}  {fdct_registro['duracao_s']:.1f}s")

# -------------------------------------------------------------------------------------
def proveniencia(fargs: argparse.Namespace, flst_janelas: list) -> dict:
    """
    de onde veio o modelo: escopo radar/alcance do manifesto, sha256 do manifesto e
    commit do código.
    """
    return {"manifesto": str(fargs.janelas),
            "manifesto_sha256": um.sha256_de_arquivo(fargs.janelas),
            "escopo": um.escopo_das_janelas(flst_janelas),
            "git_commit": um.commit_git()}

# -------------------------------------------------------------------------------------
def grava_historico(fpth_checkpoint: pathlib.Path, fresultado: ut.SResultadoTreino,
                    fdct_hparams: dict, fdct_proveniencia: dict) -> None:
    """
    passo 4b: <checkpoint>.json com hiperparâmetros, proveniência e histórico (leitura
    humana; o untMain lê dele o escopo, sem carregar os pesos).
    """
    ldct = {"checkpoint": fpth_checkpoint.name,
            "backend": fdct_hparams["backend"],
            "hparams": fdct_hparams,
            **fdct_proveniencia,
            "melhor_epoca": fresultado.epoca,
            "criterio_selecao": fresultado.criterio,
            "perda_validacao": fresultado.perda_validacao,
            "metrica_validacao": fresultado.metrica_validacao,
            "passos": fresultado.passos,
            "tempo_treino_s": fresultado.tempo_treino_s,
            "historico": fresultado.historico}

    fpth_checkpoint.with_suffix(".json").write_text(json.dumps(ldct, indent=2,
                                                               ensure_ascii=False))

# -------------------------------------------------------------------------------------
def treina_com_tentativas(fargs: argparse.Namespace, fdct_hparams: dict, fds_treino,
                          fds_validacao, fdevice, fpth_retomada: pathlib.Path,
                          fs_manifesto_sha256: str,
                          fset_evitar: frozenset=frozenset()) -> ut.SResultadoTreino:
    """
    passo 3: constrói a rede (semente antes: a inicialização também é reprodutível) e
    treina. Rede colapsada no início (TreinoColapsou) -> nova rede com a semente
    seguinte (pulando as de fset_evitar), até tentativas_colapso vezes; a semente usada
    fica nos hparams.

    :raises ValueError, TreinoDivergiu: do treino
    :raises TreinoColapsou: colapsou em todas as tentativas
    """
    li_tentativas = fdct_hparams.get("tentativas_colapso", 1)

    for li_tentativa in range(1, li_tentativas + 1):
        ut.fixa_semente(fdct_hparams["semente"])
        lrede = um.constroi_rede(fdct_hparams)

        if 1 == li_tentativa:
            M_LOG.info(f"[+] {fargs.backend}: {um.conta_parametros(lrede):,} parâmetros.")

        try:
            return ut.treina(lrede, fds_treino, fds_validacao, fdct_hparams, fdevice,
                             ff_ao_fim_da_epoca=loga_epoca, fpth_retomada=fpth_retomada,
                             fb_retoma=fargs.retoma,
                             fdct_identidade=ut.identidade_retomada(fdct_hparams,
                                                                    fs_manifesto_sha256))
        except ut.TreinoColapsou as le_erro:
            if li_tentativa == li_tentativas:
                raise ut.TreinoColapsou(f"{le_erro} em {li_tentativas} tentativa(s)") \
                    from le_erro

            li_seguinte = fdct_hparams["semente"] + 1
            while li_seguinte in fset_evitar:
                li_seguinte += 1

            M_LOG.warning(f"[!] semente {fdct_hparams['semente']}: {le_erro}; "
                          f"recomeçando com a semente {li_seguinte}.")
            fdct_hparams["semente"] = li_seguinte

    raise AssertionError("inalcançável")

# -------------------------------------------------------------------------------------
def treina_e_grava(fargs: argparse.Namespace, fdct_hparams: dict, fds_treino, fds_validacao,
                   fdevice, ftransformacao, fpth_retomada: pathlib.Path,
                   fdct_proveniencia: dict,
                   fset_evitar: frozenset=frozenset()) -> typing.Optional[pathlib.Path]:
    """
    passos 3 e 4 de UMA semente: treina e grava o checkpoint candidato (atual.pt só
    muda com --promove) e o .json; apaga a retomada.

    :returns: caminho do checkpoint, ou None (já logado) se o treino falhou
    """
    if fpth_retomada.exists() and not fargs.retoma:
        M_LOG.warning(f"[!] {fpth_retomada.name} existe e será sobrescrito (use --retoma "
                      f"para continuar aquele treino).")

    try:
        lresultado = treina_com_tentativas(fargs, fdct_hparams, fds_treino, fds_validacao,
                                           fdevice, fpth_retomada,
                                           fdct_proveniencia["manifesto_sha256"], fset_evitar)
    except (ValueError, ut.TreinoDivergiu, ut.TreinoColapsou) as le_erro:
        M_LOG.error(f"[x] {le_erro}")
        return None

    lpth_checkpoint = um.salva_checkpoint(fargs.modelos_dir, fdct_hparams, lresultado.rede,
                                          ftransformacao,
                                          {"epoca": lresultado.epoca,
                                           "criterio_selecao": lresultado.criterio,
                                           "perda_validacao": lresultado.perda_validacao,
                                           "metrica_validacao": lresultado.metrica_validacao,
                                           "passos": lresultado.passos,
                                           "historico": lresultado.historico,
                                           "tempo_treino_s": lresultado.tempo_treino_s,
                                           "device": str(fdevice),
                                           **fdct_proveniencia},
                                          fb_promove=fargs.promove)
    grava_historico(lpth_checkpoint, lresultado, fdct_hparams, fdct_proveniencia)
    fpth_retomada.unlink(missing_ok=True)

    M_LOG.info(f"[✓] checkpoint {lpth_checkpoint} (época {lresultado.epoca} pela "
               f"{lresultado.criterio}, perda {lresultado.perda_validacao:.5f}, "
               f"{lresultado.tempo_treino_s:.0f}s, semente {fdct_hparams['semente']}, escopo "
               f"{','.join(fdct_proveniencia['escopo']['pares'])}).")

    if fargs.promove:
        M_LOG.warning(f"[!] --promove: atual.pt aponta para {lpth_checkpoint.name} sem "
                      f"avaliação.")
    else:
        M_LOG.info(f"[+] candidato (não promovido): avalie com untEval --checkpoint "
                   f"{fargs.backend}_candidato={lpth_checkpoint} e promova com "
                   f"untPromove.")

    return lpth_checkpoint

# -------------------------------------------------------------------------------------
def treina_sementes(fargs: argparse.Namespace, flst_sementes: list, fdct_hparams: dict,
                    fds_treino, fds_validacao, fdevice, ftransformacao,
                    fdct_proveniencia: dict) -> int:
    """
    --sementes: um candidato por semente (ver o topo do módulo).

    :returns: 0 se todas as sementes têm candidato; 1 se alguma falhou
    """
    ls_grupo = grupo_sementes(fdct_hparams, fdct_proveniencia["manifesto_sha256"],
                              flst_sementes)
    ldct_gravadas = (sementes_gravadas(fargs.modelos_dir, fargs.backend, ls_grupo)
                     if fargs.retoma else {})
    lset_usadas = set(ldct_gravadas.values())
    llst_falhas = []

    M_LOG.info(f"[+] grupo {ls_grupo}: sementes {flst_sementes}"
               f"{f' (já gravadas: {sorted(ldct_gravadas)})' if ldct_gravadas else ''}.")

    for li_semente in flst_sementes:
        if li_semente in ldct_gravadas:
            continue

        if li_semente in lset_usadas:
            M_LOG.warning(f"[!] semente {li_semente} já usada no grupo (reinício após colapso "
                          f"de outra semente); pulada para não duplicar um candidato.")
            continue

        ldct_hparams = dict(fdct_hparams, semente=li_semente)
        fds_treino.semente = li_semente

        lpth_checkpoint = treina_e_grava(
            fargs, ldct_hparams, fds_treino, fds_validacao, fdevice, ftransformacao,
            caminho_retomada_semente(fargs.modelos_dir, fargs.backend, li_semente),
            {**fdct_proveniencia, "grupo_sementes": ls_grupo, "semente_pedida": li_semente},
            frozenset(lset_usadas))

        if lpth_checkpoint is None:
            llst_falhas.append(li_semente)
            continue

        lset_usadas.add(ldct_hparams["semente"])

    if llst_falhas:
        M_LOG.error(f"[x] grupo {ls_grupo}: sem candidato para as sementes {llst_falhas}.")
        return 1

    M_LOG.info(f"[✓] grupo {ls_grupo} completo: avalie os candidatos juntos no untEval "
               f"(--checkpoint {fargs.backend}_s<N>=<candidato> para cada um); o resumo "
               f"média ± desvio sai em \"sementes\" do comparacao.json.")

    return 0

# < main >-------------------------------------------------------------------------------

def main(flst_argv: typing.Optional[list]=None) -> int:
    """
    treina e grava o checkpoint (ver o fluxo no topo do módulo).

    :returns: 0 se gravou o(s) checkpoint(s), 1 caso contrário
    """
    largs = arg_parse(flst_argv)

    try:
        llst_sementes = lista_sementes(largs)

    except ValueError as le_erro:
        M_LOG.error(f"[x] {le_erro}")
        return 1

    # 1. manifesto e hiperparâmetros
    llst_janelas, ldct_manifesto = uj.le_manifesto(largs.janelas)

    ldct_hparams = um.hiperparametros(uc.carrega(largs.config), largs.backend,
                                      ldct_manifesto["num_entradas"],
                                      ldct_manifesto["num_alvos"],
                                      sobrescritos_da_cli(largs))

    ldevice = ue.escolhe_device(ldct_hparams["device"])
    ue.configura_threads_cpu(ldevice, largs.threads)
    M_LOG.info(f"[+] device: {ue.descreve(ldevice)}")

    # 2. datasets
    ltransformacao = um.transformacao_padrao(ldct_hparams)
    lds_treino, lds_validacao = monta_datasets(largs, llst_janelas, ldct_hparams,
                                               ltransformacao)

    if 0 == len(lds_treino):
        M_LOG.error(f"[x] nenhuma janela de treino em {largs.janelas}.")
        return 1

    try:
        resolve_peso_bins(largs, lds_treino, ldct_hparams)

    except ValueError as le_erro:
        M_LOG.error(f"[x] {le_erro}")
        return 1

    # 3-4. treino e checkpoint(s)
    ldct_proveniencia = proveniencia(largs, llst_janelas)

    if llst_sementes is None:
        lpth_checkpoint = treina_e_grava(largs, ldct_hparams, lds_treino, lds_validacao,
                                         ldevice, ltransformacao,
                                         caminho_retomada(largs.modelos_dir, largs.backend),
                                         ldct_proveniencia)
        return 0 if lpth_checkpoint is not None else 1

    return treina_sementes(largs, llst_sementes, ldct_hparams, lds_treino, lds_validacao,
                           ldevice, ltransformacao, ldct_proveniencia)

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(main())

# < the end >----------------------------------------------------------------------------

"""
App Streamlit - Aula sobre grafeno: pristino, 1 defeito e anel removido.

Como rodar:
    pip install "streamlit>=1.40"
    streamlit run app_grafeno.py

Estrutura de pastas esperada (ao lado deste arquivo):
    media/
        pristino_tensao.mp4      pristino_md.mp4
        defeito_tensao.mp4       defeito_md.mp4
        anel_tensao.mp4          anel_md.mp4
        xray_pristino.png        xray_vacancia.png
Se algum arquivo faltar, o app avisa qual nome esperava (ou voce pode
trocar os nomes no bloco CONFIG logo abaixo).
"""

import random
from pathlib import Path

import streamlit as st

# ----------------------------------------------------------------------------
# CONFIG - edite aqui
# ----------------------------------------------------------------------------
MEDIA = Path(__file__).parent / "media"

CENARIOS = {
    "Pristino": {
        "emoji": "🟢",
        "descricao": "Rede hexagonal perfeita, sem defeitos. "
                     "Todos os átomos de carbono com hibridização sp² e três vizinhos.",
        "tensao": MEDIA / "pristino_tensao.mp4",
        "md": MEDIA / "pristino_md.mp4",

    },
    "Com um defeito (vacância)": {
        "emoji": "🟡",
        "descricao": "Um único átomo removido. Cria ligações pendentes e "
                     "distorção local da rede (reconstrução).",
        "tensao": MEDIA / "defeito_tensao.mp4",
        "md": MEDIA / "defeito_md.mp4",

    },
    "Anel inteiro removido": {
        "emoji": "🔴",
        "descricao": "Seis átomos (um hexágono) removidos"
                     "A concentradação de tensões é mais severa.",
        "tensao": MEDIA / "anel_tensao.mp4",
        "md": MEDIA / "anel_md.mp4",

    },
}

# Preencha com os seus numeros (deixe None enquanto nao tiver)
RESULTADOS = {
    "Pristino": {"Módulo de Young (GPa)": 820, "Resistência (GPa)": 139.5, "Deformação na fratura (%)": 29.6},
    "Com um defeito (vacância)": {"Módulo de Young (GPa)": 815, "Resistência (GPa)": 86, "Deformação na fratura (%)": 13},
    "Anel inteiro removido": {"Módulo de Young (GPa)": 807, "Resistência (GPa)": 79, "Deformação na fratura (%)": 11.6},
}

# Quiz
XRAY_A = MEDIA / "xray_pristino.jpg"
XRAY_B = MEDIA / "xray_vacancia.jpg"
PERGUNTA = "Qual das duas estruturas apresenta maior resistência mecânica?"
ALTERNATIVAS = {
    "A": "A estrutura 1",
    "B": "A estrutura 2",
    "C": "As duas são equivalentes",
}
RESPOSTA_CORRETA = "A"  # troque se quiser

FEEDBACK = {
    "A": "Exatamente! A estrutura mais próxima do grafeno pristino apresenta maior resistência mecânica.",
    "B": "Cuidado, observe o padrão de anéis no centro da estrutura.",
    "C": "Cuidado, observe atentamente ambas as estruturas. Qual é a diferença entre elas?"
}



# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def achar(caminho: Path):
    """Acha o arquivo ignorando extensão e maiúsculas/minúsculas."""
    if caminho.exists():
        return caminho
    if MEDIA.exists():
        for f in MEDIA.iterdir():
            if f.stem.lower() == caminho.stem.lower():
                return f
    return None

def mostrar_video(caminho: Path, legenda: str = ""):
    if caminho.exists():
        st.video(str(caminho), loop=True, autoplay=True, muted=True)
        if legenda:
            st.caption(legenda)
    else:
        st.warning(f"Vídeo não encontrado: `{caminho.name}` (pasta `media/`)")


def mostrar_imagem(caminho: Path, legenda: str = "", largura: int = 350):
    arq = achar(caminho)
    if arq:
        st.image(str(arq), caption=legenda, width=largura)
    else:
        st.warning(f"Imagem não encontrada: `{caminho.name}` (pasta `media/`)")

@st.cache_resource
def votos_globais():
    """Contador compartilhado entre todos os alunos conectados ao mesmo servidor."""
    return {"A": 0, "B": 0, "C": 0}


# ----------------------------------------------------------------------------
# Páginas
# ----------------------------------------------------------------------------
def pagina_intro():
    st.title("Grafeno sob tensão: o papel dos defeitos")
    st.markdown(
        """
        O grafeno é uma monocamada de carbono com propriedades mecânicas
        extraordinárias. Mas **o que acontece quando a rede deixa de ser perfeita?**

        Nesta aula vamos comparar três cenários simulados por dinâmica molecular:
        """
    )
    cols = st.columns(3)
    for col, (nome, c) in zip(cols, CENARIOS.items()):
        with col:
            st.subheader(f"{c['emoji']} {nome}")
            st.write(c["descricao"])
    st.info("Pergunta guia: **como um defeito muda a rigidez, a resistência "
            "e a forma como o material quebra?**")


def pagina_cenario():
    st.title("Explorando cada cenário")
    nome = st.radio("Escolha o cenário:", list(CENARIOS), horizontal=True)
    c = CENARIOS[nome]
    st.write(c["descricao"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📈 Curva tensão × deformação")
        mostrar_video(c["tensao"])
    with col2:
        st.subheader("🔬 Trajetória de MD")
        mostrar_video(c["md"])



def pagina_comparacao():
    st.title("Comparando os três cenários")
    tipo = st.radio("O que comparar?", ["Curvas tensão × deformação", "Trajetórias de MD"],
                    horizontal=True)
    chave = "tensao" if tipo.startswith("Curvas") else "md"
    cols = st.columns(3)
    for col, (nome, c) in zip(cols, CENARIOS.items()):
        with col:
            st.markdown(f"**{c['emoji']} {nome}**")
            mostrar_video(c[chave])

    st.divider()
    st.subheader("Propriedades Mecânicas")
    tabela = {nome: vals for nome, vals in RESULTADOS.items()}
    import pandas as pd
    df = pd.DataFrame(tabela).T
    if df.isna().all().all():
        st.caption("Preencha o dicionário RESULTADOS no topo do arquivo para exibir a tabela.")
    else:
        try:
            st.dataframe(df, use_container_width=True)
        except TypeError:
            st.dataframe(df)

def pagina_quiz():
    st.title("Observe as duas imagens de microscopia eletrônica de transmissão abaixo.")

    # Ordem fixa: pristino primeiro, vacância depois
    imgs = [XRAY_A, XRAY_B]

    col1, col2 = st.columns(2)

    with col1:
        mostrar_imagem(imgs[0], "Estrutura 1")

    with col2:
        mostrar_imagem(imgs[1], "Estrutura 2")

    st.subheader(PERGUNTA)

    escolha = st.radio(
        "Escolha uma alternativa:",
        list(ALTERNATIVAS),
        format_func=lambda k: f"{k}) {ALTERNATIVAS[k]}",
        index=None,
        key="quiz_escolha",
    )

    if st.button("Responder", disabled=escolha is None):
        if not st.session_state.get("respondeu"):
            votos_globais()[escolha] += 1
            st.session_state.respondeu = True
        st.session_state.resposta = escolha

    if st.session_state.get("resposta"):
        r = st.session_state.resposta
        if r == RESPOSTA_CORRETA:
            st.success(FEEDBACK[r])
        else:
            st.error(FEEDBACK[r])
# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Grafeno e defeitos", page_icon="🧪", layout="wide")

PAGINAS = {
    "Cenários": pagina_cenario,
    "Comparação": pagina_comparacao,
    "Quiz": pagina_quiz,
}
with st.sidebar:
    st.header("Navegação")
    escolha_pagina = st.radio("Seção", list(PAGINAS), label_visibility="collapsed")

PAGINAS[escolha_pagina]()

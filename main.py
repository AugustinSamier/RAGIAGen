
import requests
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
import numpy as np
from langchain.utils.math import cosine_similarity



os.environ["OPENAI_API_KEY"]= ""
LANGCHAIN_TRACING_V2="true"
LANGCHAIN_API_KEY= ""


PAGES = [
    "Intelligence_artificielle_générative",
    "Transformeur_génératif_préentraîné",
    "Google_Gemini",
    "Grand_modèle_de_langage",
    "ChatGPT",
    "LLaMA",
    "Réseaux_antagonistes_génératifs",
    "Apprentissage_auto-supervisé",
    "Apprentissage_par_renforcement",
    "DALL-E",
    "Midjourney",
    "Stable_Diffusion"
]


def get_wikipedia_page(title: str):
    """
    Retrieve the full text content of a Wikipedia page.

    :param title: str - Title of the Wikipedia page.
    :return: str - Full text content of the page as raw string.
    """
    # Wikipedia API endpoint
    URL = "https://fr.wikipedia.org/w/api.php"

    # Parameters for the API request
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": True,
    }

    # Custom User-Agent header to comply with Wikipedia's best practices
    headers = {"User-Agent": "RAG_project/0.0.1"}

    response = requests.get(URL, params=params, headers=headers)
    data = response.json()

    # Extracting page content
    page = next(iter(data["query"]["pages"].values()))
    return page["extract"] if "extract" in page else None

def get_retriever():
    pages=[get_wikipedia_page(pa) for pa in PAGES]
    textSplitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200,length_function=len)
    chunks=[]
    sourceList=[]
    for page in pages:
        chunk=textSplitter.split_text(page)
        chunks.extend(chunk)
        sourceList.append(len(chunk))

    embChunks=np.array(emb.embed_documents(chunks))
    return chunks,embChunks,sourceList

k_questions=5
reformule_prompt = f"""Tu es un expert en reformulation de questions. \
Tu es excellent pour reformuler les questions car tu captures toujours l'idée la plus importante de la question. \
Tu reformules toujours la question en {k_questions} questions différentes. \

Voici une question :
"""

def sourcesMaker(sourceList,index):
    l=0
    for i,sourcelen in enumerate(sourceList):
        if l<=index<=l+sourcelen:
            return PAGES[i]
        else:
            l+=sourcelen

def retrieve_document(question,chunks,embChunks,sourceList):
    reformulate=llm.invoke(reformule_prompt+question).content
    reformulatedQuestions=reformulate.split("\n")
    embQuestions=np.array(emb.embed_documents(reformulatedQuestions))
    chunkN=[]
    sources=[]
    for q in embQuestions:
        q2=q.reshape(1,-1)
        sims=cosine_similarity(q2,embChunks)[0]
        sorted=np.argsort(sims)[::-1]
        for index in sorted:
            if index not in chunkN:
                best=index
                break
        chunkN.append(best)
        source=sourcesMaker(sourceList,best)
        if source not in sources:
            sources.append(source)
    return [chunks[n] for n in chunkN],sources

def create_prompt(demonstrations,question):
    prompt = """Tu es un expert en intelligence artificielle générative. \
    Tu es excellent pour répondre aux questions sur l'IA générative car tu utilises différents documents comme contexte. \
    Tu utilises le contexte pour répondre à la question. \
    Voici les documents utiles pour répondre à la question : \
    """
    for demo in demonstrations:
        prompt+=f"{demo}\n"
    prompt+="Voici une question: "+question
    return prompt

def rag_answer(question,embChunks,chunks,sourceList):
    demonstrations,sources=retrieve_document(question=question,embChunks=embChunks,chunks=chunks,sourceList=sourceList)
    prompt=create_prompt(demonstrations=demonstrations,question=question)
    for chu in llm.stream(prompt):
        print(chu.content,end="")

    print("\n\nSources: \n")
    for source in sources:
        print(f"https://fr.wikipedia.org/wiki/{source}")

if __name__ == "__main__":
    print('Building retriever...')
    emb=OpenAIEmbeddings()
    llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0.0,
        max_tokens=500
    )
    chunks,embChunks,sourceList=get_retriever()

    try:
        while True:
            print('-' * 50)
            print('Posez une question :')
            question = input('> ')
            print()
            rag_answer(question,embChunks,chunks,sourceList)
            print('\n')

    except KeyboardInterrupt:
        print("\nExiting...")

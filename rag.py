import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ======================
# CONFIG
# ======================
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "my_pdf_collector"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# 👉 Add your Groq API key here
with open("grokapi.txt", "r") as f:
    GROQ_API_KEY = f.read().strip()


# ======================
# LOAD EMBEDDINGS
# ======================
embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embedding,
    collection_name=COLLECTION_NAME
)

# ======================
# LLM (GROQ)
# ======================
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.3-70b-versatile"
)

# ======================
# PROMPT
# ======================
prompt = ChatPromptTemplate.from_template("""
You are a professional hospital assistant AI.

Answer ONLY using the given context.
If the answer is not in the context, say "Not available in hospital records."

Give short, clear, human-like answers.

Context:
{context}

Question:
{question}
""")

# ======================
# STREAMLIT UI
# ======================
st.set_page_config(page_title="🏥 Hospital AI Chatbot", layout="centered")
st.title("🩺 Hospital AI Chat Assistant (RAG + LLM)")

if "messages" not in st.session_state:
    st.session_state.messages = []

# show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# user input
query = st.chat_input("Ask your hospital question...")

# ======================
# CHAT LOGIC
# ======================
if query:
    # show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # retrieve top docs
    docs = vectorstore.similarity_search(query, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    # generate answer using LLM
    response = llm.invoke(
        prompt.format(context=context, question=query)
    )

    answer = response.content

    # show assistant message
    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})






# from langchain_community.document_loaders import PyMuPDFLoader
# from langchain_text_splitters import  RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_chroma import Chroma

# pdf_path="RAG_Dataset_Hospital.pdf"
# chroma_db="./chroma_db"
# collection_db="my_pdf_collector"
# Chunk_size=100
# chunk_overlap=20
# EMBEDDING_MODEL = "paraphrase-MiniLM-L3-v2"
# loader=PyMuPDFLoader(pdf_path)
# page=loader.load()
# CHROMA_DIR = "./chroma_db"
# EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# split=RecursiveCharacterTextSplitter(
#     chunk_size=Chunk_size,
#     chunk_overlap=chunk_overlap,
#     separators=["\n","\n\n"," ",". ",""]
# )
# chunks=split.split_documents(page)
# embedding=HuggingFaceEmbeddings(
#     model_name=EMBEDDING_MODEL,
#     model_kwargs={"device": "cpu"}
#     # encoding_kwargs={"normalize_embeddings":True}
# )
# vector_data=embedding.embed_query("hello this is kiran ")
# vectorstore = Chroma.from_documents(
#     documents=chunks,
#     embedding=embedding,
#     collection_name=collection_db,
#     persist_directory=chroma_db
# )
# QUERY = "What was the doctor timings"
# TOP_K = 3

# results = vectorstore.similarity_search_with_score(QUERY, k=TOP_K)

# for doc, score in results:
#     # print("Score:", score)
#     print("Content Preview:\n", doc.page_content[:200])
#     print("-" * 60)
    
# retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

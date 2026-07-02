import os
from langchain_community.document_loaders import PyPDFLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings


###################
# from langchain_community.document_loaders import TextLoader, DirectoryLoader

# loader = DirectoryLoader("src\data", glob="**/*.pdf", loader_cls=TextLoader)
# docs = loader.load()

# UnicodeDecodeError: 'charmap' codec can't decode byte 0x90 in position 415: character maps to <undefined>
#############

###################
# from langchain_community.document_loaders import UnstructuredHTMLLoader

# loader = UnstructuredHTMLLoader("data/wellsfargo_10k.html")
# docs = loader.load()

######################

# def load_all_pdfs(folder="src\data"):
#     docs = []
#     for file in os.listdir(folder):
#         if file.endswith(".pdf"):
#             path = os.path.join(folder, file)
#             loader = PyPDFLoader(path)
#             docs.extend(loader.load())
#     return docs

# docs = load_all_pdfs()
#####################


# pip install pypdf
pdfloader = PyPDFLoader(file_path="C:\\Users\\naban\\src\\rag-one\\src\\data\\10k.pdf")
docs = pdfloader.load()
# print(docs)
# print(len(docs)) -- shows number of pages in the pdf
print(docs[0])

# splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
# chunks = splitter.split_documents(docs)

# vectorstore = Chroma.from_documents(
#     chunks,
#     embedding=OpenAIEmbeddings(),
#     persist_directory="vectorstore"
# )

# vectorstore.persist()
# print("Ingestion complete!")

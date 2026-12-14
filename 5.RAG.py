import hashlib
from pypdf import PdfReader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    encode_kwargs={
        "normalize_embeddings": True
    }
)

vector_db = Chroma(
    collection_metadata={
        'hnsw:space': 'cosine' # 1 - cosine similarity
    },
    collection_name='medical_data',
    persist_directory='./chroma', # tells chroma to create a directory named chroma inside our directory
    embedding_function=model,
)

def generate_ids(docs):
    return [
        hashlib.md5(
            f"{doc.metadata['source']}:{doc.metadata['page']}:{index}:{doc.page_content}".encode()
        ).hexdigest()
        for index, doc in enumerate(docs)
    ]

# read pdf file
def read_pdf(file_path):
    docs = []
    reader = PdfReader(file_path)
    for i, page in enumerate(reader.pages):
        doc = Document(
                page_content=page.extract_text(), 
                metadata={
                    "page": i + 1,
                    "source": file_path,
                    }
                )
        docs.append(doc)

    return docs

# tokenize the pdf texts
def tokenize_text(docs):
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10
    )
    tokenized_splitted_text = text_splitter.split_documents(docs)
    return tokenized_splitted_text

# load an embedding model
def load_embedding_model():
    embedding_model = HuggingFaceEmbeddings
    return embedding_model


def main():
    docs = read_pdf('steroid-hormones.pdf')
    chunks = tokenize_text(docs)
    ids = generate_ids(chunks)
   
    vector_db.add_documents(
        chunks,
        ids=ids # pass ids to prevent saving duplicate chunks into db
    )

    while True:
        user_input = input("Ask something: (or type 'q' to quit): ").strip().lower()
        if user_input == 'q':
            break

        result_chunks = vector_db.similarity_search_with_score(user_input, k=3)

        for index, chunk in enumerate(result_chunks):
            print(chunk, index)



if __name__ == '__main__':
    main()
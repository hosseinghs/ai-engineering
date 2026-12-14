import os
import dotenv
import hashlib
from pypdf import PdfReader
from openai import OpenAI, api_key
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

dotenv.load_dotenv() # load environment variables from .env file

api_key = os.getenv('GROQ_API_KEY')
base_url = os.getenv('GROQ_API_ADDRESS')
groq_model = os.getenv('GROQ_MODEL')

client = OpenAI(api_key = api_key, base_url = base_url)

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

def llm(user_query,context):
    system_prompt = f""" You are a medical information assistant. answer the user questions following these ruels:
    1.Base your answer only on provided sources.
    2.If the source dont contain relevant information, say "I don't know".
    3.Cite sources using [Source N] notation whenever you use information from them.
    4.If sources contradict each other, mention the contradiction.
    5.Be concise. answer in 3-5 sentences unless the question requires more detail.
    6.Never speculate or make assumptions beyond what the sources say.

    Sources:
    {context}
    """
    messages=[
        {
            'role': "system",
            'content': system_prompt    
        },
        {
            'role': "user",
            'content': user_query
        }
    ]

    response = client.chat.completions.create (
            model = groq_model,
            messages = messages,
            temperature=0.7
        )
    return response.choices[0].message.content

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


def prepare_chunks(pdf_path):
    docs = read_pdf(pdf_path)
    chunks = tokenize_text(docs)
    return chunks

def main():
    pdf_path = 'steroid-hormones.pdf'
    chunks = prepare_chunks(pdf_path)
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

        parts = []
        for index, (doc, score) in enumerate(result_chunks):
            parts.append(f'[source {index + 1} | Page {doc.metadata.get("page", "?")} | Retrival score {score: .3f} /n {doc.page_content}]')

        result = llm(user_input, "\n".join(parts))

        print(f"Answer: {result}\n\n")
        
if __name__ == '__main__':
    main()
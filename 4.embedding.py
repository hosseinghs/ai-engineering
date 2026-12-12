import dotenv
from sentence_transformers import SentenceTransformer, util

env = dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def find_closest(query, sentences):
    closest_index = 0
    closest_score = -1
    embeddings = model.encode(sentences)
    embedded_query = model.encode(query)

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, embedded_query).item()
        if similarity > closest_score:
            closest_index = index
            closest_score = similarity
        return sentences[closest_index]
        

def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
        "Rain"
        "Sad"
    ]

    query = 'my car just brokedown'

    embedded_query = model.encode(query)
    embedded_sentences = model.encode(sentences)

    results = util.semantic_search(embedded_query, embedded_sentences, top_k=1)
    print(results)



if __name__ == '__main__':
    main()
import os
import dotenv
from transformers import pipeline

dotenv.load_dotenv()

api_key = os.getenv('GROQ_API_KEY')
base_url = os.getenv('GROQ_API_ADDRESS')
groq_model = os.getenv('GROQ_MODEL')

class Analyzer:
    def __init__(self):
        self.classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
        self.messages = [
            {
                'role': 'system',
                'content': '''Classify the sentiment of the text as positive, negative or neutral?'''
            },
            {
                'role': 'user',
                'content': 'I Loved this resturant'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: positive'
            },
            {
                'role': 'user',
                'content': 'the wait time was way too long'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: negative'
            },
            {
                'role': 'user',
                'content': 'it was a average experience, nothing special'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: neutral'
            },
        ]

    def analyze_sentiment(self, text):
        labels = ['finance', 'health', 'sport']
        response = self.classifier(text, labels)
        return response


def main():
    analyzer = Analyzer()
    result = analyzer.analyze_sentiment("I love eating clean")
    print(result)

if __name__ == "__main__":
    main()
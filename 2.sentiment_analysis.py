import os
import dotenv
from openai import OpenAI

dotenv.load_dotenv()

api_key = os.getenv('GROQ_API_KEY')
base_url = os.getenv('GROQ_API_ADDRESS')
groq_model = os.getenv('GROQ_MODEL')

class Analyzer:
    def __init__(self):
        self.llm = OpenAI(api_key=api_key, base_url=base_url)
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
        response = self.llm.chat.completions.create(
            model=groq_model,
            temperature=0, # for sentiment analysises we dont need creativity
            messages=[
                *self.messages,
                {
                    'role': 'user',
                    'content': text
                }
            ],
        )
        return response.choices[0].message.content


def main():
    analyzer = Analyzer()
    result = analyzer.analyze_sentiment("I fucking hate this product")
    print(result)

if __name__ == "__main__":
    main()
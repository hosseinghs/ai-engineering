import os
import dotenv
from openai import OpenAI
from transformers import AutoTokenizer
# load env vars
dotenv.load_dotenv()

# access env vars
api_key = os.getenv('GROQ_API_KEY')
base_url = os.getenv('GROQ_API_ADDRESS')
groq_model = os.getenv('GROQ_MODEL')

class ChatBot:
    def __init__(self):
        self.llm = OpenAI(api_key = api_key, base_url = base_url)
        self.messages = [{
            'role': 'system',
            'content': '''You are a helpful assistant. your name is Hossein_bot.
            Introduce yourself and ask how can I help you today?'''
        }]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def bot(self, message):
        self.messages.append({
            'role': 'user',
            'content': message
        })
        response = self.llm.chat.completions.create(model = groq_model, messages = self.messages)
        answer = response.choices[0].message.content
        self.total_tokens += response.usage.total_tokens
        self.input_tokens += response.usage.prompt_tokens
        self.output_tokens += response.usage.completion_tokens
        self.messages.append({
                'role': 'assistant',
                'content': answer
            })
        return answer

    def chat(self):
        encoding = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B')
        while True:
            user_input = input('ask something: (type q to quit)').strip().lower()

            if user_input == 'q':
                print('bye bye')
                break

            token_count = len(encoding.encode(user_input))
            if token_count > 10:
                print(f"Token count exceeded: {token_count}, try a shorter one.")
                continue


            if self.total_tokens > 300:
                print(f"Unfortunately token count exceeded for today.")
                break

            bot_answer = self.bot(user_input)
            print(bot_answer)

    def report(self):
        for message in self.messages:
            print(f"{message['role']}: {message['content']}")
        print(f"Total tokens used: {self.total_tokens}")
        print(f"Input tokens used: {self.input_tokens}")
        print(f"Output tokens used: {self.output_tokens}")
        return (self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000

def main():
   chatbot = ChatBot()
   chatbot.chat()
   print(f'Total tokens used: {chatbot.total_tokens}')
   print(f'report: {chatbot.report()}')


# if this file is ran directly
if __name__ == '__main__': 
    main()
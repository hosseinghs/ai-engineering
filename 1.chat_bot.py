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
        self.iteration = 0  
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def trim_messages(self, max_number = 4):
        if len(self.messages) < max_number:
            return
        
        other_messages = [message for message in self.messages if message['role'] != 'system']
        system_messages = [message for message in self.messages if message['role'] == 'system']
        trimmed_other_messages = other_messages[-max_number:]

        self.messages = [*system_messages, *trimmed_other_messages]


    def bot(self, message):
        self.messages.append({
            'role': 'user',
            'content': message
        })
        
        # we set stream to true so the response is a chunk
        response = self.llm.chat.completions.create (
            model = groq_model,
            messages = self.messages,
            stream= True
        )
       
        response_text = ''
        for chunk in response:
            if (chunk.choices):
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()  # for newline after streaming output

        self.messages.append({
                'role': 'assistant',
                'content': response_text
            })
      
        # self.trim_messages()
        self.summarize_messages()
        
        return response_text

    def summarize_messages(self):
       if self.iteration % 5 != 0:
           return
       
       system_messages = [message for message in self.messages if message['role'] == 'system']
       other_messages = [message for message in self.messages if message['role'] != 'system']
       early_messages, last_messages = (other_messages[0:5],other_messages[5:])

       response = self.llm.chat.completions.create (
            model = groq_model,
            messages = [
                {
                    'role': 'system',
                    'content': 'Summarize these messages concicely, keeping key facts and decisions'
                },
                *early_messages
            ],
        )
       
       summarized_message = {
           'role': 'system',
           'content': f'''This is a summary of the five early messages: {response.choices[0].message.content}'''
       }

       self.messages = [*system_messages, summarized_message, *last_messages]

       self.messages.append(summarized_message)

    def chat(self):
        encoding = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
        while True:
            self.iteration += 1
            user_input = input('ask something: (type q to quit)').strip().lower()

            if user_input == 'q':
                print('bye bye')
                break

            token_count = len(encoding.encode(user_input))
            if token_count > 10:
                print(f"Token count exceeded: {token_count}, try a shorter one.")
                continue


            if self.total_tokens > 10000:
                print(f"Unfortunately token count exceeded for today.")
                break

            self.bot(user_input)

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
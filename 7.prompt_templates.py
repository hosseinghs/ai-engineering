import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage

dotenv.load_dotenv()

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5
        )
    def chat(self):
        # telling the LLM how the output must look
        # this is called few shot prompting
        history = [
            HumanMessage('i am tired'),
            AIMessage(('>>>Ich bin mude<<<')),
            HumanMessage('I hate you'),
            AIMessage('>>>Ich hasse hich<<<')
        ]
        # template = '''Dear {user_name}
        # Apologizing for the bad experience, we will set an appointment
        # to further discuss your problem.

        # Sincerely
        # {brand_name}
        # '''
        # prompt = PromptTemplate(input_variables=['user_name', 'brand_name'], template=template)
        #result = prompt.format(user_name='Hossein', brand_name='Tapsi doctor')

        prompt = ChatPromptTemplate.from_messages([
            ('system', 'you are a translator from {origin} to {to}'),
            MessagesPlaceholder(variable_name='conversation_history'),
            ('human', '{input}')
        ])

        # create a chain of actions that each part of chain passes the result into next part
        chain = prompt | self.llm

        results = chain.invoke( 
           {
            'origin':'English',
            'conversation_history': history,
            'to':"german",
            'input':"I love you"
           }
        )

        print(results)
        # print(response.content)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
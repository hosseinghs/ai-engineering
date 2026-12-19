import os
import dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage

dotenv.load_dotenv()

class User(BaseModel):
    age: int = Field(description='the age of the user')
    name: str = Field(description='the name of the user')
    net_worth: str = Field(description='the net worth of the user')
    companies: list[str] = Field(description='the companies associated of the user')

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.1
        )
    def chat(self):
        structured_llm = self.llm.with_structured_output(User, method='json_schema')
        response = structured_llm.invoke('Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. ' \
        'He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025,' \
        'briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, ' \
        'Forbes estimates his net worth to be $919 billion.')

        print(response)

        # telling the LLM how the output must look
        # this is called few shot prompting
        # history = [
        #  HumanMessage('i am tired'),
        #  AIMessage(('>>>Ich bin mude<<<')),
        #  HumanMessage('I hate you'),
        #  AIMessage('>>>Ich hasse hich<<<')
        #]
        # template = '''Dear {user_name}
        # Apologizing for the bad experience, we will set an appointment
        # to further discuss your problem.

        # Sincerely
        # {brand_name}
        # '''
        # prompt = PromptTemplate(input_variables=['user_name', 'brand_name'], template=template)
        #result = prompt.format(user_name='Hossein', brand_name='Tapsi doctor')

        # prompt = ChatPromptTemplate.from_messages([
        #    ('system', 'you are a translator from {origin} to {to}'),
        #    MessagesPlaceholder(variable_name='conversation_history'),
        #    ('human', '{input}')
        #])

        # create a chain of actions that each part of chain passes the result into next part
        # chain = prompt | self.llm

        #results = chain.invoke( 
        #   {
        #    'origin':'English',
        #    'conversation_history': history,
        #    'to':"german",
        #    'input':"I love you"
        #   }
        #)

        # print(response.content)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
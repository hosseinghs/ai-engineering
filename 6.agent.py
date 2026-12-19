import os
import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_core.messages import SystemMessage, HumanMessage

dotenv.load_dotenv()

# something like a search engine!
search_tool = TavilySearch(max_results=1)

def get_weather(cityname: str) -> dict:
    # this 3 ''' is called docstring, it is used mostly in python to provide information about a function
    # but when we use it in here using langchain, it allows us to define the function's behavior more easily for the LLM
    '''get the current weather for a city
    Arg:
        city: the name of the city
    '''
    print(f"Getting weather for {cityname}...")
    return { 'city': cityname, 'weather': 'sunny, 90' }

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model=os.getenv("GROQ_MODEL"),
            temperature=0.5,
        )
        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool]
        )
        self.iteration = 0
        self.messages = [
            SystemMessage('Give short answers. use the provided tools whenever needed.')
        ]

    def chat_loop(self):
        while True:
            self.iteration += 1
            user_input = input("Ask anything!: ")
            
            if user_input == 'q':
                break

            # pass user input into messages history
            self.messages.append(HumanMessage(user_input))
            # pass all of messages to LLM to save history and LLM responses with memory
            response = self.agent.invoke({'messages': self.messages})
            # update messages with LLM response
            self.messages.append(response['messages'][-1].content)
            
            print(response['messages'][-1].content)

    def invoke(self, prompt):
        messages = [
            systemMessage("You are a helpful assistant."),
            humanMessage(prompt)
        ]
        response = self.llm.invoke(messages)
        return response

def main ():
    agent = Agent()
    agent.chat_loop()
#    response = self.llm.invoke("Hello, how are you?")
#    print(response.tool_calls)

   
if __name__ == "__main__":
    main()
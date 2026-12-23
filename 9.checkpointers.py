import os
import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.checkpoint.postgres import PostgresSaver

dotenv.load_dotenv()

class Agent:
    def __init__(self, checkpointer):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5
        )

        self.agent = create_agent(
            model=self.llm,
            tools=[],
            system_prompt=('Give short answers'),
            checkpointer=checkpointer,
        )

    def chat_loop(self):
        active_session = 'session_1'

        while True:
            user_input = input(f"{active_session}: Ask something (type 'q' to terminate or type 'ch' to change sessions): ").strip().lower()

            if user_input == 'q':
                break

            if user_input == 'ch':
                active_session = 'session_2' if active_session == 'session_1' else 'session_1'
                print('Switched!')
                continue

            config = {
                'configurable': {
                    'thread_id': 'session_1',
                }
            }

            # get the conversation history data from the agent
            # self.agent.get_state(config=config)

            response = self.agent.invoke({
                'messages': [
                    HumanMessage(content=user_input)
                ],
            }, config=config)

            print(response['messages'][-1].content)


def main():
    db_url = os.environ['DATA_BASE_URL']

    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()
        agent = Agent(checkpointer)
        agent.chat_loop()



if __name__ == '__main__':
    main()
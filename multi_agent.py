import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent

dotenv.load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.1
)

def fruit_info(name: str) -> str:
    """Look up info about a fruit."""
    facts = {
        "tomato": "Botanically a fruit (it develops from a flower and has seeds) but commonly treated as a vegetable in cooking.",
        "apple": "A pome fruit, related to roses. High in fiber and vitamin C"
    }

    return facts.get(name.lower(), f"No specific info found for {name}.")

def veggie_info(name: str) -> str:
    """Look up info about a vegetable."""
    facts = {
        "carrot": "A root vegetable,high in beta-caroteen (Vitamin A).",
        "potato": "A starchy tuber vegetable, a staple food in many cuisines."
    }

    return facts.get(name.lower(), f"No specific info found for {name}.")

# sub agent
fruit_agent = create_agent(
    model=llm,
    tools=[fruit_info],
    system_prompt="You are a fruit expert. Response in one sentence"
)

# sub agent
veggie_agent = create_agent(
    model=llm,
    tools=[veggie_info],
    system_prompt="You are a veggie expert. Response in one sentence"
)

def ask_fruit_agent(q: str) -> str:
    'Ask the fruit expert. Use for all fruit questions.'
    response = fruit_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": q
            }
         ]
    })
    return response['messages'][-1].content

def ask_veggie_agent(q: str) -> str:
    'Ask the veggie expert. Use for all fruit questions.'
    response = veggie_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": q
            }
         ]
    })
    return response['messages'][-1].content

superviser_agent = create_agent(
    model=llm,
    tools=[ask_fruit_agent, ask_veggie_agent],
    system_prompt="You have 2 agents. always delegate questions to the appropriate agent."
)

response = superviser_agent.invoke({
    'messages': [
        {
            'role': 'user',
            'content': 'is tomato a fruit?'
        }
    ]
})

print("response['messages'][-1].content")
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import initialize_agent, tool
from langchain_community.tools import TavilySearchResults
import datetime
from langchain_groq import ChatGroq

load_dotenv()


llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

#llm = ChatGoogleGenerativeAI(model="models/gemini-pro")


search_tool = TavilySearchResults(search_depth="basic",max_results=1)

@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """ Returns the current date and time in the specified format """

    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time


tools = [search_tool, get_system_time]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description",
    verbose=True,
    max_iterations=3,      # 👈 ADD
    early_stopping_method="generate"  # 👈 ADD
)


agent.invoke("When was SpaceX's last launch and how many days ago was that from this instant")


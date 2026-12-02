import os
from langchain_google_genai import ChatGoogleGenerativeAI
from my_models import GEMINI_FLASH
from my_keys import GEMINI_API_KEY
from langchain.globals import set_debug
set_debug(False)

from langchain_core.prompts import PromptTemplate
from langchain.agents import create_react_agent
from langchain.agents import Tool
from ferramenta_analisadora_imagem import FerramentaAnalisadoraImagem
from ferramenta_explicadora import FerramentaExplicadora

class AgenteOrquestrador:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            google_api_key=GEMINI_API_KEY,
            model=GEMINI_FLASH,
            transport="rest",
            client_options={"api_endpoint": os.getenv("GOOGLE_GEMINI_BASE_URL")}
        )

        ferramenta_analisadora_imagem = FerramentaAnalisadoraImagem()
        ferramenta_explicadora = FerramentaExplicadora()

        self.tools = [
            Tool(
                name = ferramenta_analisadora_imagem.name,
                func = ferramenta_analisadora_imagem.run,
                description = ferramenta_analisadora_imagem.description,
                return_direct = ferramenta_analisadora_imagem.return_direct
            ),
            Tool(
                name = ferramenta_explicadora.name,
                func = ferramenta_explicadora.run,
                description = ferramenta_explicadora.description,
                return_direct = ferramenta_explicadora.return_direct
            )
        ]

        prompt = PromptTemplate.from_template("""
        Answer the following questions as best you can. You have access to the following tools:

        {tools}

        Use the following format:

        Question: the input question you must answer
        Thought: you should always think about what to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: the final answer to the original question

        Begin!

        Question: {input}
        Thought:{agent_scratchpad}""")
        self.agente = create_react_agent(self.llm, self.tools, prompt)

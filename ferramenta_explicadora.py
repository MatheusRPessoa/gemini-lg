import os
from langchain.tools import BaseTool
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from my_models import GEMINI_FLASH
from my_keys import GEMINI_API_KEY
import ast

class FerramentaExplicadora(BaseTool):
    name : str = "FerramentaExplicadora"
    description: str = """
    Utilize essa ferramenta sempre que for solicitado que você explique
    um conteúdo para pessoas.

    # Entrada Requeridas
    - 'tema' (str) : Tema principal informado na pergunta do usuário
    """

    return_direct : bool = True

    def _run(self, acao):
        acao = ast.literal_eval(acao)
        tema_parametro = acao.get("tema", "")

        llm = ChatGoogleGenerativeAI(
            google_api_key=GEMINI_API_KEY,
            model=GEMINI_FLASH,
            transport="rest",
            client_options={"api_endpoint": os.getenv("GOOGLE_GEMINI_BASE_URL")}
        )

        template_resposta = PromptTemplate(
            template="""
            Assuma o papel de um professor preocupado com aspectos de didática do
            usuário.

            1. Elabore uma explicação sobre o tema {tema} que seja compreensível por 
            estudantes na fase de conclusão do ensino médio.
            2. Utilize exemplos do cotidiano para tornar a explicação mais fácil
            3. Caso sugira algum recurso para apoiar a explicação, lembre-se do
            cenário e contexto brasileiro.
            4. Caso você apresente um código, seja didático e utilize Python

            Tema pergunta: {tema}
            """,
            input_variables=["tema"]
        )

        cadeia = template_resposta | llm | StrOutputParser()
        resposta = cadeia.invoke({"tema" : tema_parametro})
        return resposta

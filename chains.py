import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from schemas import CVAnalysis


def build_cv_chain():
    """Build and return the LangChain analysis chain and its parser."""
    parser = PydanticOutputParser(pydantic_object=CVAnalysis)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are an expert HR consultant and career advisor with 20 years of experience. "
                    "Analyze CVs objectively and provide structured, actionable feedback. "
                    "Always respond with valid JSON that matches the requested format exactly."
                ),
            ),
            (
                "human",
                (
                    "Analyze the following CV/resume and return a structured JSON response.\n\n"
                    "{format_instructions}\n\n"
                    "CV Text:\n---\n{cv_text}\n---\n\n"
                    "Respond ONLY with valid JSON. Do not include any explanation or markdown code fences."
                ),
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    chain = prompt | llm | parser
    return chain, parser


# Module-level chain instance (initialized once on startup)
cv_chain, cv_parser = build_cv_chain()


async def analyze_cv(cv_text: str) -> CVAnalysis:
    """Invoke the CV analysis chain and return a CVAnalysis object."""
    result: CVAnalysis = await cv_chain.ainvoke({"cv_text": cv_text})
    return result

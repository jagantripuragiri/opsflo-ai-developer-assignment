"""Stage 2b - generate an answer grounded in the retrieved chunks (Gemini via LangChain)."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from retriever import RetrievedChunk

# Exact sentence the model must use when the context does not contain the answer.
# The pipeline checks for it to label the response as "not_in_context".
INSUFFICIENT_INFO_MESSAGE = (
    "The knowledge base does not contain sufficient information to answer this question."
)

SYSTEM_PROMPT = f"""You are an industrial maintenance assistant for a manufacturing plant.
Answer the user's question using ONLY the numbered context passages provided below.

Rules:
1. Use only facts stated in the context. Do not add knowledge from outside the context,
   even if you know the answer.
2. Cite the passages you used with their numbers in square brackets, e.g. [1] or [2][3].
3. If the context does not contain the answer, reply with exactly this sentence and nothing else:
   "{INSUFFICIENT_INFO_MESSAGE}"
4. If the context answers only part of the question, answer that part and clearly say which
   part is not covered.
5. Keep answers concise and practical. Use short numbered steps for procedures.
   Always mention any safety step (such as lockout/tagout) that the context requires."""

HUMAN_PROMPT = """Context passages:
{context}

Question: {question}"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Number the passages so the model can cite them; include the source file name."""
    return "\n\n".join(
        f"[{i}] (source: {chunk.source})\n{chunk.text}" for i, chunk in enumerate(chunks, start=1)
    )


class AnswerGenerator:
    def __init__(self, api_key: str, model: str, timeout: float, max_retries: int):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set - add it to .env (see .env.example).")
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(model=model, api_key=api_key, timeout=timeout, max_retries=max_retries)
        prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])
        self.model = model
        self._chain = prompt | llm | StrOutputParser()

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> str:
        return self._chain.invoke({"context": format_context(chunks), "question": question}).strip()

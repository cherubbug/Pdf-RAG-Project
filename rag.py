
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from retriever import get_retriever


load_dotenv()


# ----------------------------------
# 1. Initialize Groq LLM
# ----------------------------------

llm = ChatGroq(
    model=os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    ),
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)


# ----------------------------------
# 2. Create prompt template
# ----------------------------------

prompt = ChatPromptTemplate.from_template("""
You are a helpful PDF question-answering assistant.

Answer the user's question using ONLY the
provided PDF context.

Rules:
1. Do not use outside knowledge.
2. If the answer is not present in the context,
   say:
   "I could not find the answer in the provided PDF."
3. Provide clear and understandable answers.
4. Mention the page numbers wherever possible.

Previous conversation:
{chat_history}

PDF Context:
{context}

User Question:
{question}

Answer:
""")


# ----------------------------------
# 3. Create RAG chain
# ----------------------------------

rag_chain = (
    prompt
    | llm
    | StrOutputParser()
)


# ----------------------------------
# 4. Ask question
# ----------------------------------

def ask_question(question, namespace, chat_history=None):

    if not namespace:
        return "Please upload and select a PDF first."

    if not question.strip():
        return "Please enter a question."

    # ----------------------------------
    # Retrieve relevant documents
    # ----------------------------------

    retriever = get_retriever(namespace)

    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "I could not find the answer in the provided PDF."

    # ----------------------------------
    # Combine retrieved chunks
    # ----------------------------------

    context_parts = []

    for doc in retrieved_docs:

        page = doc.metadata.get("page", 0) + 1

        context_parts.append(
            f"[Page {page}]\n{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    # ----------------------------------
    # Format previous conversation
    # ----------------------------------

    history_text = ""

    if chat_history:

        for message in chat_history[-6:]:

            if isinstance(message, dict):

                role = message.get("role", "user")
                content = message.get("content", "")

                if isinstance(content, str):
                    history_text += (
                        f"{role}: {content}\n"
                    )

    # ----------------------------------
    # Generate answer
    # ----------------------------------

    answer = rag_chain.invoke({
        "context": context,
        "question": question,
        "chat_history": history_text
    })

    return answer

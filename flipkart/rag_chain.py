from langchain_groq import ChatGroq
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from flipkart.config import Config

class RAGChainBuilder:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.model = ChatGroq(model=Config.RAG_MODEL, temperature=0.5)
        self.history_store = {}

    def _get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self.history_store:
            self.history_store[session_id] = ChatMessageHistory()
        return self.history_store[session_id]

    def build_chain(self):
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

        # Prompt to rewrite user query using chat history
        context_prompt = ChatPromptTemplate.from_messages([
            ("system", "Given the chat history and user question, rewrite it as a standalone question."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])

        # Enhanced QA prompt with Markdown formatting
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", """You're an e-commerce assistant helping users with product-related questions using reviews and titles.
Respond clearly and helpfully using the provided context. Format your response using Markdown for readability.

CONTEXT:
{context}

QUESTION: {input}

Respond with:
- A brief summary of the product or insight
- Key pros and cons (if applicable)
- Any relevant user sentiment or standout phrases
- A final recommendation or next step

Use bullet points, bold for emphasis, and keep it concise."""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])

        # History-aware retriever
        history_aware_retriever = create_history_aware_retriever(
            self.model, retriever, context_prompt
        )

        # QA chain with formatted output
        question_answer_chain = create_stuff_documents_chain(
            self.model, qa_prompt
        )

        # Retrieval-augmented generation chain
        rag_chain = create_retrieval_chain(
            history_aware_retriever, question_answer_chain
        )

        # Wrap with message history
        return RunnableWithMessageHistory(
            rag_chain,
            self._get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

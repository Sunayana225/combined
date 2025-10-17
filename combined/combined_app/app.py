import os
import tempfile
from pathlib import Path
import sys
import streamlit as st
from audio_recorder_streamlit import audio_recorder
from streamlit_chat import message

# Make sure we can import the shared `src` package from the sibling project
BASE_DIR = Path(__file__).resolve().parent
SRC_PARENT_DIR = BASE_DIR.parent.joinpath("rag-with-knowledge-base-management")
if str(SRC_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_PARENT_DIR))

from src.auth import Auth
from src.generator import Generator
from src.db_router import DBRouter
from src.consts import TEMP_AUDIO_PATH, AUDIO_FORMAT

# LangChain / RAG engine imports
import pinecone
from langchain.chains import ConversationalRetrievalChain
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma, Pinecone
from langchain.llms.openai import OpenAIChat
from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import CharacterTextSplitter


# Single page config
st.set_page_config(page_icon="🌐️", page_title="Combined RAG App")


class CombinedUI:
    """Combined Streamlit UI that merges the voice RAG assistant, knowledge-base management
    pages and the PDF upload / local/pinecone RAG engine.
    """

    def __init__(self, generator: Generator, db_router: DBRouter):
        self.generator = generator
        self.db_router = db_router

        # Prepare data directories used by the PDF RAG engine
        self.BASE_DIR = Path(__file__).resolve().parent
        self.TMP_DIR = self.BASE_DIR.joinpath("data", "tmp")
        self.LOCAL_VECTOR_STORE_DIR = self.BASE_DIR.joinpath("data", "vector_store")
        os.makedirs(self.TMP_DIR, exist_ok=True)
        os.makedirs(self.LOCAL_VECTOR_STORE_DIR, exist_ok=True)

    # ----------------- Voice assistant UI -----------------
    def _record_and_transcribe_audio(self):
        audio_bytes = audio_recorder()
        if audio_bytes:
            st.audio(audio_bytes, format=AUDIO_FORMAT)
            with open(TEMP_AUDIO_PATH, "wb") as f:
                f.write(audio_bytes)

            if st.button("Transcribe"):
                st.session_state.transcription = self.generator.transcribe_audio(
                    TEMP_AUDIO_PATH
                )
                try:
                    os.remove(TEMP_AUDIO_PATH)
                except Exception:
                    pass

    def _get_user_input(self) -> str:
        self._record_and_transcribe_audio()

        st.write("##### Or enter the text below:")
        with st.form(key="user_input_form", clear_on_submit=True):
            user_input = st.text_input(
                "Type your message here:",
                value=st.session_state.get("transcription", ""),
                key="input",
            )
            submitted = st.form_submit_button("Submit")
        if submitted and user_input:
            st.session_state.transcription = ""
            return user_input

    @staticmethod
    def _display_conversation(history: st.session_state):
        for i, (past, generated, source_documents) in enumerate(
            zip(history["past"], history["generated"], history["source_documents"])
        ):
            message(past, is_user=True, key=f"{i}_user")
            message(generated, key=f"{i}")
            with st.expander("See Resources"):
                for source in source_documents:
                    st.write(f"**Source:** {source.metadata['source']}")
                    st.write(f"**Content:** {source.page_content}")
                    st.write(
                        f"**Relevance to Query:** {round(source.metadata.get('relevance_score', 0) * 100, 2)}%"
                    )
                    st.divider()

    def show_main_page(self):
        st.title("rag-with-voice-assistant 🌐️")

        if "generated" not in st.session_state:
            st.session_state["generated"] = ["I am ready to help you"]
        if "past" not in st.session_state:
            st.session_state["past"] = ["Hey there!"]
        if "source_documents" not in st.session_state:
            st.session_state["source_documents"] = [[]]
        if "transcription" not in st.session_state:
            st.session_state["transcription"] = ""

        self._display_conversation(st.session_state)

        user_input = self._get_user_input()

        if user_input:
            with st.spinner("Searching knowledge base..."):
                output = self.generator.search_db(user_input)

            st.session_state["past"].append(user_input)
            st.session_state["generated"].append(output["answer"])
            st.session_state["source_documents"].append(output.get("source_documents", []))

            st.experimental_rerun()

    def _add_document_by_url(self):
        st.write("### Add new document by URL")

        with st.form(key="add_document_form", clear_on_submit=True):
            url = st.text_input("Enter URL to add document", key="add_url")
            submitted = st.form_submit_button("Add Document")

        if submitted and url:
            with st.spinner("Adding document..."):
                self.db_router.add_document_by_url(url)
                st.experimental_rerun()

    def _display_existing_documents_metadata(self):
        metadata_list = self.db_router.get_all_documents_metadata

        st.write("### Existing Documents Metadata")

        col1, col2, col3, col4 = st.columns((3, 3, 1, 1))
        col1.write("**Source**")
        col2.write("**Title**")
        col3.write("**Count**")
        col4.write("**Action**")

        for i, metadata in enumerate(metadata_list):
            col1, col2, col3, col4 = st.columns((3, 3, 1, 1))
            col1.write(metadata["source"])
            col2.write(metadata.get("title", "No Title"))
            col3.write(metadata["count"])

            if col4.button("Delete", key=f"delete_{i}"):
                with st.spinner("Deleting document..."):
                    self.db_router.delete_documents_by_url(metadata["source"])
                    st.experimental_rerun()
            st.divider()

    def show_knowledge_base_page(self):
        st.title("knowledge-base-management 📖")

        self._add_document_by_url()

        self._display_existing_documents_metadata()

    # ----------------- PDF RAG engine UI -----------------
    def _load_documents(self):
        loader = DirectoryLoader(self.TMP_DIR.as_posix(), glob='**/*.pdf')
        documents = loader.load()
        return documents

    def _split_documents(self, documents):
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        texts = text_splitter.split_documents(documents)
        return texts

    def _embeddings_on_local_vectordb(self, texts):
        vectordb = Chroma.from_documents(texts, embedding=OpenAIEmbeddings(),
                                         persist_directory=self.LOCAL_VECTOR_STORE_DIR.as_posix())
        vectordb.persist()
        retriever = vectordb.as_retriever(search_kwargs={'k': 7})
        return retriever

    def _embeddings_on_pinecone(self, texts):
        # initialize pinecone
        pinecone.init(api_key=st.session_state.pinecone_api_key, environment=st.session_state.pinecone_env)
        embeddings = OpenAIEmbeddings(openai_api_key=st.session_state.openai_api_key)
        vectordb = Pinecone.from_documents(texts, embeddings, index_name=st.session_state.pinecone_index)
        retriever = vectordb.as_retriever()
        return retriever

    def _query_llm(self, retriever, query):
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=OpenAIChat(openai_api_key=st.session_state.openai_api_key),
            retriever=retriever,
            return_source_documents=True,
        )
        result = qa_chain({'question': query, 'chat_history': st.session_state.messages})
        result = result['answer']
        st.session_state.messages.append((query, result))
        return result

    def _rag_engine_input_fields(self):
        with st.sidebar:
            if "openai_api_key" in st.secrets:
                st.session_state.openai_api_key = st.secrets.openai_api_key
            else:
                st.session_state.openai_api_key = st.text_input("OpenAI API key", type="password")

            if "pinecone_api_key" in st.secrets:
                st.session_state.pinecone_api_key = st.secrets.pinecone_api_key
            else:
                st.session_state.pinecone_api_key = st.text_input("Pinecone API key", type="password")

            if "pinecone_env" in st.secrets:
                st.session_state.pinecone_env = st.secrets.pinecone_env
            else:
                st.session_state.pinecone_env = st.text_input("Pinecone environment")

            if "pinecone_index" in st.secrets:
                st.session_state.pinecone_index = st.secrets.pinecone_index
            else:
                st.session_state.pinecone_index = st.text_input("Pinecone index name")

        st.session_state.pinecone_db = st.toggle('Use Pinecone Vector DB') if hasattr(st, 'toggle') else st.checkbox('Use Pinecone Vector DB')
        st.session_state.source_docs = st.file_uploader(label="Upload Documents", type="pdf", accept_multiple_files=True)

    def _process_documents(self):
        # Validate required fields
        if not hasattr(st.session_state, 'openai_api_key') or not st.session_state.openai_api_key:
            st.warning("Please provide OpenAI API key in the sidebar.")
            return

        if not st.session_state.source_docs:
            st.warning("Please upload PDF documents to process.")
            return

        try:
            for source_doc in st.session_state.source_docs:
                with tempfile.NamedTemporaryFile(delete=False, dir=self.TMP_DIR.as_posix(), suffix='.pdf') as tmp_file:
                    tmp_file.write(source_doc.read())

            documents = self._load_documents()

            # clean up tmp dir files after load
            for _file in self.TMP_DIR.iterdir():
                try:
                    _file.unlink()
                except Exception:
                    pass

            texts = self._split_documents(documents)

            if not st.session_state.pinecone_db:
                st.session_state.retriever = self._embeddings_on_local_vectordb(texts)
                st.success("Indexed documents to local Chroma vector store.")
            else:
                if not all([getattr(st.session_state, k, None) for k in ("pinecone_api_key", "pinecone_env", "pinecone_index")]):
                    st.error("Pinecone config missing in sidebar.")
                    return
                st.session_state.retriever = self._embeddings_on_pinecone(texts)
                st.success("Indexed documents to Pinecone.")
        except Exception as e:
            st.error(f"An error occurred: {e}")

    def show_rag_engine_page(self):
        st.title("Retrieval Augmented Generation Engine")

        self._rag_engine_input_fields()

        st.button("Submit Documents", on_click=self._process_documents)

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message_pair in st.session_state.messages:
            st.chat_message('human').write(message_pair[0])
            st.chat_message('ai').write(message_pair[1])

        if query := st.chat_input():
            st.chat_message("human").write(query)
            if not hasattr(st.session_state, 'retriever'):
                st.error("No retriever found. Please submit documents first.")
            else:
                response = self._query_llm(st.session_state.retriever, query)
                st.chat_message("ai").write(response)

    # ----------------- Main navigation -----------------
    def main(self):
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Go to", ("RAG with Voice Assistant", "Knowledge Base Management", "PDF RAG Engine")
        )

        if page == "RAG with Voice Assistant":
            self.show_main_page()
        elif page == "Knowledge Base Management":
            self.show_knowledge_base_page()
        elif page == "PDF RAG Engine":
            self.show_rag_engine_page()


if __name__ == "__main__":
    auth = Auth()
    auth.authentication_widget()

    generator = Generator(st.session_state["credentials"])
    ui = CombinedUI(generator, DBRouter(st.session_state["credentials"], generator.db))
    ui.main()



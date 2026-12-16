
# 1. IMPORT LIBRARIES

import streamlit as st
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# 2. PAGE CONFIGURATION

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥"
)


# 3. EXTRACT VIDEO ID

def extract_video_id(url):

    parsed_url = urlparse(url)

    if parsed_url.hostname in ["www.youtube.com", "youtube.com"]:
        return parse_qs(parsed_url.query).get("v", [None])[0]

    elif parsed_url.hostname == "youtu.be":
        return parsed_url.path.lstrip("/")

    return None


# 4. INITIALIZE SESSION STATE

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "transcript_text" not in st.session_state:
    st.session_state.transcript_text = None

if "video_id" not in st.session_state:
    st.session_state.video_id = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "main_chain" not in st.session_state:
    st.session_state.main_chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# 5. STREAMLIT UI

st.title("🎥 YouTube RAG Chatbot")

st.write("Ask questions about any YouTube video.")

video_url = st.text_input("Enter YouTube Video URL")


# 6. PROCESS VIDEO BUTTON

if st.button("Process Video"):

    if not video_url:
        st.warning("Please enter a YouTube URL")

    else:

        video_id = extract_video_id(video_url)

        if not video_id:
            st.error("Invalid YouTube URL")

        else:

            try:

                with st.spinner("Processing video..."):

                    # Create YouTube API object
                    ytt_api = YouTubeTranscriptApi()

                    # Fetch available transcripts
                    transcript_list = list(
                        ytt_api.list(video_id)
                    )

                    if not transcript_list:
                        raise ValueError("No transcripts available")

                    # Select first available transcript
                    selected_transcript = transcript_list[0]

                    # Fetch transcript text
                    transcript_data = ytt_api.fetch(
                        video_id=video_id,
                        languages=[selected_transcript.language_code]
                    )

                    # Convert transcript into plain text
                    transcript_text = " ".join(
                        chunk.text for chunk in transcript_data
                    )

                    # Split transcript into chunks
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks = splitter.create_documents(
                        [transcript_text]
                    )

                    # Generate Embeddings
                    embedding_model = GoogleGenerativeAIEmbeddings(
                        model = 'gemini-embedding-2'
                    )

                    # Created FAISS vector store
                    vector_store = FAISS.from_documents(
                        embedding=embedding_model,
                        documents=chunks
                    )


                    # Store results in session state
                    st.session_state.video_id = video_id
                    st.session_state.transcript_text = transcript_text
                    st.session_state.chunks = chunks
                    st.session_state.vector_store = vector_store

                    # create retriever
                    retriever = vector_store.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": 4}
                    )

                    prompt = PromptTemplate(
                        template="""
                            You are a helpful multilingual YouTube assistant.

                            Answer only using the provided transcript context.

                            Important:
                            - Understand the question in its original language.
                            - Answer in the same language as the user's question.
                            - Keep technical terms in English when appropriate.
                            - If the context is insufficient, say you don't know.

                            Context:
                            {context}

                            Question:
                            {question}

                            Answer:
                        """,
                        input_variables=['context', 'question']
                    )

                    # Initialize LLM
                    llm = ChatGroq(
                        model="openai/gpt-oss-120b",
                        temperature=0.2,
                        streaming=True
                    )

                    def format_docs(retrieved_docs):
                        context_text = "\n\n".join(
                            doc.page_content for doc in retrieved_docs
                        )
                        return context_text

                    # Parallel chain
                    parallel_chain = RunnableParallel({
                        "context": retriever | RunnableLambda(format_docs),
                        "question": RunnablePassthrough()
                    })

                    # Output parser
                    parser = StrOutputParser()

                    # Complete RAG Chain
                    main_chain = parallel_chain | prompt | llm | parser

                    st.session_state.main_chain = main_chain

                    st.session_state.messages = []

                st.success("Video processed successfully!")

                st.write("Video ID:", video_id)

                st.write(
                    "Transcript length:",
                    len(transcript_text)
                )

                st.write(
                    "Total chunks:",
                    len(chunks)
                )

            except TranscriptsDisabled:
                st.error("Transcripts are disabled for this video.")

            except Exception as e:
                st.error(f"Error processing video: {e}")


# 8. Chat interface

st.divider()

st.subheader("Ask Questions About This Video")

# Display previos messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Take user question
question = st.chat_input("Ask anything about the video...")

if question:
    if st.session_state.main_chain is None:

        st.warning("Please process a video first.")

    else:
        # Display user question
        with st.chat_message("user"):
            st.markdown(question)

        #save user question
        st.session_state.messages.append({
            "role":"user",
            "content": question
        })

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Generating answer..."):

                answer = st.write_stream(
                    st.session_state.main_chain.stream(question)
                )
        # Save assistant answer
        st.session_state.messages.append({
            "role": "assistant",
            "content":answer
        })
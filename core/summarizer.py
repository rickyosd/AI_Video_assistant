
import os
import time

from dotenv import load_dotenv
from groq import RateLimitError
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(override=True)

CALL_DELAY = 1.5


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=api_key,
        temperature=0.3,
        max_retries=6,
    )


def invoke_with_backoff(chain, payload, tries=6):
    delay = 5

    for attempt in range(tries):
        try:
            return chain.invoke(payload)

        except RateLimitError:
            if attempt == tries - 1:
                raise

            print(f"Rate limited, waiting {delay}s...")
            time.sleep(delay)
            delay *= 2


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=8000,
        chunk_overlap=200,
    )

    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    llm = get_llm()

    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize this portion of a video transcript concisely."),
        ("human", "{text}"),
    ])

    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    chunk_summaries = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"Summarizing part {i}/{len(chunks)}...")

        result = invoke_with_backoff(
            map_chain,
            {"text": chunk}
        )

        chunk_summaries.append(result)
        time.sleep(CALL_DELAY)

    if len(chunk_summaries) == 1:
        return chunk_summaries[0]

    combine_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert summarizer. Combine these partial summaries "
            "into one final professional summary in bullet points.",
        ),
        ("human", "{text}"),
    ])

    combine_chain = combine_prompt | llm | StrOutputParser()

    return invoke_with_backoff(
        combine_chain,
        {"text": "\n\n".join(chunk_summaries)}
    )


def generate_title(transcript: str) -> str:
    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Based on the video transcript, generate a short professional title "
            "(max 8 words). Only return the title, nothing else.",
        ),
        ("human", "{text}"),
    ])

    title_chain = title_prompt | llm | StrOutputParser()

    time.sleep(CALL_DELAY)

    return invoke_with_backoff(
        title_chain,
        {"text": transcript[:2000]}
    )


def _extract(transcript: str, instruction: str) -> str:
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            instruction + " Use bullet points. If there are none, say 'None found.'"
        ),
        ("human", "{text}"),
    ])

    chain = prompt | llm | StrOutputParser()

    time.sleep(CALL_DELAY)

    return invoke_with_backoff(
        chain,
        {"text": transcript[:12000]}
    )


def extract_action_items(transcript: str) -> str:
    return _extract(
        transcript,
        "List the action items or tasks mentioned in this transcript."
    )


def extract_key_decisions(transcript: str) -> str:
    return _extract(
        transcript,
        "List the key decisions or conclusions stated in this transcript."
    )


def extract_questions(transcript: str) -> str:
    return _extract(
        transcript,
        "List the open questions or unresolved issues raised in this transcript."
    )

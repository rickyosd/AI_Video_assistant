import os
from dotenv import load_dotenv
load_dotenv(override=True)

from core.summarizer import (
    summarize,
    generate_title,
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)

source = "https://www.youtube.com/watch?v=_Q-e_nczWqM&t=226s"
language = "english"

TRANSCRIPT_FILE = "transcript.txt"

if os.path.exists(TRANSCRIPT_FILE):
    print("Loading saved transcript...")
    with open(TRANSCRIPT_FILE, "r", encoding="utf-8") as f:
        transcript = f.read()
else:
    # Imported here so they only load when transcription is needed
    from utils.audio_processor import process_input
    from core.transcriber import transcribe_all

    chunks = process_input(source)
    print("chunks =", len(chunks))
    transcript = transcribe_all(chunks, language=language)
    with open(TRANSCRIPT_FILE, "w", encoding="utf-8") as f:
        f.write(transcript)

print("\n" + "=" * 60)
print("📝 TRANSCRIPT")
print("=" * 60)
print(transcript[:500] + "..." if len(transcript) > 500 else transcript)

title = generate_title(transcript)
summary = summarize(transcript)

print("\n" + "=" * 60)
print(f"📌 TITLE: {title}")
print("=" * 60)
print("\n📋 SUMMARY")
print("-" * 60)
print(summary)

action_items = extract_action_items(transcript)
decisions = extract_key_decisions(transcript)
questions = extract_questions(transcript)

print("\n" + "=" * 60)
print("✅ ACTION ITEMS")
print("=" * 60)
print(action_items)

print("\n" + "=" * 60)
print("🔑 KEY DECISIONS")
print("=" * 60)
print(decisions)

print("\n" + "=" * 60)
print("❓ OPEN QUESTIONS")
print("=" * 60)
print(questions)
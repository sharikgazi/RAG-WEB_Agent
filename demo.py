"""Local demo without starting the API server."""

import uuid

from assistant import ComplianceAssistant
from config import PROJECT_ROOT

SAMPLE_DOC = PROJECT_ROOT / "Sample data protection policy.pdf"


def main():
    paths = [str(SAMPLE_DOC)] if SAMPLE_DOC.exists() else []
    bot = ComplianceAssistant(corpus_paths=paths)
    session_id = str(uuid.uuid4())

    if not paths:
        print("No documents indexed. Add files via ingest or set a sample document path.")
        return

    questions = [
        "Summarize the main topics covered in the uploaded documents.",
        "What guidelines are mentioned about secure handling of information?",
    ]

    for question in questions:
        print("\n" + "=" * 60)
        print("Q:", question)
        result = bot.chat(session_id=session_id, query=question)
        print("Handler:", result.get("selected_handler"))
        print("Score:", result.get("final_score_percentage"), result.get("final_score_label"))
        print("Attempts:", len(result.get("attempts", [])))
        print("Answer:", result.get("final_answer", "")[:500])
        print("Headline:", result.get("headline_summary"))


if __name__ == "__main__":
    main()

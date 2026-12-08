"""Manually inspect STETHOSCOPE retrieval results for one or more questions.

This is a manual tool, not an automated test. It embeds each question with
BGE-M3 (``embed_question``) and prints the chunks returned by
``retrieve_documents`` from the ChromaDB directory given with ``--db``.

There is deliberately no default database path. ChromaDB opens its SQLite
file read-write, so prefer pointing ``--db`` at a copy of the database.

Examples (Windows CMD, from the project root):
    venv\\Scripts\\python.exe scripts\\inspect_retrieval.py --db C:\\tmp\\chroma_copy "What are the symptoms of malaria?"
    venv\\Scripts\\python.exe scripts\\inspect_retrieval.py --db C:\\tmp\\chroma_copy --file questions.txt --top-k 3

Exit codes: 0 all questions retrieved, 1 a retrieval or embedding failure
occurred, 2 invalid command-line usage.
"""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_FIELDS = [
    ("Source", "source"),
    ("Source type", "source_type"),
    ("Page", "page"),
    ("Category", "category"),
    ("Disease", "disease"),
]


def parse_arguments(argv=None):
    """Parse the command-line options for the retrieval inspection script."""
    parser = argparse.ArgumentParser(
        description=(
            "Embed questions with BGE-M3 and print the chunks retrieved from "
            "an explicitly chosen ChromaDB directory."
        )
    )
    parser.add_argument(
        "--db",
        required=True,
        type=Path,
        help=(
            "ChromaDB directory to search (required; there is no default). "
            "Prefer a copy of the database."
        ),
    )
    parser.add_argument(
        "questions",
        nargs="*",
        help="One or more questions. Quote each question.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="UTF-8 text file with one question per line ('#' lines are skipped).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per question (default: 5).",
    )
    parser.add_argument(
        "--chars",
        type=int,
        default=350,
        help="Maximum characters of chunk text to print (default: 350).",
    )
    args = parser.parse_args(argv)

    if args.top_k <= 0:
        parser.error("--top-k must be a positive integer.")
    if args.chars <= 0:
        parser.error("--chars must be a positive integer.")

    questions = [question.strip() for question in args.questions if question.strip()]
    if args.file is not None:
        try:
            lines = args.file.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            parser.error(f"cannot read --file: {error}")
        questions.extend(
            line.strip()
            for line in lines
            if line.strip() and not line.strip().startswith("#")
        )
    if not questions:
        parser.error("provide at least one question or a --file with questions.")

    args.questions = questions
    return args


def describe_metadata(metadata):
    """Return printable metadata lines without assuming any key exists."""
    if not isinstance(metadata, dict):
        return ["Metadata: (none)"]
    return [
        f"{label}: {metadata.get(key, '(not available)')}"
        for label, key in METADATA_FIELDS
    ]


def print_results(results, max_chars):
    """Print each retrieved chunk with its metadata, distance and shortened text."""
    if not results:
        # A well-formed search with no matches; not a system failure.
        print("No matching chunks were returned (the search itself succeeded).")
        return
    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}  [{result['chunk_id']}]")
        for line in describe_metadata(result.get("metadata")):
            print(line)
        print(f"Distance: {result['distance']:.4f}")
        text = " ".join(str(result.get("text", "")).split())
        print("Text:", text[:max_chars] + ("..." if len(text) > max_chars else ""))
        print("-" * 60)


def main(argv=None):
    """Embed each question, retrieve chunks from the chosen database and print them; return 1 if any failed."""
    args = parse_arguments(argv)

    # Avoid UnicodeEncodeError on the Windows console for medical text.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    # Imports happen only after argument parsing, so --help and usage errors
    # never load ChromaDB, the embedding model, or any database.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.retrieval.database import vector_store
    from src.retrieval.embedding.query_embedder import embed_question
    from src.retrieval.errors import RetrievalError
    from src.retrieval.retrieval import retrieve_documents

    database_path = args.db.resolve()
    if database_path == vector_store.DATABASE_PATH.resolve():
        print(
            "WARNING: --db points at the project's own data/chroma_db. ChromaDB "
            "opens it read-write; a copy is safer.",
            file=sys.stderr,
        )
    # get_collection() reads this module attribute at call time.
    vector_store.DATABASE_PATH = database_path
    print(f"Database: {database_path}")
    print(f"Questions: {len(args.questions)}")

    failures = 0
    for number, question in enumerate(args.questions, start=1):
        print("\n" + "=" * 80)
        print(f"QUESTION {number}: {question}")
        print("=" * 80)

        try:
            embedding = embed_question(question)
        except (ImportError, RuntimeError, ValueError) as error:
            failures += 1
            print(f"EMBEDDING FAILED: {type(error).__name__}: {error}")
            continue

        try:
            results = retrieve_documents(embedding, top_k=args.top_k)
        except RetrievalError as error:
            # Infrastructure failure: never report it as "no matches".
            failures += 1
            print(f"RETRIEVAL FAILED (system error): {type(error).__name__}: {error}")
            if error.__cause__ is not None:
                print(f"  caused by {type(error.__cause__).__name__}: {error.__cause__}")
            continue

        print_results(results, args.chars)

    if failures:
        print(f"\n{failures} of {len(args.questions)} question(s) failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

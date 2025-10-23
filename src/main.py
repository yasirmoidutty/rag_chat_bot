# src/main.py
import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser(description="RAG Chat System")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    parser_ingest = subparsers.add_parser("ingest", help="Ingest documents into FAISS index")
    parser_ingest.add_argument("--data-path", required=True, help="Path to data directory")
    parser_ingest.add_argument("--index-path", required=True, help="Path to save FAISS index")

    # Chat/query command
    parser_chat = subparsers.add_parser("chat", help="Query the RAG system")
    parser_chat.add_argument("--index-path", required=True, help="Path to FAISS index")
    parser_chat.add_argument("--question", required=True, help="Question to ask")

    args = parser.parse_args()

    if args.command == "ingest":
        # Import here to avoid import issues
        from ingest import ingest
        print(f"Ingesting documents from {args.data_path}...")
        ingest(args.data_path, args.index_path)
    elif args.command == "chat":
        # Import here to avoid import issues
        from query import answer_query
        print(f"Querying index at {args.index_path}...")
        result = answer_query(
            question=args.question,
            index_path=args.index_path,
            openai_api_key=os.environ.get("OPENAI_API_KEY")
        )
        print("\n" + "="*60)
        print("RESULT:")
        print("="*60)
        print(result)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
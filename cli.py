"""
Command Line Interface for RAG System
Simple CLI for document ingestion and querying
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.rag_engine import RAGEngine


class RAGCli:
    """Command-line interface for RAG system"""
    
    def __init__(self):
        """Initialize CLI"""
        print("\n" + "="*70)
        print("  ENDEE RAG SYSTEM - Command Line Interface")
        print("="*70 + "\n")
        
        self.rag_engine = RAGEngine()
    
    def display_menu(self):
        """Display main menu"""
        print("\n" + "-"*70)
        print("MENU:")
        print("-"*70)
        print("1. Ingest Document")
        print("2. Ask Question")
        print("3. View Vector Store Stats")
        print("4. Clear Vector Store")
        print("5. Exit")
        print("-"*70)
    
    def ingest_document(self):
        """Handle document ingestion"""
        print("\n" + "="*70)
        print("DOCUMENT INGESTION")
        print("="*70)
        
        file_path = input("\nEnter path to document (PDF or TXT): ").strip()
        
        if not os.path.exists(file_path):
            print(f"❌ Error: File not found: {file_path}")
            return
        
        try:
            num_chunks = self.rag_engine.ingest_document(file_path)
            print(f"\n✅ Successfully ingested document: {num_chunks} chunks stored in ENDEE")
        except Exception as e:
            print(f"\n❌ Error ingesting document: {str(e)}")
    
    def ask_question(self):
        """Handle question answering"""
        print("\n" + "="*70)
        print("ASK A QUESTION")
        print("="*70)
        
        # Check if documents are loaded
        stats = self.rag_engine.get_store_stats()
        if stats['total_vectors'] == 0:
            print("\n⚠ Warning: No documents in vector store. Please ingest documents first.")
            return
        
        question = input("\nEnter your question: ").strip()
        
        if not question:
            print("❌ Error: Question cannot be empty")
            return
        
        top_k = input("Number of contexts to retrieve (default 5): ").strip()
        top_k = int(top_k) if top_k.isdigit() else 5
        
        try:
            print("\n🔍 Searching ENDEE vector database...")
            result = self.rag_engine.generate_answer(
                question=question,
                top_k=top_k
            )
            
            # Display results
            print("\n" + "="*70)
            print("ANSWER")
            print("="*70)
            print(f"\n{result['answer']}")
            
            print("\n" + "-"*70)
            print("SOURCES")
            print("-"*70)
            for source in result['sources']:
                print(f"  - {source}")
            
            # Show contexts
            show_contexts = input("\nShow retrieved contexts? (y/n): ").strip().lower()
            if show_contexts == 'y':
                print("\n" + "-"*70)
                print("RETRIEVED CONTEXTS (from ENDEE)")
                print("-"*70)
                for idx, context in enumerate(result['contexts'], 1):
                    print(f"\n[Context {idx}]")
                    print(f"{context[:300]}...")
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
    
    def show_stats(self):
        """Display vector store statistics"""
        stats = self.rag_engine.get_store_stats()
        
        print("\n" + "="*70)
        print("ENDEE VECTOR STORE STATISTICS")
        print("="*70)
        print(f"\nTotal Vectors:     {stats['total_vectors']}")
        print(f"Embedding Dimension: {stats['dimension']}")
        print(f"Storage Size:      {stats['storage_size_mb']:.2f} MB")
        print(f"Persist Directory: {stats['persist_directory']}")
        print("="*70)
    
    def clear_store(self):
        """Clear vector store"""
        confirm = input("\n⚠ Are you sure you want to clear the vector store? (yes/no): ").strip().lower()
        
        if confirm == 'yes':
            self.rag_engine.clear_store()
            print("✅ Vector store cleared successfully")
        else:
            print("❌ Operation cancelled")
    
    def run(self):
        """Main CLI loop"""
        while True:
            self.display_menu()
            
            choice = input("\nEnter your choice (1-5): ").strip()
            
            if choice == '1':
                self.ingest_document()
            elif choice == '2':
                self.ask_question()
            elif choice == '3':
                self.show_stats()
            elif choice == '4':
                self.clear_store()
            elif choice == '5':
                print("\n" + "="*70)
                print("Thank you for using ENDEE RAG System!")
                print("="*70 + "\n")
                break
            else:
                print("\n❌ Invalid choice. Please enter 1-5.")


def main():
    """Entry point"""
    try:
        cli = RAGCli()
        cli.run()
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user. Exiting...")
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

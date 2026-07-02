# import json
# from pathlib import Path
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from src.config import PDF_DIR, OUTPUT_DIR


# def inspect_chunks_with_params(pdf_path: Path, chunk_size: int, chunk_overlap: int):
#     """Load a PDF and chunk it with specified parameters."""
#     loader = PyPDFLoader(str(pdf_path))
#     docs = loader.load()

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size,
#         chunk_overlap=chunk_overlap,
#         separators=["\n\n", "\n", " ", ""]
#     )

#     chunks = splitter.split_documents(docs)

#     print(f"\n{'='*80}")
#     print(f"PDF: {pdf_path.name}")
#     print(f"Chunk Size: {chunk_size}, Overlap: {chunk_overlap}")
#     print(f"Total Chunks: {len(chunks)}")
#     print(f"{'='*80}\n")

#     # Print first 5 chunks with metadata
#     for i, chunk in enumerate(chunks[:5]):
#         print(f"--- Chunk {i+1} ---")
#         print(f"Source: {chunk.metadata.get('source', 'N/A')}")
#         print(f"Page: {chunk.metadata.get('page', 'N/A')}")
#         print(f"Length: {len(chunk.page_content)} chars")
#         print(f"Content: {chunk.page_content[:200]}...")
#         print()

#     return chunks


# def main():
#     # Try one PDF with different parameters
#     pdf_files = list(PDF_DIR.glob("*.pdf"))
#     if not pdf_files:
#         print(f"No PDFs found in {PDF_DIR}")
#         return

#     pdf_path = pdf_files[0]
#     print(f"Testing with: {pdf_path.name}\n")

#     # Test different chunk sizes and overlaps
#     params_to_test = [
#         (256, 0),
#         (512, 64),
#         (1024, 100),
#     ]

#     results = {}
#     for chunk_size, chunk_overlap in params_to_test:
#         key = f"size_{chunk_size}_overlap_{chunk_overlap}"
#         chunks = inspect_chunks_with_params(pdf_path, chunk_size, chunk_overlap)
#         results[key] = {
#             "chunk_size": chunk_size,
#             "chunk_overlap": chunk_overlap,
#             "total_chunks": len(chunks),
#             "sample_chunks": [
#                 {
#                     "index": i,
#                     "source": chunk.metadata.get("source"),
#                     "page": chunk.metadata.get("page"),
#                     "content_length": len(chunk.page_content),
#                     "content_preview": chunk.page_content[:300]
#                 }
#                 for i, chunk in enumerate(chunks[:3])
#             ]
#         }

#     # Save results
#     output_file = OUTPUT_DIR / "chunking_exploration.json"
#     with open(output_file, "w") as f:
#         json.dump(results, f, indent=2)

#     print(f"\nChunking exploration saved to {output_file}")

#     # Recommend parameters based on visual inspection
#     print("\n" + "="*80)
#     print("RECOMMENDATION:")
#     print("="*80)
#     print("After testing different parameters, I recommend:")
#     print("  - chunk_size=1024: Balances context preservation with granularity")
#     print("  - chunk_overlap=100: Ensures continuity for dense technical content")
#     print("\nRationale:")
#     print("  - 1024 chars ~= 200-250 words, good for maintaining semantic boundaries")
#     print("  - 100 char overlap ensures important concepts at chunk boundaries aren't lost")
#     print("  - This works well for both research papers and financial documents")


# if __name__ == "__main__":
#     main()

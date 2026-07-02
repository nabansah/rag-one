from src.chunking import load_chunks

chunks = load_chunks()

print(f"Total chunks: {len(chunks)}\n")

print(chunks[0])

for i, chunk in enumerate(chunks[:7]):  # Print first 7
    print(f"{'='*80}")
    print(f"Chunk {i}")
    print(f"{'='*80}")
    print(f"Source: {chunk.metadata.get('source')}")
    print(f"Page: {chunk.metadata.get('page')}")
    print(f"Chunk Index: {chunk.metadata.get('chunk_index')}")
    print(f"Length: {len(chunk.page_content)} chars")
    print(f"\nContent:\n{chunk.page_content}\n")



###################
# # Option 2: Print All Chunks
# # If you want to see everything (all 105 chunks):


# for i, chunk in enumerate(chunks):
#     print(f"\n{'='*60}\nChunk {i}\n{'='*60}")
#     print(f"Source: {chunk.metadata['source']}")
#     print(f"Page: {chunk.metadata['page']}")
#     print(f"{chunk.page_content}\n")



###################
# # Option 3: Print with Filtering
# # Print only chunks from a specific PDF:

# # Filter for 10k.pdf only
# ten_k_chunks = [c for c in chunks if c.metadata.get('source') == 'src/data/10k.pdf']

# print(f"Found {len(ten_k_chunks)} chunks from 10k.pdf\n")

# for chunk in ten_k_chunks[:3]:
#     print(f"{chunk.page_content}\n")



###################
# Option 4: Print Summary Statistics

# print(f"Total Chunks: {len(chunks)}")
# print(f"\nChunks per Source:")
# for source in set(c.metadata['source'] for c in chunks):
#     count = len([c for c in chunks if c.metadata['source'] == source])
#     print(f"  {source}: {count} chunks")

# print(f"\nChunk Size Statistics:")
# sizes = [len(c.page_content) for c in chunks]
# print(f"  Min: {min(sizes)} chars")
# print(f"  Max: {max(sizes)} chars")
# print(f"  Avg: {sum(sizes)//len(sizes)} chars")

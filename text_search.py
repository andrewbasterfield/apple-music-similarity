#!/usr/bin/env python3
"""
Perform semantic music search using plain English text!
This script embeds your text query using the CLAP model and searches the 
PostgreSQL database for the audio tracks that most closely match the vibe.
"""

import argparse
import sys
import psycopg2
import torch
from transformers import ClapModel, ClapProcessor

MODEL_NAME = "laion/clap-htsat-fused"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def embed_text(text: str, download: bool = False):
    print(f"Loading CLAP model and embedding text: '{text}'...", file=sys.stderr)
    processor = ClapProcessor.from_pretrained(MODEL_NAME, local_files_only=not download)
    model = ClapModel.from_pretrained(
        MODEL_NAME, use_safetensors=True, local_files_only=not download
    ).to(DEVICE).eval()
    
    # Process the text
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    
    # Get the text features (this maps to the exact same 512D space as our audio features!)
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
        
    # The output contains pooler_output of shape (1, 512). We grab the first element.
    embedding = text_features.pooler_output[0].cpu().numpy().tolist()
    return embedding

def search_db(conn, embedding, limit):
    query = """
        SELECT artist, title, filepath, genre, 1 - (embedding <=> %s::vector) AS sim
        FROM tracks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    
    # Format the embedding for pgvector
    embedding_str = "[" + ",".join(map(str, embedding)) + "]"
    
    with conn.cursor() as cur:
        cur.execute(query, (embedding_str, embedding_str, limit))
        results = cur.fetchall()
        
    return results

def save_m3u(playlist, filename, prefix=""):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("#EXTM3U\n")
        for track in playlist:
            artist = track[0] or "Unknown"
            title = track[1] or "Unknown"
            filepath = track[2]
            
            if prefix:
                filepath = prefix.rstrip('/') + '/' + filepath.lstrip('/')
                
            f.write(f"#EXTINF:-1,{artist} - {title}\n")
            f.write(f"{filepath}\n")
    print(f"\nSaved {len(playlist)} tracks to {filename}")

def main():
    parser = argparse.ArgumentParser(description="Search your music library using semantic text")
    parser.add_argument("query", help="The text to search for (e.g. 'synth-pop', 'heavy metal guitar', 'relaxing ambient')")
    parser.add_argument("--limit", type=int, default=25, help="Number of results to return")
    parser.add_argument("--out", default="search_results.m3u", help="Output M3U file")
    parser.add_argument("--prefix", default="", help="Prefix to prepend to file paths in M3U")
    parser.add_argument("--db", default="postgresql://postgres:postgres@localhost:5432/postgres", help="DB connection string")
    parser.add_argument("--download", action="store_true", help="Download the model from Hugging Face if not present locally")
    
    args = parser.parse_args()
    
    try:
        conn = psycopg2.connect(args.db)
    except Exception as e:
        print(f"Database connection failed: {e}", file=sys.stderr)
        sys.exit(1)
        
    # 1. Embed the text
    text_vector = embed_text(args.query, args.download)
    
    # 2. Search the database
    results = search_db(conn, text_vector, args.limit)
    
    if not results:
        print("No tracks found with embeddings!")
        sys.exit(0)
        
    # 3. Print the results
    print(f"\nTop {len(results)} matches for '{args.query}':")
    print("-" * 50)
    for i, res in enumerate(results, 1):
        artist, title, _, genre, sim = res
        genre_str = f" [{genre}]" if genre else ""
        print(f"{i:02d}. [Sim: {sim:.3f}] {artist} - {title}{genre_str}")
        
    # 4. Save to M3U
    save_m3u(results, args.out, args.prefix)
    
    conn.close()

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate a "Sonic Journey" playlist.
Starting from a seed track, this script finds the nearest neighbor, then the 
nearest neighbor of THAT track, and so on, creating a smooth path through your music library.
It can traverse as far as possible through your collection!
"""

import argparse
import sys
import psycopg2

def generate_journey(conn, start_id, length):
    playlist = []
    played_ids = set()
    
    current_id = start_id
    
    with conn.cursor() as cur:
        # Force an exact mathematical nearest-neighbor search instead of using the HNSW index.
        # This prevents the approximate index from giving up early when the closest neighbors are excluded.
        #cur.execute("SET enable_indexscan = off;")
        
        cur.execute("SELECT id, artist, title, filepath FROM tracks WHERE id = %s", (current_id,))
        track = cur.fetchone()
        if not track:
            print(f"Error: Track ID {start_id} not found.")
            sys.exit(1)
            
        playlist.append(track)
        played_ids.add(current_id)
        
        print(f"Starting journey at: {track[1]} - {track[2]}")
        
        for i in range(1, length):
            placeholders = ','.join(['%s'] * len(played_ids))
            query = f"""
                SELECT id, artist, title, filepath, 1 - (embedding <=> (SELECT embedding FROM tracks WHERE id = %s)) AS sim
                FROM tracks
                WHERE id NOT IN ({placeholders})
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> (SELECT embedding FROM tracks WHERE id = %s)
                LIMIT 1;
            """
            
            params = [current_id] + list(played_ids) + [current_id]
            
            cur.execute(query, params)
            next_track = cur.fetchone()
            
            if not next_track:
                print("No more tracks found! Reached the end of the collection.")
                break
                
            current_id = next_track[0]
            artist = next_track[1] or "Unknown Artist"
            title = next_track[2] or "Unknown Title"
            sim = next_track[4]
            
            playlist.append(next_track)
            played_ids.add(current_id)
            
            print(f"{i+1:02d}. [Sim: {sim:.3f}] {artist} - {title}")
            
    return playlist

def save_m3u(playlist, filename, prefix=""):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("#EXTM3U\n")
        for track in playlist:
            artist = track[1] or "Unknown"
            title = track[2] or "Unknown"
            filepath = track[3]
            
            if prefix:
                filepath = prefix.rstrip('/') + '/' + filepath.lstrip('/')
                
            f.write(f"#EXTINF:-1,{artist} - {title}\n")
            f.write(f"{filepath}\n")
    print(f"\nSaved {len(playlist)} tracks to {filename}")

def main():
    parser = argparse.ArgumentParser(description="Generate a smooth journey playlist via nearest-neighbor walk")
    parser.add_argument("start_id", type=int, help="The ID of the seed track")
    parser.add_argument("--length", type=int, default=100, help="Number of tracks to traverse (default: 100)")
    parser.add_argument("--out", default="journey.m3u", help="Output m3u file")
    parser.add_argument("--prefix", default="", help="Prefix to prepend to file paths (e.g. 'file:///Users/andrew/Music/')")
    parser.add_argument("--db", default="postgresql://postgres:postgres@localhost:5432/postgres", help="DB connection string")
    
    args = parser.parse_args()
    
    try:
        conn = psycopg2.connect(args.db)
    except Exception as e:
        print(f"Database connection failed: {e}")
        sys.exit(1)
        
    playlist = generate_journey(conn, args.start_id, args.length)
    save_m3u(playlist, args.out, args.prefix)
    
    conn.close()

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate a "Sonic Journey" playlist.
Starting from a seed track, this script finds the nearest neighbor, then the
nearest neighbor of THAT track, and so on, creating a smooth path through your music library.
It can traverse as far as possible through your collection!

Nearest neighbor is a weighted blend of CLAP and MERT similarity (--blend),
so both genre/mood similarity and acoustic texture similarity factor into each hop.
"""

import argparse
import sys
import urllib.parse
import psycopg2

def generate_journey(conn, start_id, length, clap_weight=0.5, mert_weight=0.5, min_sim=None):
    playlist = []
    played_ids = set()

    current_id = start_id

    with conn.cursor() as cur:
        # Force an exact mathematical nearest-neighbor search instead of using the HNSW index.
        # This prevents the approximate index from giving up early when the closest neighbors are excluded.
        #cur.execute("SET enable_indexscan = off;")

        cur.execute(
            "SELECT id, artist, title, filepath, clap_embedding, mert_embedding "
            "FROM tracks WHERE id = %s",
            (current_id,),
        )
        row = cur.fetchone()
        if not row:
            print(f"Error: Track ID {start_id} not found.")
            sys.exit(1)
        if row[4] is None or row[5] is None:
            print(f"Error: Track ID {start_id} is missing a CLAP or MERT embedding, "
                  "so no similarity score can be computed for it.")
            sys.exit(1)

        track = row[:4]
        playlist.append(track)
        played_ids.add(current_id)

        print(f"Starting journey at: {track[1]} - {track[2]}")

        i = 1
        while length is None or i < length:
            placeholders = ','.join(['%s'] * len(played_ids))
            query = f"""
                SELECT id, artist, title, filepath,
                    %s * (1 - (clap_embedding <=> (SELECT clap_embedding FROM tracks WHERE id = %s))) +
                    %s * (1 - (mert_embedding <=> (SELECT mert_embedding FROM tracks WHERE id = %s))) AS sim
                FROM tracks
                WHERE id NOT IN ({placeholders})
                  AND clap_embedding IS NOT NULL
                  AND mert_embedding IS NOT NULL
                ORDER BY sim DESC
                LIMIT 1;
            """

            params = [clap_weight, current_id, mert_weight, current_id] + list(played_ids)
            
            cur.execute(query, params)
            next_track = cur.fetchone()
            
            if not next_track:
                print("No more tracks found! Reached the end of the collection.")
                break
                
            current_id = next_track[0]
            artist = next_track[1] or "Unknown Artist"
            title = next_track[2] or "Unknown Title"
            sim = next_track[4]
            
            if min_sim is not None and sim < min_sim:
                print(f"Stopping early! Next best track ({artist} - {title}) has similarity {sim:.3f}, which is below threshold {min_sim}.")
                break
            
            playlist.append(next_track)
            played_ids.add(current_id)
            
            print(f"{i:02d}. [Sim: {sim:.3f}] {artist} - {title}")
            i += 1
            
    return playlist

def save_m3u(playlist, filename, prefix=""):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("#EXTM3U\n")
        for track in playlist:
            artist = track[1] or "Unknown"
            title = track[2] or "Unknown"
            filepath = track[3]
            
            if prefix:
                filepath = prefix.rstrip('/') + '/' + urllib.parse.quote(filepath.lstrip('/'))

            f.write(f"#EXTINF:-1,{artist} - {title}\n")
            f.write(f"{filepath}\n")
    print(f"\nSaved {len(playlist)} tracks to {filename}")

def main():
    parser = argparse.ArgumentParser(description="Generate a smooth journey playlist via nearest-neighbor walk")
    parser.add_argument("start_id", type=int, help="The ID of the seed track")
    parser.add_argument("--length", type=int, default=None, help="Number of tracks to traverse (default: indefinite)")
    parser.add_argument("--out", default="journey.m3u", help="Output m3u file")
    parser.add_argument("--prefix", default="", help="Prefix to prepend to file paths (e.g. 'file:///Users/YOUR_USERNAME/Music/')")
    parser.add_argument("--db", default="postgresql://postgres:postgres@localhost:5432/postgres", help="DB connection string")
    parser.add_argument("--blend", type=float, default=0.5, help="Blend ratio between 0.0 (100%% CLAP) and 1.0 (100%% MERT). Default: 0.5")
    parser.add_argument("--min-sim", type=float, default=None, help="Stop the journey early if the similarity drops below this threshold (e.g. 0.90)")

    args = parser.parse_args()

    try:
        conn = psycopg2.connect(args.db)
    except Exception as e:
        print(f"Database connection failed: {e}")
        sys.exit(1)

    mert_weight = args.blend
    clap_weight = 1.0 - args.blend
    
    playlist = generate_journey(conn, args.start_id, args.length, clap_weight, mert_weight, args.min_sim)
    save_m3u(playlist, args.out, args.prefix)
    
    conn.close()

if __name__ == "__main__":
    main()

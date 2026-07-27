#!/usr/bin/env python3
"""
Execute a PostgreSQL query and export the results as an M3U playlist.
"""

import argparse
import sys
import urllib.parse
import psycopg2

def export_m3u(conn, query, out_file, prefix=""):
    with conn.cursor() as cur:
        try:
            cur.execute(query)
        except Exception as e:
            print(f"Error executing query:\n{e}", file=sys.stderr)
            sys.exit(1)
            
        # Extract column indices dynamically
        cols = [desc[0] for desc in cur.description]
        
        if 'filepath' not in cols:
            print("Error: Your SQL query MUST return the 'filepath' column to generate a playlist.", file=sys.stderr)
            sys.exit(1)
            
        fp_idx = cols.index('filepath')
        
        # Optionally grab artist and title if the user selected them
        artist_idx = cols.index('artist') if 'artist' in cols else None
        title_idx = cols.index('title') if 'title' in cols else None
        
        tracks = cur.fetchall()
        
    if not tracks:
        print("Your query returned 0 results. No playlist was created.")
        return

    with open(out_file, 'w', encoding='utf-8') as f:
        f.write("#EXTM3U\n")
        
        for row in tracks:
            filepath = row[fp_idx]
            if prefix:
                # Ensure we don't double slash if prefix ends with / and filepath starts with /
                filepath = prefix.rstrip('/') + '/' + urllib.parse.quote(filepath.lstrip('/'))
                
            artist = row[artist_idx] if artist_idx is not None and row[artist_idx] else "Unknown Artist"
            title = row[title_idx] if title_idx is not None and row[title_idx] else "Unknown Title"
            
            f.write(f"#EXTINF:-1,{artist} - {title}\n")
            f.write(f"{filepath}\n")
            
    print(f"🎉 Successfully exported {len(tracks)} tracks to '{out_file}'!")

def main():
    parser = argparse.ArgumentParser(description="Export a SQL query to an M3U playlist.")
    parser.add_argument(
        "query", 
        help="The SQL query to execute (must SELECT 'filepath', and optionally 'artist' and 'title')"
    )
    parser.add_argument(
        "--out", 
        default="playlist.m3u", 
        help="Output M3U filename (default: playlist.m3u)"
    )
    parser.add_argument(
        "--db", 
        default="postgresql://postgres:postgres@localhost:5432/postgres", 
        help="DB connection string"
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional prefix to prepend to the file paths (e.g. 'file:///Users/YOUR_USERNAME/Music/')"
    )
    
    args = parser.parse_args()
    
    try:
        conn = psycopg2.connect(args.db)
    except Exception as e:
        print(f"Database connection failed: {e}", file=sys.stderr)
        sys.exit(1)
        
    export_m3u(conn, args.query, args.out, args.prefix)
    conn.close()

if __name__ == "__main__":
    main()

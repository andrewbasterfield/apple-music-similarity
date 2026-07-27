#!/usr/bin/env python3
"""
Import Embeddings and iTunes Metadata into PostgreSQL (pgvector).
Stores tracks with clean, relative filepaths by stripping out host-specific prefixes.
"""

import argparse
import json
import sys
import plistlib
import unicodedata
import urllib.parse
import psycopg2
from psycopg2.extras import execute_batch

def import_jsonl(conn, jsonl_path, strip_prefix, batch_size=500):
    print(f"Importing {jsonl_path} and stripping prefix: '{strip_prefix}'")
    insert_query = """
        INSERT INTO tracks (filepath, clap_embedding, mert_embedding) 
        VALUES (%s, %s, %s)
        ON CONFLICT (filepath) DO UPDATE 
        SET clap_embedding = COALESCE(EXCLUDED.clap_embedding, tracks.clap_embedding),
            mert_embedding = COALESCE(EXCLUDED.mert_embedding, tracks.mert_embedding);
    """
    
    batch = []
    total_inserted = 0
    skipped_lines = 0

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                skipped_lines += 1
                print(f"Skipping line {line_num}: not valid JSON: {line.strip()[:100]!r}", file=sys.stderr)
                continue

            try:
                if "error" in data:
                    print(f"Skipping line {line_num} due to error: {data['error']}", file=sys.stderr)
                    skipped_lines += 1
                    continue

                filepath = data.get("file")
                embedding = data.get("embedding")

                if not filepath or not embedding:
                    skipped_lines += 1
                    continue

                # Strip the prefix to create a relative, portable path
                if filepath.startswith(strip_prefix):
                    filepath = filepath[len(strip_prefix):]

                # Ensure no leading slash remains
                filepath = filepath.lstrip('/')

                # Normalize to NFC so paths from different filesystems (e.g. macOS's
                # NFD-decomposed filenames vs. this filesystem's NFC) compare equal.
                filepath = unicodedata.normalize('NFC', filepath)

                model_type = data.get("model", "clap")

                # Format pgvector array
                embedding_str = "[" + ",".join(map(str, embedding)) + "]"

                if model_type == "mert":
                    batch.append((filepath, None, embedding_str))
                else:
                    batch.append((filepath, embedding_str, None))

                if len(batch) >= batch_size:
                    with conn.cursor() as cur:
                        execute_batch(cur, insert_query, batch)
                    conn.commit()
                    total_inserted += len(batch)
                    print(f"Inserted {total_inserted} records...", flush=True)
                    batch = []

            except Exception as e:
                skipped_lines += 1
                print(f"Error on line {line_num}: {e}", file=sys.stderr)

    if batch:
        with conn.cursor() as cur:
            execute_batch(cur, insert_query, batch)
        conn.commit()
        total_inserted += len(batch)

    print(f"✅ Imported {total_inserted} tracks from JSONL. Skipped {skipped_lines} line(s).\n")


def import_xml(conn, xml_path, strip_prefix, batch_size=1000):
    print(f"Importing {xml_path} and stripping prefix: '{strip_prefix}'")
    


    print("Parsing XML (this might take a moment)...")
    with open(xml_path, "rb") as f:
        plist = plistlib.load(f)
    
    tracks = plist.get("Tracks", {})
    print(f"Found {len(tracks)} tracks in Library.xml.")

    def flush(batch):
        """Runs a single UPDATE...FROM(VALUES...) statement and returns the number of rows
        actually matched, via cur.rowcount. execute_batch() can't give us that: it splits
        the batch into pages of individually-executed statements, and psycopg2's rowcount
        only reflects the last one."""
        if not batch:
            return 0
        values_sql = ",".join(["(%s,%s,%s,%s,%s::int,%s::int,%s::boolean,%s)"] * len(batch))
        params = [v for row in batch for v in row]
        query = f"""
            UPDATE tracks AS t
            SET title = v.title, artist = v.artist, album = v.album, genre = v.genre,
                year = v.year, rating = v.rating, favorited = v.favorited
            FROM (VALUES {values_sql}) AS v(title, artist, album, genre, year, rating, favorited, filepath)
            WHERE lower(t.filepath) = lower(v.filepath);
        """
        with conn.cursor() as cur:
            cur.execute(query, params)
            matched = cur.rowcount
        conn.commit()
        return matched

    batch = []
    total_attempted = 0
    total_matched = 0

    # If the user provided a 'file://' scheme, parse it down to just the path
    if strip_prefix.startswith("file://"):
        strip_prefix = urllib.parse.unquote(urllib.parse.urlparse(strip_prefix).path)

    for track_info in tracks.values():
        loc = track_info.get("Location")
        if not loc:
            continue
            
        # Parse the file:// URL into a standard unix path
        parsed_url = urllib.parse.urlparse(loc)
        raw_path = urllib.parse.unquote(parsed_url.path)
        
        # Strip the prefix to match the relative path stored in the DB
        if raw_path.startswith(strip_prefix):
            filepath = raw_path[len(strip_prefix):]
        else:
            continue

        filepath = filepath.lstrip('/')
        filepath = unicodedata.normalize('NFC', filepath)

        title = track_info.get("Name")
        artist = track_info.get("Artist")
        album = track_info.get("Album")
        genre = track_info.get("Genre")
        year = track_info.get("Year")
        rating = track_info.get("Rating")
        
        # iTunes sometimes uses 'Loved', sometimes 'Favorited'
        favorited = track_info.get("Loved", False) or track_info.get("Favorited", False)
        
        if not title and not artist:
            continue
            
        batch.append((title, artist, album, genre, year, rating, favorited, filepath))
        total_attempted += 1

        if len(batch) >= batch_size:
            total_matched += flush(batch)
            print(f"Attempted {total_attempted}, matched {total_matched} so far...", flush=True)
            batch = []

    total_matched += flush(batch)

    print(f"✅ Updated metadata for {total_matched} of {total_attempted} XML entries "
          f"({total_attempted - total_matched} had no matching filepath in the DB).\n")


def main():
    parser = argparse.ArgumentParser(description="Import Embeddings and Metadata into PostgreSQL")
    parser.add_argument("--db", default="postgresql://postgres:postgres@localhost:5432/postgres", help="PostgreSQL connection string")
    
    parser.add_argument("--jsonl", help="Path to embeddings.jsonl file")
    parser.add_argument("--strip-json-prefix", help="Prefix to strip from JSONL filepaths (Required if --jsonl is set)")
    
    parser.add_argument("--xml", help="Path to iTunes Library.xml file")
    parser.add_argument("--strip-xml-prefix", help="Prefix to strip from XML filepaths (Required if --xml is set)")
    
    args = parser.parse_args()
    
    if args.jsonl and not args.strip_json_prefix:
        parser.error("--strip-json-prefix is required when importing a --jsonl file.")
    if args.xml and not args.strip_xml_prefix:
        parser.error("--strip-xml-prefix is required when importing an --xml file.")
        
    if not args.jsonl and not args.xml:
        parser.error("You must specify either --jsonl, --xml, or both.")
        
    print(f"Connecting to database: {args.db}")
    try:
        conn = psycopg2.connect(args.db)
    except Exception as e:
        print(f"Failed to connect to database: {e}", file=sys.stderr)
        sys.exit(1)
        
    if args.jsonl:
        import_jsonl(conn, args.jsonl, args.strip_json_prefix)
        
    if args.xml:
        import_xml(conn, args.xml, args.strip_xml_prefix)
        
    conn.close()

if __name__ == "__main__":
    main()

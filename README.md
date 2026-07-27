# Apple Music / iTunes Local Music Similarity Search

This project generates embeddings for your local music library and loads them into a PostgreSQL database. With `pgvector`, you get fast semantic and musical similarity search across your whole iTunes/Apple Music library.

## Prerequisites

1. **Python 3.10+**
2. **FFmpeg** (installed and available on your system path)
3. **PostgreSQL** with the **`pgvector`** extension installed.

Install the Python dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers librosa soundfile ffmpeg-python numpy psycopg2-binary
```

---

## Step 1: Database Setup

Before running the import scripts, connect to your PostgreSQL database and run the following SQL to build the schema:

```sql
-- 1. Enable the vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create the main tracks table with all metadata columns
CREATE TABLE IF NOT EXISTS tracks (
    id SERIAL PRIMARY KEY,
    title TEXT,
    artist TEXT,
    album TEXT,
    genre TEXT,
    year INT,
    rating INT,
    favorited BOOLEAN DEFAULT FALSE,
    filepath TEXT UNIQUE,
    clap_embedding vector(512),
    mert_embedding vector(1024)
);

-- 3. Create HNSW indexes for fast cosine similarity search
CREATE INDEX IF NOT EXISTS tracks_clap_embedding_idx 
ON tracks USING hnsw (clap_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS tracks_mert_embedding_idx 
ON tracks USING hnsw (mert_embedding vector_cosine_ops);
```

---

## Step 2: Generate Audio Embeddings

Use `embed_track.py` to process your audio files. This script decodes the audio via FFmpeg, passes it through either the Hugging Face CLAP model (for text/audio joint space) or the MERT model (for deep acoustic understanding), and extracts the embedding. It outputs the results as JSONL.

**For CLAP embeddings (joint audio/text embedding space, 512 dimensions):**
```bash
./embed_track.py --model clap --download /path/to/music/*.m4a > clap_embeddings.jsonl
```

**For MERT embeddings (deep audio-to-audio matching, 1024 dimensions):**
```bash
./embed_track.py --model mert --download /path/to/music/*.m4a > mert_embeddings.jsonl
```

*(Note: The `--download` flag tells the script to download the model from Hugging Face if you don't already have it locally. After the first run, you can drop the flag to use the cached local files.)*

To pre-fetch a model's weights without embedding anything yet, add `--download-only` and skip the file arguments:
```bash
./embed_track.py --model clap --download-only
./embed_track.py --model mert --download-only
```

---

## Step 3: Import Data into PostgreSQL

Use `import_data.py` to load your embeddings and your iTunes metadata into the database.
You must provide `--strip-json-prefix` and `--strip-xml-prefix` so the absolute filepaths from both sources get stripped down to clean, relative paths (e.g., `Artist/Album/Track.m4a`). That's what keeps the database portable across machines.

`--jsonl` only takes one embeddings file per run, so import the CLAP file together with your iTunes metadata first, then import the MERT file in a second pass. Both passes upsert on `filepath`, so the second pass fills in `mert_embedding` on the same rows without disturbing `clap_embedding`:

```bash
./import_data.py \
  --db "postgresql://user:password@localhost:5432/your_database" \
  --jsonl clap_embeddings.jsonl \
  --strip-json-prefix "/path/to/your/music/library/Media.localized/Music/" \
  --xml Library.xml \
  --strip-xml-prefix "file:///Users/YOUR_USERNAME/Music/Music/Media.localized/Music/"

./import_data.py \
  --db "postgresql://user:password@localhost:5432/your_database" \
  --jsonl mert_embeddings.jsonl \
  --strip-json-prefix "/path/to/your/music/library/Media.localized/Music/"
```

---

## How to Query for Similar Music Manually

Find the most similar tracks to a target song using cosine distance (`<=>`) across the CLAP embeddings.

Example: Find 10 tracks similar to the track with `id = 268`:

```sql
SELECT t2.artist, t2.title, t2.genre, 
       1 - (t1.clap_embedding <=> t2.clap_embedding) AS similarity
FROM tracks t1, tracks t2
WHERE t1.id = 268 AND t1.id != t2.id
ORDER BY t1.clap_embedding <=> t2.clap_embedding
LIMIT 10;
```

To turn any such query straight into a playlist instead of reading the rows by eye, pipe it into `query_to_m3u.py` (it works with any query that returns a `filepath` column, not just similarity searches):

```bash
./query_to_m3u.py "SELECT t2.filepath, t2.artist, t2.title FROM tracks t1, tracks t2 WHERE t1.id = 268 AND t1.id != t2.id ORDER BY t1.clap_embedding <=> t2.clap_embedding LIMIT 10" \
  --out similar_to_268.m3u \
  --prefix "file:///Users/YOUR_USERNAME/Music/Music/Media.localized/Music/"
```

### Multiple Seeds

You can blend the vibe of multiple tracks together by calculating their average vector (centroid) using a CTE. This finds tracks that sit right in the mathematical middle of all your seeds.

```sql
WITH seed AS (
    -- 1. Calculate the average vector of your seed tracks
    SELECT avg(clap_embedding) AS center_vector
    FROM tracks
    WHERE id IN (268, 500, 1510) -- Put your seed track IDs here!
)
SELECT t.artist, 
       t.title, 
       t.genre, 
       1 - (t.clap_embedding <=> seed.center_vector) AS similarity
FROM tracks t, seed
-- 2. Exclude the seed tracks themselves from the results
WHERE t.id NOT IN (268, 500, 1510) 
ORDER BY t.clap_embedding <=> seed.center_vector
LIMIT 10;
```

### Blending CLAP and MERT Similarity

CLAP captures genre/mood-level "vibe," MERT captures the underlying acoustic texture. Averaging the cosine similarity from both spaces gives you a combined score that's a better similarity signal than either one alone. The example below builds a centroid from every track by a set of artists, across both embedding spaces, then ranks the whole library against it:

```sql
WITH centroid AS (
    SELECT
      avg(clap_embedding) AS clap_center_vector,
      avg(mert_embedding) AS mert_center_vector
    FROM tracks
    WHERE artist IN ('Daft Punk', 'Fleetwood Mac', 'Radiohead') -- Put your seed artists here!
    AND clap_embedding IS NOT NULL AND mert_embedding IS NOT NULL
)
SELECT
    t.artist,
    t.title,
    t.album,
    t.year,
    (1 - (t.clap_embedding <=> c.clap_center_vector)) AS clap_similarity,
    (1 - (t.mert_embedding <=> c.mert_center_vector)) AS mert_similarity,
    0.5 * (1 - (t.clap_embedding <=> c.clap_center_vector)) + 0.5 * (1 - (t.mert_embedding <=> c.mert_center_vector)) AS combined_similarity
FROM tracks t, centroid c
WHERE t.clap_embedding IS NOT NULL AND t.mert_embedding IS NOT NULL
ORDER BY combined_similarity DESC
LIMIT 10;
```
*(Note: adjust the `0.5` / `0.5` weights to favour CLAP's genre/mood matching or MERT's acoustic matching.)*

---

## Generate a "Sonic Journey" Playlist

Use `journey_playlist.py` to generate a `.m3u` playlist via a greedy nearest-neighbor walk through your music collection. Given a seed track, it finds the nearest neighbor, then the nearest neighbor of *that* track, and so on, creating a continuous musical journey.

Each hop is picked using a weighted blend of CLAP and MERT similarity, the same combined score from the [Blending CLAP and MERT Similarity](#blending-clap-and-mert-similarity) example above. Tracks missing either embedding are skipped.

```bash
./journey_playlist.py 1510 --length 30 --out journey.m3u
```
*(Replace `1510` with the ID of the track you want to start from. The script writes portable relative paths to the `.m3u` file, so it works directly in iTunes/Apple Music.)*

Use `--blend` to favour genre/mood similarity or acoustic similarity when choosing the next track: `0.0` is 100% CLAP, `1.0` is 100% MERT, default is `0.5`.

```bash
./journey_playlist.py 1510 --length 30 --blend 0.8 --out journey.m3u
```

If you omit `--length`, the journey runs until it exhausts every track in your library with both embeddings, and similarity quality degrades in the last stretch as the walk gets forced into bigger jumps between whatever's left. Use `--min-sim` to stop the journey as soon as the next hop's similarity drops below a threshold, instead of (or as well as) capping `--length`:

```bash
./journey_playlist.py 1510 --min-sim 0.92 --out journey.m3u
```

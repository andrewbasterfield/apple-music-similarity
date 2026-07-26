# iTunes Music Classifier & Semantic Search

This project analyzes your local music library by generating CLAP (Contrastive Language-Audio Pretraining) embeddings, and loads them into a PostgreSQL database. By leveraging `pgvector`, you can perform blazing-fast semantic and musical similarity searches across your entire iTunes/Apple Music library.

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

Before running the import scripts, configure your PostgreSQL database. Connect to your database and run the following SQL commands to build the schema:

```sql
-- 1. Enable the vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create the main tracks table with all metadata columns
CREATE TABLE IF NOT EXISTS tracks (
    id SERIAL PRIMARY KEY,
    filepath TEXT UNIQUE,
    embedding vector(512),
    title TEXT,
    artist TEXT,
    album TEXT,
    genre TEXT,
    year INT
);

-- 3. Create an HNSW index for ultra-fast Cosine similarity search
CREATE INDEX IF NOT EXISTS tracks_embedding_idx 
ON tracks USING hnsw (embedding vector_cosine_ops);
```

---

## Step 2: Generate Audio Embeddings

Use `embed_track.py` to process your audio files. This script decodes the audio via FFmpeg, passes it through the Hugging Face CLAP model, and extracts the 512-dimensional joint audio-text embedding. It outputs the results as JSONL.

```bash
./embed_track.py /path/to/music/*.m4a > embeddings.jsonl
```
*(Note: The script caches the model locally and avoids network requests to Hugging Face once downloaded).*

---

## Step 3: Import Data into PostgreSQL

Use the unified `import_data.py` script to load both your embeddings and your iTunes metadata into the database. 
You must provide the `--strip-json-prefix` and `--strip-xml-prefix` arguments so that the absolute filepaths from both sources are stripped down to clean, relative paths (e.g., `Artist/Album/Track.m4a`). This makes your database fully portable!

```bash
./import_data.py \
  --db "postgresql://user:password@localhost:5432/your_database" \
  --jsonl embeddings.jsonl \
  --strip-json-prefix "/extzfs/music/Music/Media.localized/Music/" \
  --xml Library.xml \
  --strip-xml-prefix "file:///Users/andrew/Music/Music/Media.localized/Music/"
```

---

## Step 4: Generate a "Sonic Journey" Playlist

You can use the `journey_playlist.py` script to generate a `.m3u` playlist that acts like a space-filling curve through your music collection. Given a seed track, it finds the nearest neighbor, then the nearest neighbor of *that* track, and so on, creating a smooth and continuous musical journey.

```bash
./journey_playlist.py 1510 --length 30 --out journey.m3u
```
*(Replace `1510` with the ID of the track you want to start from. The script writes portable relative paths to the `.m3u` file, so it works directly in iTunes/Apple Music!)*

---

## How to Query for Similar Music manually

If you want to manually explore your data, you can find the most similar tracks to a target song using Cosine distance (`<=>`).

Example: Find 10 tracks similar to the track with `id = 268`:

```sql
SELECT t2.artist, t2.title, t2.genre, 
       1 - (t1.embedding <=> t2.embedding) AS similarity
FROM tracks t1, tracks t2
WHERE t1.id = 268 AND t1.id != t2.id
ORDER BY t1.embedding <=> t2.embedding
LIMIT 10;
```

### Multiple Seeds (Vibe Blending)

You can blend the vibe of multiple tracks together by calculating their average vector (centroid) using a CTE. This finds tracks that sit right in the mathematical middle of all your seeds.

```sql
WITH seed AS (
    -- 1. Calculate the average vector of your seed tracks
    SELECT avg(embedding) AS center_vector
    FROM tracks
    WHERE id IN (268, 500, 1510) -- Put your seed track IDs here!
)
SELECT t.artist, 
       t.title, 
       t.genre, 
       1 - (t.embedding <=> seed.center_vector) AS similarity
FROM tracks t, seed
-- 2. Exclude the seed tracks themselves from the results
WHERE t.id NOT IN (268, 500, 1510) 
ORDER BY t.embedding <=> seed.center_vector
LIMIT 10;
```

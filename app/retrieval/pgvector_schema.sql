-- prism pgvector schema. Apply once:  psql "$DATABASE_URL" -f app/retrieval/pgvector_schema.sql
-- Embedding dimension 384 matches BAAI/bge-small-en-v1.5; change vector(384)
-- if EMBEDDING_MODEL changes, and re-embed the corpus.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS prism_chunks (
    collection  text NOT NULL DEFAULT 'default',
    chunk_id    text NOT NULL,
    doc_id      text NOT NULL,
    section     text NOT NULL,
    title       text NOT NULL DEFAULT '',
    heading     text NOT NULL DEFAULT '',
    body        text NOT NULL,
    embedding   vector(384),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (collection, chunk_id)
);

-- HNSW cosine index for approximate kNN at scale.
CREATE INDEX IF NOT EXISTS prism_chunks_embedding_hnsw
    ON prism_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS prism_chunks_collection_idx
    ON prism_chunks (collection);

-- Full-text leg (hybrid sparse search in Postgres). Generated column so
-- ingest never maintains it; GIN index for @@ matching.
ALTER TABLE prism_chunks
    ADD COLUMN IF NOT EXISTS body_tsv tsvector
    GENERATED ALWAYS AS (
        to_tsvector('english',
            coalesce(title, '') || ' ' || coalesce(heading, '') || ' ' || body)
    ) STORED;
CREATE INDEX IF NOT EXISTS prism_chunks_body_tsv_gin
    ON prism_chunks USING gin (body_tsv);

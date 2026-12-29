CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS room_types (
    id            int PRIMARY KEY,
    slug          text UNIQUE NOT NULL,
    name          text NOT NULL,
    max_guests    int  NOT NULL CHECK (max_guests > 0),
    weekday_rate  int  NOT NULL CHECK (weekday_rate > 0),   -- INR, taxes included
    weekend_rate  int  NOT NULL CHECK (weekend_rate > 0),   -- Friday and Saturday nights
    summary       text NOT NULL
);

CREATE TABLE IF NOT EXISTS rooms (
    id            int PRIMARY KEY,
    number        text UNIQUE NOT NULL,
    room_type_id  int NOT NULL REFERENCES room_types(id)
);

CREATE TABLE IF NOT EXISTS reservations (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    room_id          int NOT NULL REFERENCES rooms(id),
    stay             daterange NOT NULL,          -- [check_in, check_out): checkout day is free
    status           text NOT NULL CHECK (status IN ('held','confirmed','blocked','cancelled','expired')),
    session_id       text,
    guests           int,
    total_inr        int,                         -- price is frozen when the hold is made
    guest_name       text,
    guest_email      text,
    reference        text UNIQUE,
    hold_expires_at  timestamptz,
    created_at       timestamptz NOT NULL DEFAULT now(),
    CHECK (NOT isempty(stay) AND NOT lower_inf(stay) AND NOT upper_inf(stay)),
    CHECK (status <> 'held' OR hold_expires_at IS NOT NULL),

    -- The guarantee. Whatever the application does, Postgres refuses two
    -- active stays that overlap in the same room.
    CONSTRAINT no_double_booking EXCLUDE USING gist (
        int4range(room_id, room_id, '[]') WITH &&,
        stay WITH &&
    ) WHERE (status IN ('held','confirmed','blocked'))
);

CREATE INDEX IF NOT EXISTS reservations_open_holds
    ON reservations (hold_expires_at) WHERE status = 'held';
CREATE INDEX IF NOT EXISTS reservations_session ON reservations (session_id);

CREATE TABLE IF NOT EXISTS chunks (
    id         text PRIMARY KEY,
    source     text NOT NULL,
    heading    text NOT NULL,
    content    text NOT NULL,
    embedding  vector(384) NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (
                   setweight(to_tsvector('english', heading), 'A') ||
                   setweight(to_tsvector('english', content), 'B')) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);

CREATE TABLE IF NOT EXISTS chat_messages (
    id          bigserial PRIMARY KEY,
    session_id  text NOT NULL,
    message     jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_messages_session ON chat_messages (session_id, id);

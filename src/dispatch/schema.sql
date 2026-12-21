CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE TABLE IF NOT EXISTS received (uuid uuid PRIMARY KEY);
CREATE TABLE IF NOT EXISTS traffic_events (
    time timestamptz NOT NULL, uuid uuid NOT NULL, lane text, track_id bigint,
    speed_kmh double precision, payload jsonb NOT NULL, PRIMARY KEY(time, uuid)
);
SELECT create_hypertable('traffic_events', 'time', if_not_exists => TRUE);

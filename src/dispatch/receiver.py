"""MQTTS QoS 1 subscriber with transactional UUID deduplication and optional TimescaleDB."""

import json
import os
import time
import uuid
from pathlib import Path

from src.telemetry.agent import mqtt_client
from src.telemetry.store import EventStore


class Dispatcher:
    def __init__(self, dsn=None, local_path=None):
        self.dsn = dsn
        self.conn = None
        self.local = None if dsn else (EventStore(local_path) if local_path else EventStore())
        if dsn:
            self._connect()
            self.conn.execute(
                Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
            )
            self.conn.commit()

    def _connect(self):
        import psycopg

        if self.conn is None or self.conn.closed:
            self.conn = psycopg.connect(self.dsn, connect_timeout=5)
        return self.conn

    def accept(self, event):
        uuid.UUID(event["uuid"])
        if self.local:
            self.local.put([event])
            self.local.mark([event["uuid"]], sent=True)
            return
        db = self._connect()
        with db.transaction():
            new = db.execute(
                "INSERT INTO received(uuid) VALUES(%s) ON CONFLICT DO NOTHING RETURNING uuid",
                (event["uuid"],),
            ).fetchone()
            if new:
                db.execute(
                    """INSERT INTO traffic_events(time,uuid,lane,track_id,speed_kmh,payload)
                    VALUES(to_timestamp(%s),%s,%s,%s,%s,%s::jsonb)""",
                    (
                        event["occurred"],
                        event["uuid"],
                        event["lane"],
                        event["track_id"],
                        event.get("speed_kmh"),
                        json.dumps(event),
                    ),
                )

    def close(self):
        if self.conn is not None and not self.conn.closed:
            self.conn.close()
            self.conn = None


def main():
    host = os.getenv("MQTT_HOST")
    if not host:
        raise SystemExit("Задайте MQTT_HOST для приймання телеметрії")
    delay = 1
    while True:
        client = mqtt_client(subscriber=True)
        dispatcher = None
        try:
            dispatcher = Dispatcher(os.getenv("TIMESCALE_DSN"))

            def connected(cl, userdata, flags, rc, properties):
                if not rc.is_failure:
                    cl.subscribe(os.getenv("MQTT_TOPIC", "traffic/v1/crossings"), qos=1)

            def receive(cl, userdata, msg):
                dispatcher.accept(json.loads(msg.payload))
                cl.ack(msg.mid, msg.qos)

            client.on_connect, client.on_message = connected, receive
            client.connect(host, int(os.getenv("MQTT_PORT", "8883")))
            delay = 1
            client.loop_forever()
        except Exception:
            time.sleep(delay)
            delay = min(30, delay * 2)
        finally:
            if dispatcher is not None:
                dispatcher.close()
            client.disconnect()


if __name__ == "__main__":
    main()

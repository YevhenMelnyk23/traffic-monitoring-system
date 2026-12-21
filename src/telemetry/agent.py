"""python -m src.telemetry.agent runs the Redis -> MQTTS relay in a separate process."""

import json
import os
import ssl
import threading
import time

import paho.mqtt.client as mqtt
import redis

from .store import EventStore

REDIS_KEY = "traffic:events:v1"


def mqtt_client(*, subscriber=False):
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        clean_session=not subscriber,
        client_id=os.getenv("DISPATCH_ID", "traffic-dispatch") if subscriber else "",
        manual_ack=subscriber,
    )
    ctx = ssl.create_default_context(cafile=os.getenv("MQTT_CA") or None)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    if os.getenv("MQTT_CERT") and os.getenv("MQTT_KEY"):
        ctx.load_cert_chain(os.environ["MQTT_CERT"], os.environ["MQTT_KEY"])
    client.tls_set_context(ctx)
    if os.getenv("MQTT_USER"):
        client.username_pw_set(os.environ["MQTT_USER"], os.environ["MQTT_PASSWORD"])
    client.connect_timeout = 3
    return client


class RelayAgent:
    def __init__(self, store):
        self.store = store
        self.redis = (
            redis.Redis.from_url(
                os.environ["REDIS_URL"],
                decode_responses=True,
                socket_connect_timeout=0.35,
                socket_timeout=0.5,
            )
            if os.getenv("REDIS_URL")
            else None
        )
        self.client = None
        self.redis_error = None
        self.redis_retry = 0.0
        self.topic = os.getenv("MQTT_TOPIC", "traffic/v1/crossings")

    def _from_redis(self):
        payloads = self.store.pending(mirror=True)
        if payloads:
            batch = {p: json.loads(p)["occurred"] for p in payloads}
            self.redis.zadd(REDIS_KEY, batch, nx=True)
            self.store.mark([json.loads(p)["uuid"] for p in payloads])
        return self.redis.zrange(REDIS_KEY, 0, 99)

    def step(self):
        remote = False
        if self.redis and time.monotonic() >= self.redis_retry:
            try:
                payloads = self._from_redis()
                self.redis_error, remote = None, True
            except redis.RedisError as exc:
                self.redis_error = type(exc).__name__
                self.redis_retry = time.monotonic() + 3
        if not os.getenv("MQTT_HOST"):
            return False
        if not remote:
            payloads = self.store.pending()
        if not payloads:
            return False
        if self.client is None:
            client = mqtt_client()
            connected = threading.Event()
            client.on_connect = (
                lambda cl, ud, fl, rc, pr: connected.set()
                if not rc.is_failure
                else None
            )
            client.connect(os.environ["MQTT_HOST"], int(os.getenv("MQTT_PORT", "8883")))
            client.loop_start()
            if not connected.wait(timeout=4):
                client.loop_stop()
                client.disconnect()
                raise TimeoutError("MQTTS CONNECT")
            self.client = client
        try:
            for payload in payloads:
                info = self.client.publish(self.topic, payload, qos=1)
                info.wait_for_publish(timeout=4)
                if not info.is_published():
                    raise TimeoutError("MQTTS PUBACK")
                self.store.mark([json.loads(payload)["uuid"]], sent=True)
                if remote:
                    self.redis.zrem(REDIS_KEY, payload)
        except Exception:
            self.close()
            raise
        return True

    def close(self):
        if self.client is not None:
            self.client.disconnect()
            self.client.loop_stop()
            self.client = None


def main():
    from .queue import WatchdogSupervisor

    agent = RelayAgent(EventStore())
    watchdog = WatchdogSupervisor("relay", agent.step, 0.4)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        watchdog.close()
        agent.close()


if __name__ == "__main__":
    main()

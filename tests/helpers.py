from __future__ import annotations

from fastapi.testclient import TestClient

from tests.synth import series_b64

PASSWORD = "correct-horse-1"


def nonce(c: TestClient) -> str:
    return c.get("/nonce").json()["nonce"]


def enroll(c: TestClient, login: str = "ivanov", identity: int = 7, live: float = 0.9, password: str = PASSWORD,
           station: str = "ws-01", scenario: str = "office_day", n: int = 8):
    return c.post("/enroll", json={
        "login": login, "password": password, "frames": series_b64(identity, n, live=live),
        "nonce": nonce(c), "station": station, "scenario": scenario,
    })


def login(c: TestClient, login: str = "ivanov", identity: int = 7, live: float = 0.9, password: str = PASSWORD,
          station: str = "ws-01", scenario: str = "office_day", n: int = 4, static: bool = False,
          noise: int = 0, nonce_value: str | None = None, faces: int = 1):
    return c.post("/login", json={
        "login": login, "password": password,
        "frames": series_b64(identity, n, live=live, static=static, noise=noise, faces=faces),
        "nonce": nonce_value or nonce(c), "station": station, "scenario": scenario,
    })


def verify(c: TestClient, token: str, identity: int = 7, live: float = 0.9, station: str = "ws-01",
           scenario: str = "office_day", n: int = 2, faces: int = 1):
    return c.post("/session/verify", headers={"Authorization": f"Bearer {token}"}, json={
        "frames": series_b64(identity, n, live=live, faces=faces) if faces else series_b64(0, n),
        "nonce": nonce(c), "station": station, "scenario": scenario,
    })

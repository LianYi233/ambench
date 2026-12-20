# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of live observations, paired model noise and C0-C3 command logging."""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_wb_b import _metadata, runtime  # noqa: F401
from wb_c_noise import ACK_KEY, NOISE_KEY, PROTOCOL, PairedPolicy, digest, draw_noise

import wb_c as c


def test_explicit_noise_matches_only_one_pair() -> None:
    noise = draw_noise(93000, 0)
    noise.flags.writeable = False
    seen = []

    def infer(obs, *, noise):
        seen.append((obs, noise))
        return {"actions": noise[:, :12]}

    model = PairedPolicy(SimpleNamespace(infer=infer))
    output = model.infer({"obs": 7, NOISE_KEY: noise})
    assert output[ACK_KEY] == digest(draw_noise(93000, 0))
    assert output[ACK_KEY] != digest(draw_noise(93000, 1))
    assert output[ACK_KEY] != digest(draw_noise(93001, 0))
    assert seen[0][0] == {"obs": 7} and seen[0][1].flags.writeable
    np.testing.assert_array_equal(output["actions"], noise[:, :12])
    with pytest.raises(ValueError, match="OpenPI"):
        PairedPolicy(SimpleNamespace(infer=lambda obs: obs))
    for bad in [None, noise.astype(np.float64), noise[:, :12], noise * np.nan]:
        with pytest.raises(ValueError, match="noise"):
            model.infer({NOISE_KEY: bad})


def _client(monkeypatch, env, seen, *, ack=True, protocol=PROTOCOL):
    def infer(obs, *, noise):
        assert NOISE_KEY not in obs
        seen.append((env.t, digest(noise), obs["am_bench/base_pos"].copy()))
        pred = np.zeros((50, 12), dtype=np.float32)
        pred[:, 3] = 1
        pred[:, 0] = obs["am_bench/base_pos"][0] + np.arange(50) ** 2 / 10000 + noise[:, 0] * 0.001
        pred[:, 7] = np.arange(50) / 100
        return {"actions": pred}

    model = PairedPolicy(SimpleNamespace(infer=infer))

    def request(obs):
        result = model.infer(obs)
        if not ack:
            result.pop(ACK_KEY)
        return result

    def connect(host, port):
        assert (host, port) == ("127.0.0.1", 18006)
        return SimpleNamespace(
            infer=request, get_server_metadata=lambda: {**_metadata(), "paired_noise_protocol": protocol}
        )

    monkeypatch.setitem(
        sys.modules, "openpi_client.websocket_client_policy", SimpleNamespace(WebsocketClientPolicy=connect)
    )


def test_live_feedback_and_paired_noise(runtime, tmp_path, monkeypatch):
    env, app, _ = runtime
    seen = []
    _client(monkeypatch, env, seen)
    args = argparse.Namespace(output_dir=tmp_path, expected_checkpoint="/model/10000")
    c.compare(env, app, args)
    assert len(seen) == 36 and [t for t, _, _ in seen] == [0, 150, 300] * 12
    assert len({sha for _, sha, _ in seen}) == 9
    assert len(c.read_jsonl(tmp_path / "initialization.jsonl")) == 12
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "completed"
    with np.load(tmp_path / "predictions.npz", allow_pickle=False) as data:
        pred = data["predictions"]
        assert pred.shape == (36, 50, 12)
        for start in range(0, 36, 3):
            for k in (1, 2):
                np.testing.assert_array_equal(seen[start + k][2], pred[start + k - 1, 24, :3])
        np.testing.assert_array_equal(pred[0], pred[9])
    rows = c.read_jsonl(tmp_path / "requests.jsonl")
    assert rows[9]["first_xyz_correction_mm"] == 0
    assert rows[10]["first_xyz_correction_mm"] == pytest.approx(
        np.linalg.norm(pred[9, 25, :3] - pred[10, 0, :3]) * 750, abs=1e-4
    )
    assert all(row["first_xyz_correction_mm"] == 0 for row in rows if row["variant"] != "C3")
    requests = tmp_path / "requests.jsonl"
    original = requests.read_bytes()
    rows[1]["observation"] = rows[0]["observation"]
    requests.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Stale base_pos"):
        c.verify(tmp_path)
    requests.write_bytes(original)
    with (tmp_path / "trace.csv").open() as stream:
        trace = list(csv.DictReader(stream))
    assert len(trace) == 4320
    trace[360 * 3 + 155]["cmd_0"] = "0.8"
    with (tmp_path / "trace.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    with pytest.raises(ValueError, match="Unexpected commands"):
        c.verify(tmp_path)


@pytest.mark.parametrize("bad", ["stale", "ack", "contact"])
def test_invalid_run_does_not_publish(runtime, tmp_path, monkeypatch, bad):
    env, app, _ = runtime
    seen = []
    _client(monkeypatch, env, seen, ack=bad != "ack", protocol=None if bad == "stale" else PROTOCOL)
    if bad == "contact":
        original = env.begin_validated_rollout

        def after_hold():
            original()
            env.contact = True

        env.begin_validated_rollout = after_hold
    with pytest.raises(
        (ValueError, RuntimeError),
        match={"stale": "serve-c", "ack": "acknowledgement", "contact": "Unexpected contact"}[bad],
    ):
        c.compare(env, app, argparse.Namespace(output_dir=tmp_path, expected_checkpoint="/model/10000"))
    assert not (tmp_path / "medians.json").exists()
    assert len(seen) == (0 if bad == "stale" else 1)


def test_sampling_noise_survives_openpi_wire_format() -> None:
    serializer = pytest.importorskip("openpi_client.msgpack_numpy")
    packer = serializer.Packer()
    noise = draw_noise(93002, 2)
    obs = serializer.unpackb(packer.pack({NOISE_KEY: noise, "image": np.zeros((10, 8, 3), dtype=np.uint8)}))
    client = PairedPolicy(SimpleNamespace(infer=lambda obs, *, noise: {"actions": noise[:, :12]}))
    response = serializer.unpackb(packer.pack(client.infer(obs)))
    assert response[ACK_KEY] == digest(noise)
    np.testing.assert_array_equal(response["actions"], noise[:, :12])

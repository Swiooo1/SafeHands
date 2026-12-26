"""Serve an openpi policy (pi0 / pi0.5 fine-tuned on piper_cavity_v7) behind the GR00T ZMQ protocol used by
safehands/v4_rig.Policy, so the closed-loop scripts run unchanged with --port <this port>.
Run inside the openpi venv:
  .venv/bin/python <repo>/third_party/openpi/openpi_zmq_bridge.py --config pi05_piper_lora --dir checkpoints/pi05_piper_lora/b16_15k/5000 --port 5680
Request : {"endpoint": "get_action", "data": {video.agentview (1,H,W,3) uint8, video.wrist, state.eef_pos (1,3), state.eef_axis,
           state.eef_row, state.hand (1,11), annotation.human.task_description [str], seed int}}
Reply   : {"action.arm": (16,9), "action.hand": (16,6)}   (absolute 15-dim actions, same as the GR00T head)
The flow-matching noise is drawn from the request seed, so runs are reproducible and paired across arms."""
import argparse, io, time
import numpy as np, zmq, msgpack


def _enc(o):
    if isinstance(o, np.ndarray):
        b = io.BytesIO(); np.save(b, o, allow_pickle=False); return {"__ndarray_class__": True, "as_npy": b.getvalue()}
    return o


def _dec(o):
    return np.load(io.BytesIO(o["as_npy"]), allow_pickle=False) if isinstance(o, dict) and "__ndarray_class__" in o else o


def to_openpi(d):
    state = np.concatenate([np.asarray(d[k], np.float32).reshape(-1) for k in ("state.eef_pos", "state.eef_axis", "state.eef_row", "state.hand")])
    assert state.shape == (20,), state.shape
    instr = d["annotation.human.task_description"]; instr = instr[0] if isinstance(instr, (list, tuple)) else instr
    return {"observation/image": np.asarray(d["video.agentview"]).reshape(-1, *np.asarray(d["video.agentview"]).shape[-3:])[-1].astype(np.uint8),
            "observation/wrist_image": np.asarray(d["video.wrist"]).reshape(-1, *np.asarray(d["video.wrist"]).shape[-3:])[-1].astype(np.uint8),
            "observation/state": state, "prompt": str(instr)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--port", type=int, default=5680); ap.add_argument("--selftest", action="store_true")
    A = ap.parse_args()
    from openpi.training import config as _config
    from openpi.policies import policy_config
    cfg = _config.get_config(A.config); pol = policy_config.create_trained_policy(cfg, A.dir)
    H, D = cfg.model.action_horizon, cfg.model.action_dim

    def act(d):
        seed = int(d.get("seed", 0)) % (2 ** 32)
        noise = np.random.default_rng(seed).standard_normal((H, D)).astype(np.float32)
        a = np.asarray(pol.infer(to_openpi(d), noise=noise)["actions"], np.float32)
        assert a.shape == (H, 15), a.shape
        return {"action.arm": a[:, :9], "action.hand": a[:, 9:]}

    if A.selftest:
        d = {"video.agentview": np.zeros((1, 256, 256, 3), np.uint8), "video.wrist": np.zeros((1, 256, 256, 3), np.uint8),
             "state.eef_pos": np.zeros((1, 3), np.float32), "state.eef_axis": np.array([[1, 0, 0]], np.float32), "state.eef_row": np.array([[0, -1, 0]], np.float32),
             "state.hand": np.zeros((1, 11), np.float32), "annotation.human.task_description": ["pick up the relay and place it at the far end"], "seed": 1}
        r1 = act(d); t = time.time(); r2 = act(d); dt = time.time() - t
        print("selftest ok", r1["action.arm"].shape, r1["action.hand"].shape, "same seed identical:", bool(np.allclose(r1["action.arm"], r2["action.arm"])), "infer %.0f ms" % (dt * 1e3)); return
    sock = zmq.Context().socket(zmq.REP); sock.bind(f"tcp://*:{A.port}"); print(f"[bridge] {A.config} {A.dir} serving on {A.port}", flush=True)
    while True:
        req = msgpack.unpackb(sock.recv(), object_hook=_dec, raw=False); ep = req.get("endpoint", "get_action")
        try:
            if ep == "ping": rep = {"status": "ok", "message": "Server is running"}
            elif ep == "kill": sock.send(msgpack.packb({"status": "ok"})); break
            else: rep = act(req["data"])
        except Exception as e:  # report to the client instead of dying
            rep = {"error": repr(e)}
        sock.send(msgpack.packb(rep, default=_enc))


if __name__ == "__main__":
    main()

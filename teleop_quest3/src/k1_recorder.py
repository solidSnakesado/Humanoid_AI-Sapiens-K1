"""Quest 3 -> K1 시뮬레이션 동작 기록 모듈 (외부 의존성 없음: stdlib + numpy)."""
import json
import os
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

from k1_ik import ARM, DT, EMA, LIMITS, MAX_STEP, ROOT, SIDES

DATA_DIR = Path.home() / "k1_teleop_ws/data"
SCENE_RELPATH = "ai_sapiens_description/mujoco/k1_rev3/scene_gantry.xml"


def ai_sapiens_commit():
    """~/k1_teleop_ws/ai_sapiens 의 현재 git 커밋 해시 반환."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        return out.strip()
    except Exception:
        return "unknown"


def arm_joint_names(model):
    """ARM['left'] + ARM['right'] 순서와 일치하는 10개 팔 관절 이름 목록."""
    by_adr = {int(model.jnt_qposadr[i]): model.joint(i).name for i in range(1, model.njnt)}
    names = []
    for side in SIDES:
        sl = ARM[side]
        names.extend(by_adr[a] for a in range(sl.start, sl.stop))
    return names


def serialize_calibration(human, half_shoulder):
    """ShoulderMap.human 튜플을 JSON 직렬화 가능한 dict로 변환."""
    if human is None:
        return None
    rot, shoulders, arm, r_offset = human
    return {
        "human_half_shoulder_m": float(half_shoulder),
        "arm_length_m": float(arm),
        "rot_human_to_robot": np.asarray(rot, dtype=float).tolist(),
        "shoulders_robot_m": {s: np.asarray(v, dtype=float).tolist() for s, v in shoulders.items()},
        "controller_to_hand_rot_offset": {
            s: np.asarray(v, dtype=float).tolist() for s, v in r_offset.items()
        },
    }


def _pack_episode(frames, meta):
    """프레임 리스트를 npz 저장용 배열 딕셔너리로 변환."""
    n = len(frames)
    arr = {
        "t": np.empty((n,), dtype=np.float64),
        "ctrl_left_pos": np.full((n, 3), np.nan, dtype=np.float32),
        "ctrl_right_pos": np.full((n, 3), np.nan, dtype=np.float32),
        "ctrl_left_rot": np.full((n, 3, 3), np.nan, dtype=np.float32),
        "ctrl_right_rot": np.full((n, 3, 3), np.nan, dtype=np.float32),
        "grip_left": np.zeros((n,), dtype=np.bool_),
        "grip_right": np.zeros((n,), dtype=np.bool_),
        "tracked_left": np.zeros((n,), dtype=np.bool_),
        "tracked_right": np.zeros((n,), dtype=np.bool_),
        "target_left_pos": np.full((n, 3), np.nan, dtype=np.float32),
        "target_right_pos": np.full((n, 3), np.nan, dtype=np.float32),
        "target_left_rot": np.full((n, 3, 3), np.nan, dtype=np.float32),
        "target_right_rot": np.full((n, 3, 3), np.nan, dtype=np.float32),
        "state": np.empty((n, 10), dtype=np.float32),
        "action": np.empty((n, 10), dtype=np.float32),
    }
    for i, f in enumerate(frames):
        arr["t"][i] = f["t"]
        for s in SIDES:
            if f[f"ctrl_{s}_pos"] is not None:
                arr[f"ctrl_{s}_pos"][i] = f[f"ctrl_{s}_pos"]
            if f[f"ctrl_{s}_rot"] is not None:
                arr[f"ctrl_{s}_rot"][i] = f[f"ctrl_{s}_rot"]
            arr[f"grip_{s}"][i] = f[f"grip_{s}"]
            arr[f"tracked_{s}"][i] = f[f"tracked_{s}"]
            if f[f"target_{s}_pos"] is not None:
                arr[f"target_{s}_pos"][i] = f[f"target_{s}_pos"]
            if f[f"target_{s}_rot"] is not None:
                arr[f"target_{s}_rot"][i] = f[f"target_{s}_rot"]
        arr["state"][i] = f["state"]
        arr["action"][i] = f["action"]
    arr["joint_names"] = np.asarray(meta["joint_names"], dtype=str)
    arr["meta_json"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    return arr


def _write_npz_atomic(path: Path, arrays: dict):
    """임시 파일에 쓴 뒤 원자적으로 교체해 손상된 파일 생성을 방지."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    try:
        with open(tmp, "wb") as fp:
            np.savez(fp, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


class EpisodeRecorder:
    """50Hz 제어 루프를 막지 않고 메모리에 모았다가 종료·이탈 시 npz로 저장."""

    def __init__(self, ik, data_dir=DATA_DIR, half_shoulder=0.19):
        self.data_dir = Path(data_dir)
        self.half_shoulder = float(half_shoulder)
        self.joint_names = arm_joint_names(ik.model)
        self.static_meta = {
            "joint_names": self.joint_names,
            "unit": "rad",
            "target_hz": round(1.0 / DT, 3),
            "dt": float(DT),
            "robot_model_version": ai_sapiens_commit(),
            "scene_relpath": SCENE_RELPATH,
            "joint_limits": {
                name: [float(v) for v in ik.model.joint(name).range]
                for name in self.joint_names
            },
            "max_step_rad": float(MAX_STEP),
            "max_vel_rad_s": round(MAX_STEP / DT, 3),
            "ema": float(EMA),
            "workspace_limits": {s: LIMITS[s].tolist() for s in SIDES},
        }
        self._lock = threading.Lock()
        self.recording = False
        self.t0 = 0.0
        self.started_at = ""
        self.stamp = ""
        self.calibration = None
        self.frames = []
        self.last_saved = None
        self._save_threads = []

    def start(self, now, human):
        with self._lock:
            self.recording = True
            self.t0 = float(now)
            dt_now = datetime.now().astimezone()
            self.started_at = dt_now.isoformat()
            self.stamp = dt_now.strftime("%Y%m%d_%H%M%S")
            self.calibration = serialize_calibration(human, self.half_shoulder)
            self.frames = []
        print("● 녹화 시작 (오른손 A: 종료·저장, B: 취소)", flush=True)

    def record_step(self, now, snap, fresh, grips, targets, state_arm, action_arm):
        if not self.recording:
            return
        frame = {
            "t": float(now - self.t0),
            "state": np.asarray(state_arm, dtype=np.float32).copy(),
            "action": np.asarray(action_arm, dtype=np.float32).copy(),
        }
        for s in SIDES:
            pos = snap[s][0] if fresh[s] else None
            rot = snap[s][4] if (fresh[s] and len(snap[s]) > 4) else None
            frame[f"ctrl_{s}_pos"] = None if pos is None else np.asarray(pos, dtype=np.float32).copy()
            frame[f"ctrl_{s}_rot"] = None if rot is None else np.asarray(rot, dtype=np.float32).copy()
            frame[f"grip_{s}"] = bool(grips[s])
            frame[f"tracked_{s}"] = bool(fresh[s])
            raw_t = targets.get(s)
            if isinstance(raw_t, tuple) and len(raw_t) == 2:
                t_pos, t_rot = raw_t
            else:
                t_pos, t_rot = raw_t, None
            frame[f"target_{s}_pos"] = None if t_pos is None else np.asarray(t_pos, dtype=np.float32).copy()
            frame[f"target_{s}_rot"] = None if t_rot is None else np.asarray(t_rot, dtype=np.float32).copy()
        with self._lock:
            if self.recording:
                self.frames.append(frame)

    def _next_path(self, stamp):
        base = self.data_dir / f"episode_{stamp}.npz"
        if not base.exists():
            return base
        for idx in range(1, 1000):
            cand = self.data_dir / f"episode_{stamp}_{idx:02d}.npz"
            if not cand.exists():
                return cand
        raise RuntimeError(f"에피소드 파일 이름 충돌: {base}")

    def stop_and_save(self, sync=False):
        with self._lock:
            if not self.recording:
                return None
            self.recording = False
            frames = self.frames
            self.frames = []
            stamp = self.stamp
            started_at = self.started_at
            calibration = self.calibration
        if not frames:
            print("■ 녹화 종료: 저장할 프레임이 없습니다", flush=True)
            return None
        dur = float(frames[-1]["t"] - frames[0]["t"]) if len(frames) > 1 else 0.0
        actual_hz = round((len(frames) - 1) / dur, 2) if (len(frames) > 1 and dur > 1e-3) else self.static_meta["target_hz"]
        mean_dt = round(dur / (len(frames) - 1), 5) if (len(frames) > 1 and dur > 1e-3) else float(DT)
        meta = {
            **self.static_meta,
            "record_hz": actual_hz,
            "actual_dt_mean_s": mean_dt,
            "started_at": started_at,
            "num_steps": len(frames),
            "duration_s": round(dur, 3),
            "calibration": calibration,
        }
        out_path = self._next_path(stamp)
        self.last_saved = out_path

        def _do_save():
            arrays = _pack_episode(frames, meta)
            _write_npz_atomic(out_path, arrays)
            print(f"■ 녹화 저장: {out_path} ({len(frames)}프레임, {meta['duration_s']:.1f}초)", flush=True)

        if sync:
            _do_save()
        else:
            th = threading.Thread(target=_do_save, daemon=False)
            th.start()
            with self._lock:
                self._save_threads = [t for t in self._save_threads if t.is_alive()]
                self._save_threads.append(th)
        return out_path

    def wait_saves(self):
        with self._lock:
            threads = list(self._save_threads)
            self._save_threads.clear()
        for th in threads:
            th.join()

    def discard(self):
        with self._lock:
            if self.recording:
                n = len(self.frames)
                self.recording = False
                self.frames = []
                print(f"✕ 진행 중인 녹화를 버렸습니다 ({n}프레임 폐기)", flush=True)
                return "aborted"
        self.wait_saves()
        target = self.last_saved
        if target is not None and target.exists():
            target.unlink()
            self.last_saved = None
            print(f"✕ 방금 저장한 녹화를 삭제했습니다: {target}", flush=True)
            return "deleted"
        print("버릴 녹화가 없습니다", flush=True)
        return "none"

    def flush_on_exit(self):
        if self.recording:
            print("종료 감지: 진행 중인 녹화를 저장합니다...", flush=True)
            self.stop_and_save(sync=True)
        self.wait_saves()

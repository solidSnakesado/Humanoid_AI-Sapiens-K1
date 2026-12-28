"""저장된 K1 동작 에피소드(.npz)를 관절 이름 매핑으로 MuJoCo 뷰어에서 재생.
실행: python 04_replay_k1_sim.py [episode.npz] [--speed 1.0] [--loop] [--use-state]
자체 점검: python 04_replay_k1_sim.py --test"""
import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from k1_ik import ARM, DT, LIMITS, R_HAND_T, SIDES, ArmIK
from k1_recorder import DATA_DIR, EpisodeRecorder


def latest_episode(data_dir=DATA_DIR):
    files = sorted(Path(data_dir).glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"재생할 에피소드가 없습니다: {data_dir}/episode_*.npz")
    return files[-1]


def load_episode(path):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data["meta_json"]))
    return data, meta


def map_joint_indices(model, joint_names):
    """저장된 관절 이름 -> 현재 모델의 qpos 인덱스 매핑 (Isaac Sim 이식 시 동일 패턴 사용)."""
    indices = []
    for name in joint_names:
        j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
        if j_id < 0:
            raise KeyError(f"모델에 관절이 없습니다: {name}")
        indices.append(int(model.jnt_qposadr[j_id]))
    return np.asarray(indices, dtype=int)


def replay_offline(ik, ep_data, meta, key="action"):
    """GUI 없이 관절 이름 매핑으로 전 프레임을 MuJoCo에 적용해 손 궤적 반환."""
    qpos_idx = map_joint_indices(ik.model, meta["joint_names"])
    traj = np.asarray(ep_data[key], dtype=float)
    mj_data = mujoco.MjData(ik.model)
    mj_data.qpos[:] = ik.q_cmd
    hands = {s: np.empty((len(traj), 3), dtype=float) for s in SIDES}
    for i, row in enumerate(traj):
        mj_data.qpos[qpos_idx] = row
        mujoco.mj_forward(ik.model, mj_data)
        for s in SIDES:
            hands[s][i] = mj_data.site(f"{s}_hand_site").xpos
    return qpos_idx, hands


def replay_viewer(path, speed=1.0, loop=False, use_state=False):
    ep_data, meta = load_episode(path)
    key = "state" if use_state else "action"
    traj = np.asarray(ep_data[key], dtype=float)
    times = np.asarray(ep_data["t"], dtype=float)
    ik = ArmIK()
    qpos_idx = map_joint_indices(ik.model, meta["joint_names"])
    mj_data = mujoco.MjData(ik.model)
    mj_data.qpos[:] = ik.q_cmd

    print(
        f"재생 파일: {path}\n"
        f"  프레임: {len(traj)}, 길이: {meta.get('duration_s', 0.0):.2f}s, "
        f"주기: {meta.get('record_hz')}Hz, 단위: {meta.get('unit')}, "
        f"ai_sapiens: {meta.get('robot_model_version', 'unknown')[:10]}\n"
        f"  관절({len(qpos_idx)}개): {', '.join(meta['joint_names'])}",
        flush=True,
    )
    with mujoco.viewer.launch_passive(ik.model, mj_data) as viewer:
        while viewer.is_running():
            wall0 = time.monotonic()
            t0 = float(times[0]) if len(times) else 0.0
            for i in range(len(traj)):
                if not viewer.is_running():
                    break
                mj_data.qpos[qpos_idx] = traj[i]
                mujoco.mj_forward(ik.model, mj_data)  # 키네마틱 재생 전용 (토크 제어 없음)
                viewer.sync()
                if i + 1 < len(traj):
                    target_wall = wall0 + (float(times[i + 1]) - t0) / max(speed, 1e-3)
                    rem = target_wall - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)
            if not loop:
                break
            time.sleep(0.3)
    print("재생 종료", flush=True)


def test():
    """기록 -> 저장 -> 로드 -> 관절 이름 매핑 재생 일치 + A/B 버튼·종료 flush 검증."""
    sim_path = Path(__file__).parent / "03_quest3_k1_sim.py"
    spec = importlib.util.spec_from_file_location("quest3_sim", sim_path)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ik = ArmIK()
        teleop = sim.Teleop(ik, data_dir=tmp_dir)

        t_l, t_r = np.array([-0.79, 1.40, 0.0]), np.array([0.79, 1.40, 0.0])
        r_l, r_r = sim.R.T @ R_HAND_T["left"], sim.R.T @ R_HAND_T["right"]
        fwd_l, fwd_r = np.array([-0.19, 1.40, -0.60]), np.array([0.19, 1.40, -0.60])

        def feed(pos_l, pos_r, grip=False, trigger=False, a_btn=False, b_btn=False, n=1):
            qs = []
            for _ in range(n):
                now = time.monotonic()
                sim.latest["left"] = (pos_l, grip, now, trigger, r_l, False, False)
                sim.latest["right"] = (pos_r, grip, now, trigger, r_r, a_btn, b_btn)
                q, _ = teleop.step()
                qs.append(np.concatenate([q[ARM["left"]], q[ARM["right"]]]).copy())
            return qs

        # 1. T자 보정
        feed(t_l, t_r, trigger=True, n=2)
        feed(t_l, t_r, n=1)
        assert teleop.map.human is not None, "보정 실패"

        # 2. 오른손 A 눌림 에지로 녹화 시작 (누르고 있어도 중복 토글 안 됨)
        live_actions = []
        live_actions.extend(feed(t_l, t_r, grip=True, a_btn=True, n=5))
        assert teleop.recorder.recording, "A 버튼으로 녹화 시작 안 됨"
        live_actions.extend(feed(fwd_l, fwd_r, grip=True, a_btn=False, n=20))
        live_actions.extend(feed(t_l, t_r, grip=False, a_btn=False, n=5))
        # A 다시 눌러 종료·저장
        feed(t_l, t_r, a_btn=True, n=2)
        feed(t_l, t_r, a_btn=False, n=1)
        assert not teleop.recorder.recording, "A 버튼으로 녹화 종료 안 됨"
        teleop.recorder.wait_saves()

        ep_path = latest_episode(tmp_dir)
        ep_data, meta = load_episode(ep_path)
        n_frames = len(live_actions)
        assert ep_data["action"].shape == (n_frames, 10), ep_data["action"].shape
        assert ep_data["state"].shape == (n_frames, 10)
        assert np.allclose(ep_data["action"], np.asarray(live_actions, dtype=np.float32), atol=1e-6)
        assert np.allclose(ep_data["state"][1:], ep_data["action"][:-1], atol=1e-6), "state/action 연속성 불일치"
        assert ep_data["grip_left"][:25].all() and not ep_data["grip_left"][25:].any()
        assert ep_data["tracked_left"].all() and ep_data["tracked_right"].all()
        assert np.isfinite(ep_data["target_left_pos"][:25]).all()
        assert np.isnan(ep_data["target_left_pos"][25:]).all()
        assert meta["unit"] == "rad" and meta["target_hz"] == round(1.0 / DT, 3) and meta["record_hz"] > 0
        assert meta["calibration"] is not None and len(meta["joint_names"]) == 10
        assert meta["robot_model_version"] != ""

        # 3. 관절 이름 매핑 재생 일치 검증
        ik_replay = ArmIK()
        _, replay_hands = replay_offline(ik_replay, ep_data, meta, key="action")
        # 마지막 녹화 프레임과 현재 ik 손 위치 일치 확인
        for s in SIDES:
            assert np.allclose(replay_hands[s][-1], ik.hand_pos(s), atol=1e-5), f"{s} 재생 손 위치 불일치"
        print(f"기록-저장-재생 일치 확인: {ep_path.name} ({n_frames}프레임, 관절 {len(meta['joint_names'])}개)")

        # 4. 오른손 B 버튼: 방금 저장한 에피소드 삭제
        feed(t_l, t_r, b_btn=True, n=2)
        feed(t_l, t_r, b_btn=False, n=1)
        assert not ep_path.exists(), "B 버튼으로 방금 저장한 파일이 삭제되지 않음"

        # 5. 오른손 B 버튼: 진행 중인 녹화 취소 (파일 미생성)
        feed(t_l, t_r, a_btn=True, n=1)
        feed(t_l, t_r, grip=True, a_btn=False, n=5)
        assert teleop.recorder.recording
        feed(t_l, t_r, b_btn=True, n=1)
        feed(t_l, t_r, b_btn=False, n=1)
        assert not teleop.recorder.recording and list(tmp_dir.glob("episode_*.npz")) == []

        # 6. 종료(Ctrl+C / 창 닫기) flush_on_exit 로 진행 중 녹화 보존 확인
        feed(t_l, t_r, a_btn=True, n=1)
        feed(fwd_l, fwd_r, grip=True, a_btn=False, n=8)
        assert teleop.recorder.recording
        teleop.recorder.flush_on_exit()
        saved = list(tmp_dir.glob("episode_*.npz"))
        assert len(saved) == 1, "종료 시 진행 중 녹화가 저장되지 않음"
        flushed_data, _ = load_episode(saved[0])
        assert len(flushed_data["t"]) == 9, len(flushed_data["t"])
        print("B 삭제/취소 및 종료 flush 검증 통과")
    print("OK")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        parser = argparse.ArgumentParser(description="저장된 K1 동작(.npz) MuJoCo 재생")
        parser.add_argument("episode", nargs="?", default=None, help="재생할 .npz 경로 (생략 시 최신 파일)")
        parser.add_argument("--speed", type=float, default=1.0, help="재생 배속 (기본 1.0)")
        parser.add_argument("--loop", action="store_true", help="반복 재생")
        parser.add_argument("--use-state", action="store_true", help="action 대신 state 재생")
        args = parser.parse_args()
        ep = Path(args.episode) if args.episode else latest_episode()
        replay_viewer(ep, speed=args.speed, loop=args.loop, use_state=args.use_state)

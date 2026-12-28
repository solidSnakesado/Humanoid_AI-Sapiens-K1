from pathlib import Path
import time
import mujoco
import mujoco.viewer

SCENE_XML = Path.home() / "k1_teleop_ws/ai_sapiens/ai_sapiens_description/mujoco/k1_rev3/scene_gantry.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print(f"Loaded: {SCENE_XML}")
print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}, njnt={model.njnt}")
print("\n--- Joints ---")
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    print(f"[{i:2d}] {name:30s} qpos_adr={model.jnt_qposadr[i]:2d} dof_adr={model.jnt_dofadr[i]:2d} range={model.jnt_range[i].round(3)}")

print("\n--- Actuators ---")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(f"[{i:2d}] {name:30s} ctrlrange={model.actuator_ctrlrange[i].round(2)}")

for bname in ("left_wrist_roll_rubber_hand", "right_wrist_roll_rubber_hand"):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
    print(f"\nEE Body '{bname}': id={bid}, world_pos={data.xpos[bid].round(4)}")

print("\n뷰어를 실행합니다. 확인 후 창을 닫아 주세요.")
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)

import asyncio
from pathlib import Path
import numpy as np
from vuer import Vuer, VuerSession
from vuer.schemas import MotionControllers

CERTS = Path.home() / "k1_teleop_ws/certs"
app = Vuer(host="0.0.0.0", port=8012, cert=str(CERTS / "cert.pem"),
           key=str(CERTS / "key.pem"), queries=dict(grid=False))

latest = {"left": None, "right": None, "lg": False, "rg": False}

@app.add_handler("CONTROLLER_MOVE")
async def on_move(event, session):
    v = event.value or {}
    for side, grip in (("left", "lg"), ("right", "rg")):
        mat, state = v.get(side), v.get(side + "State")
        # 추적이 끊기면 vuer가 16칸 행렬 대신 ExtType(undefined)을 보냄 → None, grip 해제
        tracked = isinstance(mat, (list, np.ndarray)) and len(mat) == 16
        latest[side] = np.array(mat, dtype=float)[12:15].round(3).tolist() if tracked else None
        latest[grip] = tracked and isinstance(state, dict) and bool(state.get("squeeze"))

@app.spawn(start=True)
async def main(session: VuerSession):
    session.upsert(MotionControllers(stream=True, left=True, right=True, key="mc"), to="bgChildren")
    print("Quest 3 연결됨")
    while True:
        print(f"L {latest['left']} grip={latest['lg']} | R {latest['right']} grip={latest['rg']}")
        await asyncio.sleep(0.2)

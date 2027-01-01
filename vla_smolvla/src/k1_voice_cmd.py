#!/usr/bin/env python3
"""제어 PC 오프라인 한국어 음성 명령: 마이크 → Whisper(로컬 캐시) → /k1_bow/voice_cmd (std_msgs/String).
  확인 : .venv/bin/python src/k1_voice_cmd.py --dry-run
  실기 : .venv/bin/python src/k1_voice_cmd.py --robot-ip 192.168.10.80
  점검 : CUDA_VISIBLE_DEVICES="" .venv/bin/python src/k1_voice_cmd.py --self-check
명령어: 파란색(push blue), 빨간색(push red), 스캔(scan), 일어나·멈춰·정지(stand). "밀지 마" 같은 부정문은 구분하지 못한다."""
import argparse, ipaddress, json, logging, math, os, shlex, shutil, signal, subprocess, sys, tempfile, time, warnings, wave
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
# numpy·torch·transformers 는 함수 안에서 불러온다: --ros-pub 자식(/usr/bin/python3)은 rclpy·std_msgs 만 쓴다.
VOICE_TOPIC = "/k1_bow/voice_cmd"  # 작업 지시 Stage 3-D, real_k1_bow.py VOICE_TOPIC 과 같은 값 (RELIABLE, depth 10)
QOS_DEPTH = 10  # 작업 지시 Stage 3-D: rclpy 기본 RELIABLE 에 depth 10
ZENOH_PORT = 7447  # k1_intel_realsense_d436.md 4장 라우터 포트
MODEL_ID = "openai/whisper-small"  # 로컬 캐시 완료, 241.7M 파라미터, 개발 PC CPU 실측 ~400 ms
SAMPLE_RATE = 16000  # [Hz] WhisperProcessor 고정 입력 샘플레이트
CHUNK_MS = 50  # [ms] 작업 지시: VAD 판정 단위
CHUNK = SAMPLE_RATE * CHUNK_MS // 1000  # 800 샘플
CALIB_S = 0.6  # [s] 작업 지시: 시작 직후 주변 소음 측정 구간
SILENCE_END_S = 0.45  # [s] 작업 지시: 이만큼 조용하면 발화 끝
MIN_UTTER_S = 0.25  # [s] 작업 지시: 더 짧은 소리(클릭·충격음)는 버림
MAX_UTTER_S = 3.2  # [s] 작업 지시: 한 조각 최대 길이 (짧은 명령어 전용)
PRE_ROLL_S = 0.15  # [s] 구현 결정: 첫 음절이 잘리지 않게 임계값을 넘기 직전 3조각을 함께 보냄
RMS_FLOOR_MIN = 0.015  # 작업 지시: 아주 조용한 방에서의 최소 임계값 (full scale = 1.0)
RMS_MULT = 2.8  # 작업 지시: 소음 RMS 중앙값 대비 발화 임계 배율
MUTE_RMS = 1e-6  # 작업 지시: 캘리브레이션 최대 RMS 가 이보다 작으면 음소거로 판단
COOLDOWN_S = 3.0  # [s] 작업 지시: 같은 명령 재발행 차단 (stand 제외)
PROMPT_KO = "파란색, 빨간색, 스캔, 일어나"  # 안내 문구용 예시 명령어 (Whisper prompt_ids 로 넣으면 비음성 소음에서 '스캔'·'일어나' 환각을 유발해 디코더에는 넣지 않는다)
CLIP_WARN_RATIO, THR_MAX_WARN = 0.05, 0.80  # 캘리브레이션 클리핑 5% 초과 또는 임계값 0.80 이상이면 마이크 게인 과포화 경고 (Realtek ALC294 +60 dB 실측 반영)
MAX_NEW_TOKENS = 16  # 작업 지시: 짧은 명령어만 받아쓰기
DISCOVERY_S = 3.0  # [s] 구현 결정: 첫 발행 전에 구독자를 기다리는 한도 (VOLATILE 이라 발견 전 메시지는 사라짐)
FLUSH_S = 0.3  # [s] 구현 결정: 종료 직전 마지막 메시지 전송 여유
STOP_WORDS = ("일어나", "이러나", "직립", "그만", "멈춰", "스톱", "중지", "정지")  # 작업 지시: 안전 최우선 ("이러나"는 실음성 "일어나" 받아쓰기 사례)
BLUE_WORDS = ("파란", "파랑", "블루", "퍼런")  # 작업 지시
RED_WORDS = ("빨간", "빨강", "레드", "붉은")  # 작업 지시
SCAN_WORDS = ("스캔", "확인", "검색", "봐봐")  # 작업 지시
def parse_voice_command(text):
    """인식 문장 → "stand" | "push blue" | "push red" | "scan" | None."""
    s = "".join(c for c in text if c.isalnum())  # 공백·문장부호 제거
    has = lambda words: any(w in s for w in words)
    if has(STOP_WORDS): return "stand"
    if has(BLUE_WORDS) and has(RED_WORDS):
        print("[무시] 모호함(ambiguous): 파랑과 빨강이 한 발화에 같이 있습니다", flush=True)
        return None
    return "push blue" if has(BLUE_WORDS) else "push red" if has(RED_WORDS) else "scan" if has(SCAN_WORDS) else None
class CooldownFilter:
    def __init__(self, clock=time.monotonic): self.clock, self.last = clock, {}
    def allow(self, cmd):
        now = self.clock()
        if cmd != "stand" and now - self.last.get(cmd, -math.inf) < COOLDOWN_S: return False
        self.last[cmd] = now
        return True
class EnergyVad:
    """CHUNK 단위 float32 를 받아 발화가 끝나면 한 조각을 돌려준다. 처음 CALIB_S 는 소음 측정."""
    def __init__(self, threshold=None):
        chunks = lambda s: round(s * 1000 / CHUNK_MS)
        self.calib_n, self.end_n, self.min_n, self.max_n = map(chunks, (CALIB_S, SILENCE_END_S, MIN_UTTER_S, MAX_UTTER_S))
        self.fixed, self.thr, self.muted, self.calib, self.clip_pct = threshold, None, False, [], 0.0
        self.pre, self.seg, self.lead, self.quiet, self.clips = deque(maxlen=chunks(PRE_ROLL_S)), [], 0, 0, []
    def feed(self, chunk):
        import numpy as np
        c = chunk - float(chunk.mean())  # 하드웨어 마이크 DC 오프셋 제거
        rms = float(np.sqrt(np.mean(np.square(c))))
        if self.thr is None:
            self.calib.append(rms), self.clips.append(float((np.abs(chunk) > 0.95).mean()))
            if len(self.calib) >= self.calib_n:
                self.thr = self.fixed if self.fixed is not None else max(float(np.median(self.calib)) * RMS_MULT, RMS_FLOOR_MIN)
                self.muted, self.clip_pct = max(self.calib) < MUTE_RMS, float(np.mean(self.clips))
            return None
        loud = rms >= self.thr
        if not self.seg:
            if not loud: return self.pre.append(c)
            self.seg, self.lead = list(self.pre), len(self.pre)
            self.pre.clear()
        self.seg.append(c)
        self.quiet = 0 if loud else self.quiet + 1
        if self.quiet < self.end_n and len(self.seg) < self.max_n: return None
        seg, voiced = self.seg, len(self.seg) - self.lead - self.quiet
        self.seg, self.quiet = [], 0
        return np.concatenate(seg) if voiced >= self.min_n else None
class Recognizer:
    def __init__(self, model_id=MODEL_ID, device="cpu"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        load = lambda **kw: (WhisperProcessor.from_pretrained(model_id, **kw), WhisperForConditionalGeneration.from_pretrained(model_id, **kw))
        try:
            (self.processor, model), self.offline = load(local_files_only=True), True
        except OSError:
            print(f"[모델] 로컬 캐시에 없어 내려받습니다: {model_id}", flush=True)
            (self.processor, model), self.offline = load(), False
        self.torch, self.model = torch, model.to(self.device).eval()
    def __call__(self, audio):
        import numpy as np
        x = audio - float(np.mean(audio))
        peak = float(np.abs(x).max()) if len(x) else 0.0
        if 0.02 < peak < 0.8: x = x * (0.8 / peak)  # 낮은 게인 녹음 정규화 (클리핑 방지 + Whisper 감도 확보)
        inputs = self.processor(x, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(inputs.input_features, attention_mask=inputs.attention_mask, language="ko", task="transcribe", max_new_tokens=MAX_NEW_TOKENS)
        return self.processor.batch_decode(out, skip_special_tokens=True)[0].strip()
def handle(text, send, cooldown):
    cmd = parse_voice_command(text)
    print(f'[인식] "{text}" → {cmd or "명령 아님"}', flush=True)
    if cmd is None: return None
    if not cooldown.allow(cmd):
        print(f"[무시] {COOLDOWN_S:.0f} s 안의 같은 명령: {cmd}", flush=True)
    elif send:
        send(cmd)
        print(f"[발행] {cmd}", flush=True)
    else:
        print(f"[드라이런] 발행 안 함: {cmd}", flush=True)
    return cmd
def open_mic():
    for cmd in (["pw-record", "--format=s16", f"--rate={SAMPLE_RATE}", "--channels=1", "-"],
                ["arecord", "-q", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw", "-"]):
        if shutil.which(cmd[0]):
            print(f"[마이크] {cmd[0]} 로 녹음합니다", flush=True)
            return subprocess.Popen(cmd, stdout=subprocess.PIPE)
    sys.exit("[오류] pw-record 와 arecord 가 모두 없습니다")
def listen(recognize, send, threshold):
    import numpy as np
    vad, cooldown, ready = EnergyVad(threshold), CooldownFilter(), False
    mic = open_mic()
    try:
        for _ in range(round(300 / CHUNK_MS)): mic.stdout.read(CHUNK * 2)  # 0.3 s 마이크 오픈 과도 팝 버림
        while len(raw := mic.stdout.read(CHUNK * 2)) == CHUNK * 2:
            audio = vad.feed(np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0)
            if not ready and vad.thr is not None:
                ready = True
                if vad.muted:
                    print("[경고] 마이크 입력이 무음(0.0000)입니다. 음소거를 해제하세요: wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0", flush=True)
                elif vad.clip_pct > CLIP_WARN_RATIO or vad.thr >= THR_MAX_WARN:
                    print(f"[경고] 마이크 게인이 과포화(클리핑 {vad.clip_pct * 100:.0f}%, 임계값 {vad.thr:.3f})되어 인식이 불가합니다! "
                          "마이크 볼륨·부스트를 낮추세요: amixer -c 1 sset 'Mic Boost' 0 && wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.45", flush=True)
                print(f"[대기] 소음 RMS {np.median(vad.calib):.4f}, 클리핑 {vad.clip_pct * 100:.0f}%, 임계값 {vad.thr:.4f}. 말씀하세요: {PROMPT_KO} (Ctrl+C 종료)", flush=True)
            if audio is not None:
                print(f"[발화] {len(audio) / SAMPLE_RATE:.2f} s, peak={float(np.abs(audio).max()):.2f} → 인식 중...", flush=True)
                handle(recognize(audio), send, cooldown)
        sys.exit("[오류] 마이크 스트림이 끊겼습니다")
    finally:
        mic.kill()
        mic.wait()
def run_wav(path, recognize, send):
    import numpy as np
    with wave.open(str(path), "rb") as f:
        if f.getframerate() != SAMPLE_RATE or f.getsampwidth() != 2: sys.exit(f"[오류] 16 kHz 16-bit PCM WAV 만 지원합니다: {f.getframerate()} Hz, {8 * f.getsampwidth()} bit")
        data = np.frombuffer(f.readframes(f.getnframes()), "<i2")[::f.getnchannels()]  # 여러 채널이면 첫 채널
    if not len(data): sys.exit("[오류] 빈 WAV 파일입니다")
    return handle(recognize(data.astype(np.float32) / 32768.0), send, CooldownFilter())
class Publisher:
    """/usr/bin/python3 (ROS 2 Jazzy) 자식 프로세스에 명령을 한 줄씩 넘긴다."""
    def __init__(self, topic, robot_ip=None, env=None):
        cmd = ["/usr/bin/python3", str(Path(__file__).resolve()), "--ros-pub", "--topic", topic, *(["--robot-ip", robot_ip] if robot_ip else [])]
        # 새 세션: Ctrl+C 는 부모만 받고, 자식은 stdin EOF 로 정상 종료한다
        self.proc = subprocess.Popen(["bash", "-lc", "source /opt/ros/jazzy/setup.bash && exec " + shlex.join(cmd)],
                                     stdin=subprocess.PIPE, text=True, env=env, start_new_session=True)
    def check(self):
        if self.proc.poll() is not None: sys.exit(f"[오류] ROS 2 발행 프로세스가 종료됐습니다 (코드 {self.proc.returncode})")
    def send(self, cmd):
        self.check()
        self.proc.stdin.write(cmd + "\n"), self.proc.stdin.flush()
    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(DISCOVERY_S + 10.0)  # [s] ROS 초기화·전송 여유
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
def ros_pub(topic, robot_ip):
    if robot_ip:  # real_k1_dryrun.py 와 같은 Zenoh 클라이언트 설정
        os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"
        os.environ["ZENOH_CONFIG_OVERRIDE"] = f'mode="client";connect/endpoints=["tcp/{robot_ip}:{ZENOH_PORT}"]'
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node("k1_voice_cmd")
    pub = node.create_publisher(String, topic, QOS_DEPTH)
    end = time.monotonic() + DISCOVERY_S
    while not pub.get_subscription_count() and time.monotonic() < end: time.sleep(0.05)
    print(f"[ROS] {topic} 발행 준비, 구독자 {pub.get_subscription_count()}", file=sys.stderr, flush=True)
    for line in sys.stdin:
        if cmd := line.strip():
            if not pub.get_subscription_count():
                print("[경고] 구독자가 없습니다. K1 의 real_k1_bow.py 실행과 연결을 확인하세요", file=sys.stderr, flush=True)
            pub.publish(String(data=cmd))
    time.sleep(FLUSH_S)
    node.destroy_node(), rclpy.try_shutdown()
def parser_check():
    cases = {"파란색": "push blue", "빨간색": "push red", "파란 큐브 밀어": "push blue", "빨강 블록": "push red", " 블루. ": "push blue",
             "레드!": "push red", "스캔해": "scan", "확인해 줘": "scan", "스캔": "scan", "일어나": "stand", "일어 나.": "stand", "이러나": "stand", "그만": "stand",
             "파란색 멈춰": "stand", "빨간색 정지": "stand", "빨간색 파란색": None, "파란 거 말고 빨간 거": None,
             "그리고": None, "안녕하세요": None, "": None}
    for text, want in cases.items(): assert parse_voice_command(text) == want, (text, parse_voice_command(text), want)
    print(f"[점검 1] 키워드 파서 {len(cases)}건 통과")
def vad_check():
    import numpy as np
    rng = np.random.default_rng(0)
    noise = lambda s: rng.normal(0, 0.003, round(s * SAMPLE_RATE)).astype(np.float32)
    tone = lambda s: noise(s) + (0.2 * np.sin(2 * np.pi * 220 * np.arange(round(s * SAMPLE_RATE)) / SAMPLE_RATE)).astype(np.float32)
    def segments(*parts):
        vad, audio = EnergyVad(), np.concatenate(parts)
        found = [vad.feed(audio[i:i + CHUNK]) for i in range(0, len(audio) - CHUNK + 1, CHUNK)]
        return [x for x in found if x is not None], vad
    found, vad = segments(noise(1.0), tone(0.8), noise(1.0))
    assert len(found) == 1 and 0.8 <= len(found[0]) / SAMPLE_RATE <= 0.8 + PRE_ROLL_S + SILENCE_END_S + 0.1 and vad.thr == RMS_FLOOR_MIN and not vad.muted
    assert not segments(noise(3.0))[0] and not segments(noise(1.0), tone(0.1), noise(1.0))[0]
    assert segments(np.zeros(SAMPLE_RATE, np.float32))[1].muted
    now = [0.0]
    cool = CooldownFilter(lambda: now[0])
    assert cool.allow("push blue") and not cool.allow("push blue") and cool.allow("push red") and cool.allow("stand") and cool.allow("stand")
    now[0] = COOLDOWN_S - 0.01
    assert not cool.allow("push blue")
    now[0] = COOLDOWN_S
    assert cool.allow("push blue")
    print("[점검 2] VAD: 무음→발화→무음 1조각, 순수 무음·0.1 s 소리 0조각, 음소거 감지 / 쿨다운: push 3 s 차단, stand 즉시 통과")
def model_check(model_id, tmp):
    import numpy as np
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logging.getLogger("transformers").addHandler(handler)
    audio = (0.2 * np.sin(2 * np.pi * 220 * np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec = Recognizer(model_id, "cpu")
        start = time.perf_counter()
        text = rec(audio)
        ms = (time.perf_counter() - start) * 1000
    messages += [str(w.message) for w in caught]
    logging.getLogger("transformers").removeHandler(handler)
    assert rec.offline and ms < 2000 and PROMPT_KO not in text, (rec.offline, ms, text)
    assert not [m for m in messages if "attention mask" in m.lower() or "attention_mask" in m], messages
    with wave.open(str(tmp / "tone.wav"), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SAMPLE_RATE)
        f.writeframes((audio * 32767).astype("<i2").tobytes())
    run_wav(tmp / "tone.wav", rec, None)
    print(f"[점검 3] {model_id} 오프라인 로드, CPU 추론 {ms:.0f} ms, attention_mask 경고 없음, --wav 경로 확인")
def ros_check():
    env = dict(os.environ, ROS_DOMAIN_ID="77", RMW_IMPLEMENTATION="rmw_fastrtps_cpp", ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")  # 실물과 격리
    code = f"""import json, time, rclpy
from std_msgs.msg import String
rclpy.init(); node = rclpy.create_node("voice_check_sub"); got = []
node.create_subscription(String, "{VOICE_TOPIC}", lambda m: got.append(m.data), {QOS_DEPTH})
end = time.monotonic() + 20
while len(got) < 4 and time.monotonic() < end: rclpy.spin_once(node, timeout_sec=0.1)
print(json.dumps(got))"""
    sub = subprocess.Popen(["bash", "-lc", "source /opt/ros/jazzy/setup.bash && exec /usr/bin/python3 -c " + shlex.quote(code)],
                           stdout=subprocess.PIPE, text=True, env=env)
    sent = ["push blue", "push red", "scan", "stand"]
    pub = Publisher(VOICE_TOPIC, env=env)
    try:
        for cmd in sent: pub.send(cmd)
        pub.close()
        got = json.loads(sub.communicate(timeout=30)[0].strip().splitlines()[-1])
    finally:
        sub.kill()
    assert got == sent and pub.proc.returncode == 0, (got, pub.proc.returncode)
    print(f"[점검 4] 격리 ROS 2(도메인 77) /usr/bin/python3 발행 → 구독 {got}")
def e2e_check(tmp):
    import numpy as np
    import bow_rl as B
    import real_k1_bow as R
    from desk_push import env_scene
    B.V.mujoco.Renderer = lambda *a, **k: None  # EGL(GPU) 컨텍스트를 만들지 않는다
    kin, lines, say = R.Kin(*(R.find_official(k) for k in R.FILES)), [], R.say
    R.say = lambda text: (lines.append(str(text)), say(text))
    R.INTERLOCK, os.environ[R.ARM_ENV] = tmp / ".interlock", R.ARM_VALUE
    voice = lambda io, cmd: io.sensors.on_voice(NS(data=cmd))
    seen = lambda text: any(text in line for line in lines)
    def run(io, args):
        lines.clear()
        return R.run(args, kin, R.Controller(args.weights, kin), lambda: io)
    for stop in (False, True):  # 파란 큐브를 왼팔 쪽에 둔다
        (env := B.V.K1VLAEnv("push")).reset(0.71, False, np.random.default_rng(3))
        args = R.parse_args(["--mode", "real", "--confirm-sling-estop", "--auto-desk", "--log-dir", str(tmp / f"e2e{int(stop)}")])
        marks = {}
        def inject(io, t, stop=stop, marks=marks):
            def once(key, cond, action=lambda: None):
                if key not in marks and cond: marks[key] = t; action()
            once("early", t >= 0.5, lambda: voice(io, "push blue"))  # HANDOVER 중 → 무시돼야 한다
            once("desk", seen("→ HOLD_DESK"))
            once("push", t >= marks.get("desk", math.inf) + 6.0, lambda: voice(io, "push blue"))  # [s] 숙임 수렴 대기
            once("stop", stop and t >= marks.get("push", math.inf) + 3.0, lambda: voice(io, "stand"))  # [s] 밀기 도중
            once("done", seen("직립 복귀, RL 균형 유지" if stop else "팔 ready 복귀 완료"))
            once("end", t >= marks.get("done", math.inf) + 2.0 or t >= 90.0, lambda: signal.raise_signal(signal.SIGINT))  # [s] 2 s 안정 확인, 90 s 상한
        R.arm_interlock()
        io = R.FakeIO(kin, inject, env=env, desk=env_scene, log_dir=args.log_dir)
        result = run(io, args)
        rows = [json.loads(line) for line in Path(result.log).read_text().splitlines()]
        arm = float(np.abs(np.array(rows[-1]["q"])[kin.arm] - kin.ready[kin.arm]).max())
        assert seen("[음성] 무시(HANDOVER): push blue") and "done" in marks and env.reason is None and result.why is None, (marks, env.reason, result)
        assert "red" not in env.robot_touched and arm < 0.05 and not rows[-1].get("push"), (env.robot_touched, arm)
        assert all(r["phase"] == "HOLD_DESK" for r in rows if r.get("push")) and any(r.get("push") == "PUSH_MOVE" for r in rows)
        if stop:
            assert seen("[밀기] 중단") and result.phase == "HOLD_STAND" and abs(rows[-1]["bow_cmd"]) < 1e-9, result
            print(f"[점검 5-2] 밀기 중 음성 stand: 팔 회수(오차 {arm:.3f} rad) → HOLD_STAND 0° 직립, 낙상·타색 접촉 0")
        else:
            assert env.in_goal("blue") and result.phase == "HOLD_DESK", (env.d.body("blue_block").xpos, result)
            print(f"[점검 5-1] HANDOVER 중 음성 무시, HOLD_DESK 에서 음성 push blue → 파란 큐브 초록 구역 안착, 낙상·타색 접촉 0, 팔 오차 {arm:.3f} rad")
    for stale in (False, True):
        args = R.parse_args(["--duration", "1", "--log-dir", str(tmp / "dry")])
        io = R.FakeIO(kin, log_dir=args.log_dir)
        voice(io, "push red")
        if stale:
            io.sensors.voice = (-R.VOICE_FRESH_S - 1.0, "push red")
        run(io, args)
        assert not io.sent and io.n == 0 and seen("[드라이런][음성 수신] push red") != stale and io.sensors.voice is None
    voice(io, "35")
    assert io.sensors.voice is None  # 허용 목록 밖
    R.apply_input("push blue", NS(desk=None), 3.0, None)  # --auto-desk 없이 와도 예외 없이 거부
    assert seen("[거부]") and R.VOICE_TOPIC == VOICE_TOPIC
    R.say = say
    print("[점검 5-3] 드라이런 음성: 로그만 남기고 명령 발행 0, 오래된 음성 폐기, 허용 목록 밖 무시")
def self_check(model_id):
    parser_check(), vad_check()
    with tempfile.TemporaryDirectory() as name:
        model_check(model_id, Path(name)), ros_check(), e2e_check(Path(name))
    print("[점검] 모두 통과")
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False)
    ap.add_argument("-h", "--help", action="help", help="도움말을 보여주고 종료")
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--dry-run", action="store_true", help="마이크·인식·파싱만 확인 (ROS 2 발행 안 함)")
    target.add_argument("--local-ros", action="store_true", help="이 PC 의 ROS 2 도메인으로 발행")
    target.add_argument("--robot-ip", type=lambda s: str(ipaddress.ip_address(s)), help="실물 K1 Zenoh 라우터 IP 로 발행")
    ap.add_argument("--wav", type=Path, help="16 kHz PCM WAV 1회 인식 후 종료 (발행은 --local-ros/--robot-ip 를 줄 때만)")
    ap.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu", help="추론 장치 (기본 cpu)")
    ap.add_argument("--threshold", type=float, help="발화 RMS 임계값 고정 (기본: 소음 측정으로 자동)")
    ap.add_argument("--model", default=MODEL_ID, help=f"Whisper 모델 (기본 {MODEL_ID})")
    ap.add_argument("--self-check", action="store_true", help="CPU 오프라인 점검 (실물 접속 없음)")
    ap.add_argument("--ros-pub", action="store_true", help="(내부용) stdin 의 명령을 발행하는 자식 모드, /usr/bin/python3 전용")
    ap.add_argument("--topic", default=VOICE_TOPIC, help=f"발행 토픽 (기본 {VOICE_TOPIC})")
    args = ap.parse_args(argv)
    if args.ros_pub: return ros_pub(args.topic, args.robot_ip)
    if args.self_check: return self_check(args.model)
    publish = args.local_ros or args.robot_ip
    if not (publish or args.dry_run or args.wav): ap.error("--dry-run, --local-ros, --robot-ip 중 하나를 지정하세요")
    publisher = Publisher(args.topic, args.robot_ip) if publish else None
    try:
        print(f"[모델] {args.model} 불러오는 중 ({args.device})", flush=True)
        recognize = Recognizer(args.model, args.device)
        if publisher: publisher.check()
        send = publisher.send if publisher else None
        run_wav(args.wav, recognize, send) if args.wav else listen(recognize, send, args.threshold)
    except KeyboardInterrupt:
        print("\n[종료] 음성 명령을 마칩니다")
    finally:
        if publisher: publisher.close()
if __name__ == "__main__":
    main()

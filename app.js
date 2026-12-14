import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Nhãn Trái/Phải có thể bị ngược do camera trước. Nếu thấy sai, đổi true thành false.
const SWAP_HANDEDNESS = true;

// ===== CÁC NGƯỠNG CỬ CHỈ (chỉnh ở đây nếu nhận diện chưa chuẩn) =====
const GESTURE = {
  FINGER_RATIO: 1.12,   // ngón duỗi nếu đầu ngón xa cổ tay hơn khớp giữa x số này. Tăng = khó "duỗi" hơn
  THUMB_RATIO: 0.8,     // ngón cái duỗi nếu đầu ngón cái cách gốc ngón trỏ > số này x cỡ lòng bàn tay
  REQUIRE_THUMB: true,  // true = cần đủ 5 ngón. Nếu trái tim khó hiện, đổi thành false
  OPEN_FRAMES: 5,       // số khung hình giữ tay mở trước khi hiện tim
  FIST_FRAMES: 4,       // số khung hình giữ nắm tay trước khi tim vỡ
  LOST_FRAMES: 20       // mất tay quá số khung này thì tim biến mất
};

const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const messageEl = document.getElementById("message");
const handEl = document.getElementById("hand");
const gestureEl = document.getElementById("gesture");
const panel = document.getElementById("panel");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const resetBtn = document.getElementById("resetBtn");

let stream = null;
let handLandmarker = null;
let modelError = false;
let running = false;
let rafId = null;
let lastVideoTime = -1;

let state = "idle"; // idle | heart | broken
let openCount = 0, fistCount = 0, lostCount = 0;
let currentLandmarks = null;
let heart = null;
let particles = [];
let lastRender = performance.now();

function setStatus(kind, text) {
  statusEl.className = "badge " + kind;
  statusEl.textContent = text;
}
function setMessage(text) { messageEl.textContent = text; }
function stateMessage() {
  if (state === "heart") setMessage("Nắm tay lại để làm vỡ trái tim.");
  else if (state === "broken") setMessage("Trái tim đã vỡ! Giơ 5 ngón tay để tạo lại.");
  else setMessage("Giơ 5 ngón tay để tạo trái tim.");
}

/* ---------- Tải mô hình AI ---------- */
async function loadModel() {
  setStatus("loading", "Đang tải mô hình AI...");
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    const makeOptions = (delegate) => ({
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: "VIDEO",
      numHands: 1
    });
    try {
      handLandmarker = await HandLandmarker.createFromOptions(fileset, makeOptions("GPU"));
    } catch (gpuErr) {
      console.warn("GPU lỗi, chuyển sang CPU:", gpuErr);
      handLandmarker = await HandLandmarker.createFromOptions(fileset, makeOptions("CPU"));
    }
    if (stream) beginDetection();
    else setStatus("waiting", "Mô hình AI đã sẵn sàng");
  } catch (err) {
    console.error(err);
    modelError = true;
    setStatus("error", "Lỗi camera hoặc mô hình");
    setMessage("Không tải được mô hình AI. Kiểm tra mạng rồi tải lại trang. Camera vẫn có thể bật bình thường.");
  }
}

/* ---------- Camera ---------- */
async function startCamera() {
  if (!window.isSecureContext) {
    setStatus("error", "Lỗi camera hoặc mô hình");
    setMessage("Trang cần chạy qua HTTPS để dùng camera.");
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("error", "Lỗi camera hoặc mô hình");
    setMessage("Trình duyệt này không hỗ trợ camera. Hãy mở bằng Safari.");
    return;
  }
  try {
    setMessage("Đang xin quyền camera...");
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    startBtn.hidden = true;
    stopBtn.hidden = false;
    stateMessage();
    if (handLandmarker) beginDetection();
    else if (!modelError) setStatus("loading", "Đang tải mô hình AI...");
  } catch (err) {
    setStatus("error", "Lỗi camera hoặc mô hình");
    if (err.name === "NotAllowedError") {
      setMessage("Bạn đã từ chối quyền camera. Vào Cài đặt > Apps > Safari > Camera, chọn Hỏi hoặc Cho phép, rồi tải lại trang.");
    } else if (err.name === "NotFoundError") {
      setMessage("Không tìm thấy camera.");
    } else if (err.name === "NotReadableError") {
      setMessage("Camera đang được ứng dụng khác sử dụng.");
    } else {
      setMessage("Lỗi camera: " + err.name);
    }
  }
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  heart = null;
  particles = [];
  currentLandmarks = null;
  state = "idle";
  openCount = fistCount = lostCount = 0;
  handEl.textContent = "Tay: --";
  gestureEl.textContent = "Cử chỉ: --";
  startBtn.hidden = false;
  stopBtn.hidden = true;
  setMessage("Đã tắt camera.");
  if (modelError) setStatus("error", "Lỗi camera hoặc mô hình");
  else if (handLandmarker) setStatus("waiting", "Mô hình AI đã sẵn sàng");
}

/* ---------- Hình trái tim ---------- */
const HEART_PTS = [];
for (let t = 0; t < Math.PI * 2; t += 0.1) {
  const x = 16 * Math.pow(Math.sin(t), 3);
  const y = 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t);
  HEART_PTS.push({ x: x / 16, y: -y / 16 - 0.155 });
}
function inHeart(nx, ny) {
  let inside = false;
  for (let i = 0, j = HEART_PTS.length - 1; i < HEART_PTS.length; j = i++) {
    const a = HEART_PTS[i], b = HEART_PTS[j];
    if ((a.y > ny) !== (b.y > ny) && nx < (b.x - a.x) * (ny - a.y) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}
function heartPath(cx, cy, r) {
  ctx.beginPath();
  HEART_PTS.forEach((p, i) => {
    const x = cx + p.x * r, y = cy + p.y * r;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.closePath();
}
function easeOutBack(t) {
  const c1 = 1.70158, c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

/* ---------- Phân tích cử chỉ ---------- */
function toPx(lm) { return { x: lm.x * canvas.width, y: lm.y * canvas.height }; }
function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

function analyzeHand(landmarks) {
  const p = landmarks.map(toPx);
  const palmSize = dist(p[0], p[9]) || 1;
  const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
  let count = 0;
  for (const [tip, pip] of pairs) {
    if (dist(p[0], p[tip]) > dist(p[0], p[pip]) * GESTURE.FINGER_RATIO) count++;
  }
  const thumbOut = dist(p[4], p[5]) > palmSize * GESTURE.THUMB_RATIO;
  let gesture = "other";
  if (count === 4 && (thumbOut || !GESTURE.REQUIRE_THUMB)) gesture = "open";
  else if (count <= 1) gesture = "fist";
  const ids = [0, 5, 9, 13, 17];
  const center = {
    x: ids.reduce((s, i) => s + p[i].x, 0) / ids.length,
    y: ids.reduce((s, i) => s + p[i].y, 0) / ids.length
  };
  return { gesture, count, thumbOut, center, palmSize };
}

/* ---------- Trạng thái: tim, vỡ, nội dung ---------- */
function showPanel() {
  panel.classList.add("show");
  panel.setAttribute("aria-hidden", "false");
  setTimeout(() => panel.scrollIntoView({ behavior: "smooth", block: "nearest" }), 400);
}
function hidePanel() {
  panel.classList.remove("show");
  panel.setAttribute("aria-hidden", "true");
}

function startHeart(info, now) {
  hidePanel();
  state = "heart";
  particles = [];
  const r = info.palmSize * 1.2;
  heart = { x: info.center.x, y: info.center.y, r, tx: info.center.x, ty: info.center.y, tr: r, born: now, fadeStart: 0 };
  stateMessage();
}

function breakHeart() {
  if (!heart) return;
  const { x, y, r } = heart;
  const colors = ["#ff2d55", "#ff6b81", "#e63950", "#ff9aa9", "#c2183a"];
  for (let i = 0; i < 80; i++) {
    let nx = 0, ny = 0, tries = 0;
    do {
      nx = Math.random() * 2 - 1;
      ny = Math.random() * 2 - 1;
      tries++;
    } while (!inHeart(nx, ny) && tries < 50);
    const angle = Math.atan2(ny, nx);
    const speed = r * (1.2 + Math.random() * 2.5);
    particles.push({
      x: x + nx * r,
      y: y + ny * r,
      vx: Math.cos(angle) * speed + (Math.random() - 0.5) * r,
      vy: Math.sin(angle) * speed - r * Math.random() * 1.2,
      rot: Math.random() * 6.28,
      vr: (Math.random() - 0.5) * 12,
      size: r * (0.08 + Math.random() * 0.14),
      life: 1.3 + Math.random() * 0.8,
      age: 0,
      color: colors[Math.floor(Math.random() * colors.length)]
    });
  }
  heart = null;
  state = "broken";
  showPanel();
  stateMessage();
}

function resetAll() {
  hidePanel();
  heart = null;
  particles = [];
  state = "idle";
  openCount = fistCount = 0;
  stateMessage();
}

/* ---------- Vòng lặp ---------- */
function beginDetection() {
  if (running) return;
  running = true;
  lastVideoTime = -1;
  lastRender = performance.now();
  setStatus("waiting", "Đang chờ bàn tay");
  stateMessage();
  rafId = requestAnimationFrame(loop);
}

function loop(now) {
  if (!running) return;
  if (video.readyState >= 2 && video.videoWidth > 0) {
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      try {
        handleResult(handLandmarker.detectForVideo(video, performance.now()), now);
      } catch (err) {
        console.error(err);
        running = false;
        setStatus("error", "Lỗi camera hoặc mô hình");
        setMessage("Lỗi khi nhận diện bàn tay. Hãy tải lại trang.");
        return;
      }
    }
    render(now);
  }
  rafId = requestAnimationFrame(loop);
}

function handleResult(result, now) {
  if (!result.landmarks || result.landmarks.length === 0) {
    currentLandmarks = null;
    openCount = fistCount = 0;
    lostCount++;
    handEl.textContent = "Tay: --";
    gestureEl.textContent = "Cử chỉ: --";
    setStatus("waiting", "Đang chờ bàn tay");
    if (state === "heart" && lostCount > GESTURE.LOST_FRAMES) {
      state = "idle";
      if (heart) heart.fadeStart = now;
      stateMessage();
    }
    return;
  }

  lostCount = 0;
  currentLandmarks = result.landmarks[0];
  const info = analyzeHand(currentLandmarks);

  let label = result.handedness?.[0]?.[0]?.categoryName || "";
  if (SWAP_HANDEDNESS) label = label === "Left" ? "Right" : label === "Right" ? "Left" : label;
  handEl.textContent = "Tay: " + (label === "Left" ? "Trái (Left)" : label === "Right" ? "Phải (Right)" : "--");
  setStatus("detected", "Đã phát hiện bàn tay");

  const name = info.gesture === "open" ? "Bàn tay mở" : info.gesture === "fist" ? "Nắm tay" : "Khác";
  gestureEl.textContent = `Cử chỉ: ${name} | ngón duỗi: ${info.count}/4 | ngón cái: ${info.thumbOut ? "duỗi" : "gập"}`;

  openCount = info.gesture === "open" ? openCount + 1 : 0;
  fistCount = info.gesture === "fist" ? fistCount + 1 : 0;

  if (heart && state === "heart" && info.gesture !== "fist") {
    heart.tx = info.center.x;
    heart.ty = info.center.y;
    heart.tr = info.palmSize * 1.2;
  }

  if (state !== "heart" && openCount >= GESTURE.OPEN_FRAMES) startHeart(info, now);
  else if (state === "heart" && fistCount >= GESTURE.FIST_FRAMES) breakHeart();
}

/* ---------- Vẽ ---------- */
function render(now) {
  const dt = Math.min((now - lastRender) / 1000, 0.05);
  lastRender = now;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (heart) {
    heart.x += (heart.tx - heart.x) * 0.3;
    heart.y += (heart.ty - heart.y) * 0.3;
    heart.r += (heart.tr - heart.r) * 0.3;

    const t = Math.min((now - heart.born) / 450, 1);
    let scale = easeOutBack(t);
    if (t >= 1) scale *= 1 + 0.05 * Math.sin(now / 180);

    let alpha = 0.9;
    if (heart.fadeStart) {
      const f = (now - heart.fadeStart) / 400;
      alpha *= Math.max(0, 1 - f);
      if (f >= 1) heart = null;
    }
    if (heart) {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.shadowColor = "#ff2d55";
      ctx.shadowBlur = heart.r * 0.4;
      ctx.fillStyle = "#ff2d55";
      heartPath(heart.x, heart.y, heart.r * scale);
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.lineWidth = Math.max(2, heart.r * 0.04);
      ctx.strokeStyle = "#ffc2cc";
      ctx.stroke();
      ctx.restore();
    }
  }

  if (currentLandmarks) {
    const utils = new DrawingUtils(ctx);
    utils.drawConnectors(currentLandmarks, HandLandmarker.HAND_CONNECTIONS, { color: "#00e676", lineWidth: 4 });
    utils.drawLandmarks(currentLandmarks, { color: "#ff1744", lineWidth: 2, radius: 4 });
  }

  if (particles.length) {
    particles = particles.filter(p => p.age < p.life);
    for (const p of particles) {
      p.age += dt;
      p.vy += p.size * 60 * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.rot += p.vr * dt;
      ctx.save();
      ctx.globalAlpha = Math.max(0, 1 - p.age / p.life);
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.moveTo(0, -p.size);
      ctx.lineTo(p.size, p.size);
      ctx.lineTo(-p.size, p.size * 0.6);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
resetBtn.addEventListener("click", resetAll);
loadModel();

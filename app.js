import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

/* =====================================================================
   SIGNAL Heart Test - toàn bộ code JavaScript nằm trong file này.
   Các phần: 1) Cấu hình  2) Công cụ nhỏ  3) Nhận diện cử chỉ
             4) Hiệu ứng: tim, cầu năng lượng, chữ, lửa, chữ "tim đi"
             5) Camera + AI + vòng lặp chính
   ===================================================================== */

/* ===================== 1) CẤU HÌNH ===================== */
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Nhãn Trái/Phải có thể bị ngược do camera trước. Nếu thấy sai, đổi true thành false.
const SWAP_HANDEDNESS = true;

// Chữ hiện khi giơ 2 ngón (chữ V)
const WRITE_TEXT = "vinh chất vl mấy con gà thì biết cái gì!";

// Các ngưỡng nhận diện cử chỉ (chỉnh ở đây nếu nhận diện chưa chuẩn)
const GESTURE = {
  FINGER_RATIO: 1.12, // ngón duỗi nếu đầu ngón xa cổ tay hơn khớp giữa x số này (tăng = khó duỗi hơn)
  THUMB_RATIO: 0.7,   // ngón cái duỗi nếu đầu ngón cái cách gốc ngón trỏ > số này x cỡ lòng bàn tay
  HOLD_FRAMES: 5,     // số khung hình giữ cử chỉ trước khi tính (khoảng 0,15 giây)
  OTHER_FRAMES: 12,   // cử chỉ "khác" phải giữ lâu hơn mới làm hiệu ứng tắt
  LOST_FRAMES: 20     // mất tay quá số khung này thì coi như đã bỏ tay xuống
};

const GESTURE_LABELS = {
  none: "--", fist: "nắm tay", one: "1 ngón", two: "2 ngón",
  three: "3 ngón", four: "4 ngón", five: "5 ngón", other: "khác"
};

/* ===================== 2) CÔNG CỤ NHỎ ===================== */
const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const messageEl = document.getElementById("message");
const handEl = document.getElementById("hand");
const gestureEl = document.getElementById("gesture");
const panel = document.getElementById("panel");
const bannerEl = document.getElementById("banner");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const resetBtn = document.getElementById("resetBtn");

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const rand = (a, b) => a + Math.random() * (b - a);
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
const easeInOut = (t) => t * t * (3 - 2 * t);
function easeOutBack(t) {
  const c1 = 1.70158, c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

// Tạo sẵn một "đốm sáng" mờ để vẽ nhanh hơn trên iPhone
function makeGlowSprite(size, stops) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  stops.forEach(([o, col]) => grad.addColorStop(o, col));
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  return c;
}
function drawSprite(sprite, x, y, radius, alpha) {
  if (radius <= 0) return;
  ctx.globalAlpha = clamp(alpha, 0, 1);
  ctx.drawImage(sprite, x - radius, y - radius, radius * 2, radius * 2);
}
// Canvas đang bị lật gương bằng CSS, nên chữ phải lật ngược lại để đọc được
function drawUnmirrored(fn) {
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  fn();
  ctx.restore();
}

/* ===================== 3) NHẬN DIỆN CỬ CHỈ ===================== */
function analyzeHand(landmarks) {
  const p = landmarks.map((l) => ({ x: l.x * canvas.width, y: l.y * canvas.height }));
  const palmSize = dist(p[0], p[9]) || 1;
  const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
  let count = 0;
  for (const [tip, pip] of pairs) {
    if (dist(p[0], p[tip]) > dist(p[0], p[pip]) * GESTURE.FINGER_RATIO) count++;
  }
  const thumbOut = dist(p[4], p[5]) > palmSize * GESTURE.THUMB_RATIO;

  let name = "other";
  if (count === 0) name = "fist";
  else if (count === 1) name = "one";
  else if (count === 2) name = "two";
  else if (count === 3) name = "three";
  else if (count === 4) name = thumbOut ? "five" : "four";

  const ids = [0, 5, 9, 13, 17];
  const center = {
    x: ids.reduce((s, i) => s + p[i].x, 0) / ids.length,
    y: ids.reduce((s, i) => s + p[i].y, 0) / ids.length
  };
  let dx = p[8].x - p[5].x, dy = p[8].y - p[5].y;
  const len = Math.hypot(dx, dy) || 1;
  dx /= len; dy /= len;

  return {
    name, count, thumbOut, center, palmSize,
    tip: p[8],                                   // đầu ngón trỏ
    dir: { x: dx, y: dy },                       // hướng ngón trỏ
    tips: [p[4], p[8], p[12], p[16], p[20]]      // 5 đầu ngón tay
  };
}

// Giữ cử chỉ ổn định vài khung hình để tránh nhấp nháy
function createGestureTracker() {
  let stable = "none", candidate = "none", candCount = 0, lost = 0;
  return {
    update(name) {
      const prev = stable;
      if (name === null) {
        lost++;
        candidate = "none";
        candCount = 0;
        if (lost > GESTURE.LOST_FRAMES) stable = "none";
      } else {
        lost = 0;
        if (name === candidate) candCount++;
        else { candidate = name; candCount = 1; }
        const need = name === "other" ? GESTURE.OTHER_FRAMES : GESTURE.HOLD_FRAMES;
        if (candCount >= need) stable = name;
      }
      return { stable, prev, changed: stable !== prev };
    },
    reset() { stable = "none"; candidate = "none"; candCount = 0; lost = 0; },
    get stable() { return stable; }
  };
}

/* ===================== 4a) HIỆU ỨNG: TRÁI TIM (5 ngón) ===================== */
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

function createHeart(onBreak) {
  let heart = null;
  let particles = [];

  function path(cx, cy, r) {
    ctx.beginPath();
    HEART_PTS.forEach((p, i) => {
      const x = cx + p.x * r, y = cy + p.y * r;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
  }

  return {
    get isActive() { return !!heart && !heart.fadeStart; },

    start(info, now) {
      if (!info || (heart && !heart.fadeStart)) return;
      const r = info.palmSize * 1.2;
      heart = { x: info.center.x, y: info.center.y, r, tx: info.center.x, ty: info.center.y, tr: r, born: now, fadeStart: 0 };
      particles = [];
    },

    setHand(info) {
      if (heart && !heart.fadeStart && info && info.name !== "fist") {
        heart.tx = info.center.x;
        heart.ty = info.center.y;
        heart.tr = info.palmSize * 1.2;
      }
    },

    breakApart() {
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
          x: x + nx * r, y: y + ny * r,
          vx: Math.cos(angle) * speed + (Math.random() - 0.5) * r,
          vy: Math.sin(angle) * speed - r * Math.random() * 1.2,
          rot: Math.random() * 6.28, vr: (Math.random() - 0.5) * 12,
          size: r * (0.08 + Math.random() * 0.14),
          life: 1.3 + Math.random() * 0.8, age: 0,
          color: colors[Math.floor(Math.random() * colors.length)]
        });
      }
      heart = null;
      onBreak();
    },

    fade(now) { if (heart && !heart.fadeStart) heart.fadeStart = now; },
    reset() { heart = null; particles = []; },

    drawBody(now) {
      if (!heart) return;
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
        if (f >= 1) { heart = null; return; }
      }
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.shadowColor = "#ff2d55";
      ctx.shadowBlur = heart.r * 0.4;
      ctx.fillStyle = "#ff2d55";
      path(heart.x, heart.y, heart.r * scale);
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.lineWidth = Math.max(2, heart.r * 0.04);
      ctx.strokeStyle = "#ffc2cc";
      ctx.stroke();
      ctx.restore();
    },

    drawParticles(now, dt) {
      if (!particles.length) return;
      particles = particles.filter((p) => p.age < p.life);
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
  };
}

/* ===================== 4b) HIỆU ỨNG: CẦU NĂNG LƯỢNG (1 ngón) ===================== */
function createOrb() {
  const GROW_TIME = 2.2;     // giây để cầu to lên
  const EXPLODE_TIME = 1.3;
  const REST_TIME = 0.7;     // nghỉ rồi tụ cầu mới nếu vẫn giơ 1 ngón
  const FADE_TIME = 0.25;
  const SIZE_FACTOR = 0.8;   // cỡ cầu cuối cùng = cỡ lòng bàn tay x số này

  const blue = makeGlowSprite(128, [
    [0, "rgba(255,255,255,1)"], [0.2, "rgba(160,230,255,0.9)"],
    [0.5, "rgba(60,120,255,0.45)"], [1, "rgba(40,0,160,0)"]
  ]);
  const white = makeGlowSprite(64, [
    [0, "rgba(255,255,255,1)"], [0.4, "rgba(255,255,255,0.7)"], [1, "rgba(255,255,255,0)"]
  ]);

  let active = false, phase = "off", phaseStart = 0, hand = null;
  let x = 0, y = 0, unit = 80, r = 0, fadeFrom = 0;
  let charge = [], sparks = [], boom = null, chargeAcc = 0;

  function follow(rad, snap) {
    if (!hand) return;
    const tx = hand.tip.x + hand.dir.x * (rad * 1.1 + unit * 0.12);
    const ty = hand.tip.y + hand.dir.y * (rad * 1.1 + unit * 0.12);
    const k = snap ? 1 : 0.4;
    x += (tx - x) * k;
    y += (ty - y) * k;
  }
  function startGrow(now) {
    phase = "grow"; phaseStart = now; charge = []; chargeAcc = 0;
    r = unit * 0.1;
    follow(r, true);
  }
  function startFade(now) {
    phase = "fade"; phaseStart = now; fadeFrom = r; charge = [];
  }
  function explode(now) {
    phase = "explode"; phaseStart = now; charge = [];
    boom = { x, y, r, start: now };
    for (let i = 0; i < 100; i++) {
      const a = Math.random() * 6.283;
      const sp = unit * rand(1.5, 5.5);
      sparks.push({
        x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp,
        age: 0, life: rand(0.6, 1.2),
        color: ["#ffffff", "#9fe8ff", "#6aa8ff", "#c9a3ff"][Math.floor(Math.random() * 4)]
      });
    }
  }

  function drawBody(now, p) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const pulse = 1 + 0.06 * Math.sin(now / 55);
    drawSprite(blue, x, y, r * 3.0 * pulse, 0.55 + 0.35 * p);
    drawSprite(blue, x, y, r * 1.7 * pulse, 0.9);
    drawSprite(white, x, y, r * 0.9, 1);

    // tia điện xoay quanh cầu
    ctx.globalAlpha = 0.9;
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(190,235,255,0.9)";
    ctx.lineWidth = Math.max(1.5, r * 0.05);
    const n = 4 + Math.floor(p * 4);
    for (let i = 0; i < n; i++) {
      const a = (now / 400) * (i % 2 ? 1 : -1) + (i * 6.283) / n;
      ctx.beginPath();
      ctx.moveTo(x + Math.cos(a) * r * 0.25, y + Math.sin(a) * r * 0.25);
      const segs = 6;
      for (let s = 1; s <= segs; s++) {
        const f = s / segs;
        const rad = r * (0.25 + 0.95 * f);
        const aa = a + (Math.random() - 0.5) * 0.5;
        ctx.lineTo(x + Math.cos(aa) * rad, y + Math.sin(aa) * rad);
      }
      ctx.stroke();
    }

    // hạt năng lượng bị hút vào cầu
    for (const c of charge) {
      const cx = x + Math.cos(c.a) * c.d;
      const cy = y + Math.sin(c.a) * c.d;
      drawSprite(white, cx, cy, unit * c.s, 0.9);
    }
    ctx.restore();
  }

  function drawBlast(now, dt) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    if (boom) {
      const bt = (now - boom.start) / 1000;
      if (bt > 0.8) {
        boom = null;
      } else {
        if (bt < 0.22) {
          ctx.globalAlpha = 0.4 * (1 - bt / 0.22);
          ctx.fillStyle = "rgb(200,230,255)";
          ctx.fillRect(0, 0, canvas.width, canvas.height);
        }
        if (bt < 0.3) drawSprite(white, boom.x, boom.y, boom.r * (1.5 + bt * 10), 1 - bt / 0.3);
        if (bt < 0.6) {
          const p = bt / 0.6;
          const rr = boom.r + unit * 3.4 * easeOutCubic(p);
          ctx.globalAlpha = 1 - p;
          ctx.strokeStyle = "rgb(150,220,255)";
          ctx.lineWidth = Math.max(2, unit * 0.12 * (1 - p));
          ctx.beginPath();
          ctx.arc(boom.x, boom.y, rr, 0, 6.283);
          ctx.stroke();
        }
      }
    }
    if (sparks.length) {
      sparks = sparks.filter((s) => s.age < s.life);
      const drag = Math.pow(0.15, dt);
      ctx.lineCap = "round";
      ctx.lineWidth = Math.max(1.5, unit * 0.04);
      for (const s of sparks) {
        s.age += dt;
        s.vx *= drag; s.vy *= drag;
        s.x += s.vx * dt; s.y += s.vy * dt;
        ctx.globalAlpha = Math.max(0, 1 - s.age / s.life);
        ctx.strokeStyle = s.color;
        ctx.beginPath();
        ctx.moveTo(s.x - s.vx * 0.04, s.y - s.vy * 0.04);
        ctx.lineTo(s.x, s.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  return {
    setHand(info) { hand = info; if (info) unit = info.palmSize; },
    setActive(on, now) {
      if (on && !active) {
        active = true;
        if (phase === "off" || phase === "fade") startGrow(now);
      } else if (!on && active) {
        active = false;
        if (phase === "grow") startFade(now);
        else if (phase === "rest") phase = "off";
      }
    },
    reset() { active = false; phase = "off"; charge = []; sparks = []; boom = null; },

    draw(now, dt) {
      const t = (now - phaseStart) / 1000;
      if (phase === "grow") {
        const p = clamp(t / GROW_TIME, 0, 1);
        r = unit * SIZE_FACTOR * (0.1 + 0.9 * easeInOut(p));
        follow(r);
        chargeAcc += 60 * dt;
        while (chargeAcc >= 1) {
          chargeAcc--;
          charge.push({ a: Math.random() * 6.283, d: r * rand(2, 3.2) + unit * 0.3, spin: rand(-3, 3), s: rand(0.04, 0.08) });
        }
        for (const c of charge) {
          c.d -= (c.d * 3 + unit * 0.8) * dt;
          c.a += c.spin * dt;
        }
        charge = charge.filter((c) => c.d > r * 0.6);
        drawBody(now, p);
        if (p >= 1) explode(now);
      } else if (phase === "fade") {
        const p = clamp(t / FADE_TIME, 0, 1);
        r = fadeFrom * (1 - p);
        follow(r);
        drawBody(now, 0.5);
        if (p >= 1) phase = "off";
      } else if (phase === "explode") {
        if (t >= EXPLODE_TIME) { phase = active ? "rest" : "off"; phaseStart = now; }
      } else if (phase === "rest") {
        if (!active) phase = "off";
        else if (t >= REST_TIME) startGrow(now);
      }
      drawBlast(now, dt);
    }
  };
}

/* ===================== 4c) HIỆU ỨNG: VIẾT CHỮ (2 ngón / chữ V) ===================== */
function createWriter() {
  const CHAR_DELAY = 0.16; // giây giữa các chữ cái
  const CHAR_WIPE = 0.32;  // giây để mỗi chữ "được viết" xong
  const FONT = '-apple-system, "Helvetica Neue", Arial, sans-serif';
  const text = WRITE_TEXT.normalize("NFC");
  const spark = makeGlowSprite(64, [
    [0, "rgba(255,255,255,1)"], [0.35, "rgba(255,150,210,0.8)"], [1, "rgba(255,60,160,0)"]
  ]);

  let active = false, start = 0, alpha = 0, layout = null, layoutW = 0, sparks = [];

  function computeLayout() {
    const W = canvas.width;
    let fs = W * 0.17;
    ctx.font = `bold ${fs}px ${FONT}`;
    const full = ctx.measureText(text).width;
    if (full > W * 0.9) {
      fs *= (W * 0.9) / full;
      ctx.font = `bold ${fs}px ${FONT}`;
    }
    const total = ctx.measureText(text).width;
    const x0 = (W - total) / 2;
    const chars = Array.from(text).map((ch, i) => ({
      ch,
      x: x0 + ctx.measureText(Array.from(text).slice(0, i).join("")).width,
      w: ctx.measureText(ch).width
    }));
    layout = { fs, chars, total, x0 };
    layoutW = W;
  }

  return {
    setActive(on, now) {
      if (on && !active) { active = true; start = now; sparks = []; }
      else if (!on && active) { active = false; }
    },
    reset() { active = false; alpha = 0; sparks = []; },

    draw(now, dt) {
      alpha = lerp(alpha, active ? 1 : 0, Math.min(1, dt * (active ? 12 : 6)));
      if (alpha < 0.01) return;
      if (!layout || layoutW !== canvas.width) {
        drawUnmirrored(() => computeLayout());
      }
      const t = (now - start) / 1000;
      const { fs, chars, total, x0 } = layout;
      const y = canvas.height * 0.42;

      drawUnmirrored(() => {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.font = `bold ${fs}px ${FONT}`;
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        const grad = ctx.createLinearGradient(x0, 0, x0 + total, 0);
        grad.addColorStop(0, "#ff5ea8");
        grad.addColorStop(0.5, "#c77dff");
        grad.addColorStop(1, "#5ee7ff");

        chars.forEach((c, i) => {
          const p = clamp((t - i * CHAR_DELAY) / CHAR_WIPE, 0, 1);
          if (p <= 0 || c.ch === " ") return;
          ctx.save();
          ctx.beginPath();
          ctx.rect(c.x - fs * 0.1, y - fs * 0.9, (c.w + fs * 0.2) * p, fs * 1.8);
          ctx.clip();
          ctx.shadowColor = "#ff2d95";
          ctx.shadowBlur = fs * (0.25 + 0.08 * Math.sin(now / 200 + i));
          ctx.fillStyle = grad;
          ctx.fillText(c.ch, c.x, y);
          ctx.shadowBlur = 0;
          ctx.lineWidth = Math.max(1, fs * 0.02);
          ctx.strokeStyle = "rgba(255,255,255,0.85)";
          ctx.strokeText(c.ch, c.x, y);
          ctx.restore();

          // tia lửa nhỏ ở đầu nét bút khi đang viết
          if (p < 1 && Math.random() < 0.8) {
            sparks.push({
              x: c.x + c.w * p, y: y + rand(-0.3, 0.3) * fs,
              vx: rand(-0.4, 0.4) * fs, vy: rand(-0.8, 0.2) * fs,
              age: 0, life: rand(0.4, 0.8), s: rand(0.05, 0.12) * fs
            });
          }
        });

        // vẽ tia lửa
        ctx.globalCompositeOperation = "lighter";
        sparks = sparks.filter((s) => s.age < s.life);
        for (const s of sparks) {
          s.age += dt;
          s.x += s.vx * dt;
          s.y += s.vy * dt;
          s.vy += fs * 1.2 * dt;
          drawSprite(spark, s.x, s.y, s.s, alpha * (1 - s.age / s.life));
        }
        ctx.restore();
      });
    }
  };
}

/* ===================== 4d) HIỆU ỨNG: BÀN TAY BỐC CHÁY (3 ngón) ===================== */
function createFire() {
  const sprites = [
    makeGlowSprite(64, [[0, "rgba(255,255,230,1)"], [0.3, "rgba(255,220,120,0.8)"], [1, "rgba(255,160,0,0)"]]),
    makeGlowSprite(64, [[0, "rgba(255,170,40,0.95)"], [0.5, "rgba(255,90,0,0.5)"], [1, "rgba(255,60,0,0)"]]),
    makeGlowSprite(64, [[0, "rgba(255,70,20,0.8)"], [0.5, "rgba(190,20,0,0.35)"], [1, "rgba(120,0,0,0)"]])
  ];
  const glow = makeGlowSprite(128, [
    [0, "rgba(255,160,40,0.9)"], [0.5, "rgba(255,80,0,0.35)"], [1, "rgba(255,40,0,0)"]
  ]);

  let active = false, intensity = 0, hand = null, parts = [], palmAcc = 0, tipAcc = 0;

  function emit(x, y, size, ember, u) {
    if (parts.length > 320) return;
    parts.push({
      x, y,
      vx: rand(-0.25, 0.25) * u,
      vy: -rand(ember ? 1.6 : 0.7, ember ? 2.8 : 1.5) * u,
      age: 0, life: ember ? rand(0.8, 1.3) : rand(0.5, 0.95),
      size, seed: Math.random() * 6.283, ember, u
    });
  }

  return {
    setHand(info) { hand = info; },
    setActive(on) { active = on; },
    reset() { active = false; intensity = 0; parts = []; hand = null; },

    draw(now, dt) {
      intensity = lerp(intensity, active ? 1 : 0, Math.min(1, dt * 5));
      if (hand && intensity > 0.03) {
        const u = hand.palmSize;
        palmAcc += 90 * intensity * dt;
        while (palmAcc >= 1) {
          palmAcc--;
          const a = Math.random() * 6.283;
          const rr = Math.sqrt(Math.random()) * u * 0.5;
          emit(hand.center.x + Math.cos(a) * rr, hand.center.y + Math.sin(a) * rr * 0.8,
            u * rand(0.35, 0.6), Math.random() < 0.2, u);
        }
        tipAcc += 140 * intensity * dt;
        while (tipAcc >= 1) {
          tipAcc--;
          const tp = hand.tips[Math.floor(Math.random() * 5)];
          emit(tp.x + rand(-0.06, 0.06) * u, tp.y + rand(-0.06, 0.06) * u,
            u * rand(0.22, 0.38), Math.random() < 0.15, u);
        }
      }
      if (!parts.length && intensity < 0.03) return;

      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      if (hand && intensity > 0.03) {
        drawSprite(glow, hand.center.x, hand.center.y, hand.palmSize * 2.2,
          0.4 * intensity * (0.85 + 0.15 * Math.sin(now / 70)));
      }
      parts = parts.filter((p) => p.age < p.life);
      for (const p of parts) {
        p.age += dt;
        p.vy -= p.u * 0.8 * dt;
        p.x += (p.vx + Math.sin(p.age * 9 + p.seed) * p.u * 0.4) * dt;
        p.y += p.vy * dt;
        const f = p.age / p.life;
        const idx = p.ember ? 0 : f < 0.3 ? 0 : f < 0.65 ? 1 : 2;
        const rad = p.size * (1.2 - 0.7 * f) * (p.ember ? 0.3 : 1);
        drawSprite(sprites[idx], p.x, p.y, rad, (1 - f) * 0.9);
      }
      ctx.restore();
    }
  };
}

/* ===================== 4e) HIỆU ỨNG: CHỮ "TIM ĐI" (4 ngón) ===================== */
// Chữ nằm trong thẻ #banner (index.html), kiểu dáng trong style.css
function setBanner(on) {
  bannerEl.classList.toggle("show", !!on);
  bannerEl.setAttribute("aria-hidden", on ? "false" : "true");
}

/* ===================== 5) CAMERA + AI + VÒNG LẶP CHÍNH ===================== */
let stream = null;
let handLandmarker = null;
let modelError = false;
let running = false;
let rafId = null;
let lastVideoTime = -1;
let lastRender = performance.now();
let currentLandmarks = null;
let lastInfo = null;
let broken = false; // trái tim đã vỡ và khung nội dung đang hiện

const tracker = createGestureTracker();
const heart = createHeart(onHeartBreak);
const orb = createOrb();
const writer = createWriter();
const fire = createFire();
const drawingUtils = new DrawingUtils(ctx);

function setStatus(kind, text) {
  statusEl.className = "badge " + kind;
  statusEl.textContent = text;
}
function setMessage(text) { messageEl.textContent = text; }

function stateMessage() {
  const s = tracker.stable;
  if (s === "five") setMessage("Nắm tay lại để làm vỡ trái tim.");
  else if (s === "one") setMessage("Quả cầu năng lượng đang tụ lại...");
  else if (s === "two") setMessage("Đang viết chữ...");
  else if (s === "three") setMessage("Bàn tay đang bốc cháy!");
  else if (s === "four") setMessage("Tim đi!");
  else if (broken) setMessage("Trái tim đã vỡ! Giơ 5 ngón tay để tạo lại.");
  else setMessage("Giơ 1, 2, 3, 4 hoặc 5 ngón tay.");
}

function showPanel() {
  panel.classList.add("show");
  panel.setAttribute("aria-hidden", "false");
  setTimeout(() => panel.scrollIntoView({ behavior: "smooth", block: "nearest" }), 400);
}
function hidePanel() {
  panel.classList.remove("show");
  panel.setAttribute("aria-hidden", "true");
}
function onHeartBreak() {
  broken = true;
  showPanel();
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

function resetEffects() {
  heart.reset();
  orb.reset();
  writer.reset();
  fire.reset();
  setBanner(false);
  tracker.reset();
  currentLandmarks = null;
  lastInfo = null;
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  resetEffects();
  handEl.textContent = "Tay: --";
  gestureEl.textContent = "Cử chỉ: --";
  startBtn.hidden = false;
  stopBtn.hidden = true;
  setMessage("Đã tắt camera.");
  if (modelError) setStatus("error", "Lỗi camera hoặc mô hình");
  else if (handLandmarker) setStatus("waiting", "Mô hình AI đã sẵn sàng");
}

function resetAll() {
  hidePanel();
  broken = false;
  resetEffects();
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
  let info = null;
  if (result.landmarks && result.landmarks.length > 0) {
    currentLandmarks = result.landmarks[0];
    info = analyzeHand(currentLandmarks);
    lastInfo = info;

    let label = result.handedness?.[0]?.[0]?.categoryName || "";
    if (SWAP_HANDEDNESS) label = label === "Left" ? "Right" : label === "Right" ? "Left" : label;
    handEl.textContent = "Tay: " + (label === "Left" ? "Trái (Left)" : label === "Right" ? "Phải (Right)" : "--");
    gestureEl.textContent = `Cử chỉ: ${GESTURE_LABELS[info.name]} | ngón duỗi: ${info.count}/4 | ngón cái: ${info.thumbOut ? "duỗi" : "gập"}`;
    setStatus("detected", "Đã phát hiện bàn tay");
  } else {
    currentLandmarks = null;
    handEl.textContent = "Tay: --";
    gestureEl.textContent = "Cử chỉ: --";
    setStatus("waiting", "Đang chờ bàn tay");
  }

  // đưa thông tin bàn tay cho các hiệu ứng
  heart.setHand(info);
  orb.setHand(info);
  fire.setHand(info);

  const change = tracker.update(info ? info.name : null);
  if (change.changed) applyGesture(change.stable, now);
}

function applyGesture(stable, now) {
  orb.setActive(stable === "one", now);
  writer.setActive(stable === "two", now);
  fire.setActive(stable === "three");
  setBanner(stable === "four");

  if (stable === "five") {
    hidePanel();
    broken = false;
    heart.start(lastInfo, now);
  } else if (stable === "fist") {
    if (heart.isActive) heart.breakApart();
  } else if (stable !== "other") {
    heart.fade(now); // 1-4 ngón hoặc bỏ tay xuống: trái tim biến mất
  }
  stateMessage();
}

/* ---------- Vẽ ---------- */
function render(now) {
  const dt = Math.min((now - lastRender) / 1000, 0.05);
  lastRender = now;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  heart.drawBody(now);

  if (currentLandmarks) {
    const dim = ["one", "two", "three", "four"].includes(tracker.stable) ? 0.45 : 1;
    ctx.save();
    ctx.globalAlpha = dim;
    drawingUtils.drawConnectors(currentLandmarks, HandLandmarker.HAND_CONNECTIONS, { color: "#00e676", lineWidth: 4 });
    drawingUtils.drawLandmarks(currentLandmarks, { color: "#ff1744", lineWidth: 2, radius: 4 });
    ctx.restore();
  }

  orb.draw(now, dt);
  fire.draw(now, dt);
  writer.draw(now, dt);
  heart.drawParticles(now, dt);
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
resetBtn.addEventListener("click", resetAll);
loadModel();

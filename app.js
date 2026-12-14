const video = document.getElementById("video");
const statusEl = document.getElementById("status");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
let stream = null;

function setStatus(text) { statusEl.textContent = text; }

async function startCamera() {
  if (!window.isSecureContext) {
    setStatus("Trang cần chạy qua HTTPS để dùng camera.");
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("Trình duyệt này không hỗ trợ camera. Hãy mở bằng Safari.");
    return;
  }
  try {
    setStatus("Đang xin quyền camera...");
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    startBtn.hidden = true;
    stopBtn.hidden = false;
    setStatus("Camera đang chạy.");
  } catch (err) {
    if (err.name === "NotAllowedError") {
      setStatus("Bạn đã từ chối quyền camera. Vào Cài đặt > Safari > Camera, chọn Hỏi hoặc Cho phép, rồi tải lại trang.");
    } else if (err.name === "NotFoundError") {
      setStatus("Không tìm thấy camera.");
    } else if (err.name === "NotReadableError") {
      setStatus("Camera đang được ứng dụng khác sử dụng.");
    } else {
      setStatus("Lỗi camera: " + err.name);
    }
  }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  stream = null;
  startBtn.hidden = false;
  stopBtn.hidden = true;
  setStatus("Đã tắt camera.");
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);

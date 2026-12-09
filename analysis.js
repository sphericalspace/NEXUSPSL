
import {
  FilesetResolver,
  FaceLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $ = id => document.getElementById(id);

const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");

const referenceBands = {
  "fWHR": [1.80, null],
  "Cheekbone / jaw width": [1.35, 1.35],
  "Mouth / nose width": [1.50, 1.62],
  "Nose / cheekbone width": [null, 0.286],
  "Midface ratio": [1.00, 1.10],
  "Canthal tilt": [4.0, 6.0],
  "Palpebral fissure ratio": [3.0, 3.5],
  "Eye separation ratio": [0.45, 0.47],
  "Eye-mouth-eye angle": [47.0, 50.0],
  "Eyebrow tilt": [5.0, 6.0],
  "Lower / upper lip": [1.62, 1.62],
  "Chin / philtrum": [2.0, 2.25]
};

let landmarker;
let stream;
let animation;
let imageUrl;

const distance = (a, b) =>
  Math.hypot(a.x - b.x, a.y - b.y);

const middle = (a, b) => ({
  x: (a.x + b.x) / 2,
  y: (a.y + b.y) / 2
});

const angle = (a, b) =>
  Math.atan2(a.y - b.y, b.x - a.x) * 180 / Math.PI;

const ratio = (a, b) =>
  b > 0.000001 ? a / b : null;

async function loadModel(mode) {
  if (!landmarker) {
    $("status").textContent = "LOADING MODEL";

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    const options = {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU"
      },
      runningMode: mode,
      numFaces: 1
    };

    try {
      landmarker = await FaceLandmarker.createFromOptions(vision, options);
    } catch {
      options.baseOptions.delegate = "CPU";
      landmarker = await FaceLandmarker.createFromOptions(vision, options);
    }
  } else {
    await landmarker.setOptions({ runningMode: mode });
  }
}

function getMeasurements(p) {
  const faceWidth = distance(p[234], p[454]);
  const jawWidth = distance(p[172], p[397]);

  const brow = middle(p[105], p[334]);
  const noseBase = middle(p[129], p[358]);
  const mouth = middle(p[61], p[291]);

  const eyeLeft = distance(p[33], p[133]);
  const eyeRight = distance(p[362], p[263]);
  const eyeWidth = (eyeLeft + eyeRight) / 2;

  const eyeHeight = (
    distance(p[159], p[145]) +
    distance(p[386], p[374])
  ) / 2;

  const eyeSeparation = distance(
    middle(p[33], p[133]),
    middle(p[362], p[263])
  );

  const mouthWidth = distance(p[61], p[291]);
  const noseWidth = distance(p[129], p[358]);

  const faceHeight = distance(brow, p[152]);
  const midfaceHeight = distance(brow, noseBase);
  const noseLength = distance(p[168], p[2]);

  const upperLip = distance(p[13], mouth);
  const lowerLip = distance(p[14], mouth);
  const philtrum = distance(p[168], p[13]);
  const chin = distance(p[14], p[152]);

  const eyeAngle =
    angle(middle(p[33], p[133]), mouth) -
    angle(mouth, middle(p[362], p[263]));

  const values = {
    "fWHR": ratio(faceWidth, distance(brow, mouth)),
    "Cheekbone / jaw width": ratio(faceWidth, jawWidth),
    "Mouth / nose width": ratio(mouthWidth, noseWidth),
    "Nose / cheekbone width": ratio(noseWidth, faceWidth),
    "Midface ratio": ratio(midfaceHeight, distance(noseBase, p[152])),
    "Canthal tilt": Math.abs(
      (angle(p[33], p[133]) + angle(p[362], p[263])) / 2
    ),
    "Palpebral fissure ratio": ratio(eyeWidth, eyeHeight),
    "Eye separation ratio": ratio(eyeSeparation, faceWidth),
    "Eye-mouth-eye angle": Math.abs(eyeAngle),
    "Eyebrow tilt": Math.abs(
      (angle(p[70], p[105]) + angle(p[300], p[334])) / 2
    ),
    "Lower / upper lip": ratio(lowerLip, upperLip),
    "Chin / philtrum": ratio(chin, philtrum),

    "Face height / width": ratio(faceHeight, faceWidth),
    "Nose length / face height": ratio(noseLength, faceHeight),
    "Mouth width / face width": ratio(mouthWidth, faceWidth),
    "Jaw width / face width": ratio(jawWidth, faceWidth),
    "Eye spacing / eye width": ratio(eyeSeparation, eyeWidth),
    "Chin height / face height": ratio(chin, faceHeight),
    "Philtrum / face height": ratio(philtrum, faceHeight)
  };

  for (const key in values) {
    if (!Number.isFinite(values[key])) delete values[key];
  }

  return values;
}

function getReferenceScore(value, [low, high]) {
  let deviation = 0;

  if (low !== null && high !== null && low === high) {
    deviation = Math.abs(value - low) / Math.max(Math.abs(low) * 0.05, 0.001);
  } else if (low !== null && high !== null) {
    const scale = Math.max(
      Math.abs((low + high) / 2) * 0.05,
      (high - low) * 0.25,
      0.001
    );

    if (value < low) deviation = (low - value) / scale;
    if (value > high) deviation = (value - high) / scale;
  } else if (low !== null && value < low) {
    deviation = (low - value) / Math.max(Math.abs(low) * 0.05, 0.001);
  } else if (high !== null && value > high) {
    deviation = (value - high) / Math.max(Math.abs(high) * 0.05, 0.001);
  }

  return Math.max(0, Math.min(10, 10 * Math.exp(-1.5 * deviation)));
}

function drawOverlay(points, width, height) {
  canvas.width = width;
  canvas.height = height;

  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(84,184,237,.85)";
  ctx.fillStyle = "#8edcff";
  ctx.lineWidth = Math.max(1.2, width / 900);

  const lines = [
    [234, 454], [172, 397], [129, 358],
    [61, 291], [33, 133], [362, 263],
    [105, 334], [168, 2], [13, 14], [152, 168]
  ];

  for (const [a, b] of lines) {
    ctx.beginPath();
    ctx.moveTo(points[a].x * width, points[a].y * height);
    ctx.lineTo(points[b].x * width, points[b].y * height);
    ctx.stroke();
  }

  const dots = [
    234, 454, 172, 397, 129, 358,
    33, 133, 362, 263, 105, 334,
    61, 291, 152, 168, 2, 13, 14
  ];

  for (const i of dots) {
    ctx.beginPath();
    ctx.arc(
      points[i].x * width,
      points[i].y * height,
      Math.max(2, width / 500),
      0,
      Math.PI * 2
    );
    ctx.fill();
  }
}

function showResults(values) {
  const references = Object.entries(referenceBands)
    .filter(([name]) => Number.isFinite(values[name]));

  if (!references.length) return;

  const score = references.reduce(
    (sum, [name, band]) => sum + getReferenceScore(values[name], band),
    0
  ) / references.length;

  $("score").innerHTML = `${score.toFixed(1)}<small>/10</small>`;
  $("count").textContent = `${references.length} / 12`;
  $("meter").style.width = `${references.length / 12 * 100}%`;

  $("ring").style.background =
    `conic-gradient(var(--blue) ${score * 36}deg, #203344 ${score * 36}deg)`;

  $("caption").textContent = "Average match to measurable reference bands";
  $("tracking").textContent = "TRACKING";

  $("metrics").replaceChildren();

  for (const [name, value] of Object.entries(values)) {
    const isReference = Object.hasOwn(referenceBands, name);

    const card = document.createElement("article");
    card.className = "metric";

    const heading = document.createElement("div");
    heading.className = "metric-heading";

    const title = document.createElement("span");
    title.className = "metric-name";
    title.textContent = name;

    const tag = document.createElement("span");
    tag.className = "metric-tag";
    tag.textContent = isReference
      ? `REF · ${getReferenceScore(value, referenceBands[name]).toFixed(1)}/10`
      : "MEASURED";

    heading.append(title, tag);

    const number = document.createElement("div");
    number.className = "metric-value";
    number.textContent = value.toFixed(3);

    card.append(heading, number);
    $("metrics").append(card);
  }
}

function analyse(source, live = false) {
  const result = live
    ? landmarker.detectForVideo(source, performance.now())
    : landmarker.detect(source);

  if (!result.faceLandmarks.length) {
    $("tracking").textContent = "NO FACE";
    $("caption").textContent = "No landmarks detected";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }

  const points = result.faceLandmarks[0];

  drawOverlay(
    points,
    source.videoWidth || source.naturalWidth,
    source.videoHeight || source.naturalHeight
  );

  showResults(getMeasurements(points));
}

function stopCamera() {
  cancelAnimationFrame(animation);

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }

  stream = null;
  video.pause();
  video.srcObject = null;
  video.style.display = "none";

  $("start").disabled = false;
  $("stop").disabled = true;
  $("feedStatus").textContent = "NO SIGNAL";
  $("status").textContent = "SYSTEM IDLE";
}

function liveLoop() {
  if (!stream) return;

  if (video.readyState >= 2) {
    analyse(video, true);
  }

  animation = requestAnimationFrame(liveLoop);
}

$("start").addEventListener("click", async () => {
  try {
    await loadModel("VIDEO");

    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false
    });

    $("viewport").querySelector("img")?.remove();
    $("empty").style.display = "none";

    video.srcObject = stream;
    video.style.display = "block";
    await video.play();

    $("start").disabled = true;
    $("stop").disabled = false;
    $("feedStatus").textContent = "LIVE";
    $("tracking").textContent = "SEARCHING";
    $("status").textContent = "LIVE ANALYSIS";

    liveLoop();
  } catch (error) {
    $("status").textContent = "ERROR";
    $("caption").textContent = error.message;
  }
});

$("stop").addEventListener("click", stopCamera);

$("file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;

  try {
    stopCamera();
    await loadModel("IMAGE");

    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = URL.createObjectURL(file);

    const img = new Image();

    img.onload = () => {
      $("viewport").querySelector("img")?.remove();

      img.style.cssText =
        "position:absolute;width:100%;height:100%;object-fit:contain;display:block";

      $("viewport").append(img);
      $("empty").style.display = "none";

      $("feedStatus").textContent = "IMAGE";
      $("tracking").textContent = "ANALYSED";
      $("status").textContent = "IMAGE ANALYSIS";

      analyse(img);
      URL.revokeObjectURL(imageUrl);
      imageUrl = null;
    };

    img.onerror = () => {
      $("status").textContent = "IMAGE ERROR";
      $("caption").textContent = "Could not read image";
    };

    img.src = imageUrl;
  } catch (error) {
    $("status").textContent = "ERROR";
    $("caption").textContent = error.message;
  }
});

window.addEventListener("beforeunload", () => {
  stopCamera();
  landmarker?.close();
});

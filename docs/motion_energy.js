/*
 * motion_energy.js — webcam motion-energy covariate for the FER page.
 *
 * Drop this next to the HSEmotion loop. It reuses the <video> element the FER
 * already reads from, downsamples each frame to 64×48 grey, and accumulates the
 * mean absolute frame difference. Once per second (when the FER row is written)
 * call motion.flush() and log the two numbers next to valence:
 *
 *   motion_energy   mean |Δpixel| per frame over the last second (0–255 scale)
 *   motion_frames   number of frames that contributed (QC)
 *
 * No frame leaves the browser and nothing is stored; only the two scalars go
 * into the CSV. If the FER exposes a face bounding box, also log its centre
 * displacement per second (face_dx_px, face_dy_px) — see addFaceBox().
 *
 * Usage:
 *   const motion = new MotionEnergy(videoEl);   // once
 *   motion.start();
 *   // in the 1 Hz logging callback:
 *   const m = motion.flush();
 *   row.motion_energy = m.energy; row.motion_frames = m.frames;
 *   row.face_dx_px = m.faceDx;  row.face_dy_px = m.faceDy;
 */
class MotionEnergy {
  constructor(video, w = 64, h = 48, fps = 15) {
    this.video = video; this.w = w; this.h = h; this.interval = 1000 / fps;
    this.canvas = document.createElement('canvas');
    this.canvas.width = w; this.canvas.height = h;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.prev = null; this.sum = 0; this.frames = 0;
    this.faceCx = null; this.faceCy = null; this.faceDx = 0; this.faceDy = 0; this.faceN = 0;
  }
  start() { this.timer = setInterval(() => this.tick(), this.interval); }
  stop()  { clearInterval(this.timer); }
  tick() {
    if (this.video.readyState < 2) return;
    this.ctx.drawImage(this.video, 0, 0, this.w, this.h);
    const d = this.ctx.getImageData(0, 0, this.w, this.h).data;
    const n = this.w * this.h;
    const grey = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) grey[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];
    if (this.prev) {
      let acc = 0;
      for (let i = 0; i < n; i++) acc += Math.abs(grey[i] - this.prev[i]);
      this.sum += acc / n; this.frames++;
    }
    this.prev = grey;
  }
  // call with the FER face box {x, y, width, height} whenever one is produced
  addFaceBox(box) {
    const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
    if (this.faceCx !== null) { this.faceDx += Math.abs(cx - this.faceCx); this.faceDy += Math.abs(cy - this.faceCy); this.faceN++; }
    this.faceCx = cx; this.faceCy = cy;
  }
  flush() {
    const out = {
      energy: this.frames ? +(this.sum / this.frames).toFixed(3) : null,
      frames: this.frames,
      faceDx: this.faceN ? +(this.faceDx / this.faceN).toFixed(2) : null,
      faceDy: this.faceN ? +(this.faceDy / this.faceN).toFixed(2) : null,
    };
    this.sum = 0; this.frames = 0; this.faceDx = 0; this.faceDy = 0; this.faceN = 0;
    return out;
  }
}

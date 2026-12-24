/*
 * Copyright (c) 2026 The EmbodiChain Project Developers
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

(function () {
  "use strict";

  const ICON_PLAY =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.14v13.72a1 1 0 0 0 1.52.85l11.14-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14z"/></svg>';
  const ICON_PAUSE =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5a1 1 0 0 1 1-1h2.5a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V5zm6.5 0a1 1 0 0 1 1-1H17a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1h-2.5a1 1 0 0 1-1-1V5z"/></svg>';
  const ICON_RESTART =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5a7 7 0 1 1-6.58 9.38 1 1 0 1 1 1.88-.68A5 5 0 1 0 12 7h-1.59l1.3 1.29a1 1 0 0 1-1.42 1.42l-3-3a1 1 0 0 1 0-1.42l3-3a1 1 0 0 1 1.42 1.42L10.41 5H12z"/></svg>';
  const ICON_FULLSCREEN =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9V5a1 1 0 0 1 1-1h4a1 1 0 1 1 0 2H6v3a1 1 0 1 1-2 0zm11-5h4a1 1 0 0 1 1 1v4a1 1 0 1 1-2 0V6h-3a1 1 0 1 1 0-2zM5 14a1 1 0 0 1 1 1v3h3a1 1 0 1 1 0 2H5a1 1 0 0 1-1-1v-4a1 1 0 0 1 1-1zm14 0a1 1 0 0 1 1 1v4a1 1 0 0 1-1 1h-4a1 1 0 1 1 0-2h3v-3a1 1 0 0 1 1-1z"/></svg>';

  function formatTime(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
    const total = Math.floor(seconds);
    const mins = Math.floor(total / 60);
    const secs = total % 60;
    return mins + ":" + String(secs).padStart(2, "0");
  }

  function enhanceRecording(container) {
    if (container.classList.contains("is-enhanced")) return null;
    const video = container.querySelector("video");
    if (!video) return null;

    video.controls = false;
    video.muted = true;
    video.loop = true;
    video.playsInline = true;

    const viewport = document.createElement("div");
    viewport.className = "tutorial-recording__viewport";
    video.parentNode.insertBefore(viewport, video);
    viewport.appendChild(video);

    const overlay = document.createElement("button");
    overlay.type = "button";
    overlay.className = "tutorial-recording__overlay";
    overlay.setAttribute("aria-label", "Play simulation recording");
    overlay.innerHTML =
      '<span class="tutorial-recording__play-badge">' + ICON_PLAY + "</span>";
    viewport.appendChild(overlay);

    const controls = document.createElement("div");
    controls.className = "tutorial-recording__controls";

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "tutorial-recording__btn tutorial-recording__btn--play";
    playBtn.setAttribute("aria-label", "Play");
    playBtn.innerHTML = ICON_PLAY;

    const restartBtn = document.createElement("button");
    restartBtn.type = "button";
    restartBtn.className =
      "tutorial-recording__btn tutorial-recording__btn--restart";
    restartBtn.setAttribute("aria-label", "Restart");
    restartBtn.title = "Restart";
    restartBtn.innerHTML = ICON_RESTART;

    const scrubber = document.createElement("input");
    scrubber.type = "range";
    scrubber.className = "tutorial-recording__scrubber";
    scrubber.min = "0";
    scrubber.max = "1000";
    scrubber.step = "1";
    scrubber.value = "0";
    scrubber.setAttribute("aria-label", "Seek simulation recording");

    const timeEl = document.createElement("span");
    timeEl.className = "tutorial-recording__time";
    timeEl.textContent = "0:00 / --:--";

    const rateBtn = document.createElement("button");
    rateBtn.type = "button";
    rateBtn.className = "tutorial-recording__rate";
    rateBtn.setAttribute("aria-pressed", "false");
    rateBtn.setAttribute("aria-label", "Toggle slow motion (0.5x)");
    rateBtn.title = "Toggle 0.5x slow motion";
    rateBtn.textContent = "1×";

    const fsBtn = document.createElement("button");
    fsBtn.type = "button";
    fsBtn.className = "tutorial-recording__btn tutorial-recording__btn--fs";
    fsBtn.setAttribute("aria-label", "Fullscreen");
    fsBtn.title = "Fullscreen";
    fsBtn.innerHTML = ICON_FULLSCREEN;

    controls.append(playBtn, restartBtn, scrubber, timeEl, rateBtn, fsBtn);
    container.appendChild(controls);
    container.classList.add("is-enhanced");

    let seeking = false;
    let playbackRate = 1;

    function syncProgress() {
      const duration = Number.isFinite(video.duration) ? video.duration : 0;
      const current = Number.isFinite(video.currentTime) ? video.currentTime : 0;
      const ratio = duration > 0 ? Math.min(1, Math.max(0, current / duration)) : 0;
      if (!seeking) {
        scrubber.value = String(Math.round(ratio * 1000));
      }
      scrubber.style.setProperty("--progress", (ratio * 100).toFixed(2) + "%");
      timeEl.textContent =
        formatTime(current) + " / " + (duration > 0 ? formatTime(duration) : "--:--");
    }

    function syncPlayState() {
      const playing = !video.paused && !video.ended;
      container.classList.toggle("is-playing", playing);
      playBtn.innerHTML = playing ? ICON_PAUSE : ICON_PLAY;
      playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
      playBtn.title = playing ? "Pause" : "Play";
    }

    function togglePlay() {
      if (video.paused || video.ended) {
        video.playbackRate = playbackRate;
        const p = video.play();
        if (p && typeof p.catch === "function") p.catch(function () {});
      } else {
        video.pause();
      }
    }

    function toggleFullscreen() {
      if (document.fullscreenElement === container) {
        document.exitFullscreen().catch(function () {});
      } else if (container.requestFullscreen) {
        container.requestFullscreen().catch(function () {});
      } else if (video.webkitEnterFullscreen) {
        video.webkitEnterFullscreen();
      }
    }

    viewport.addEventListener("click", function () {
      togglePlay();
    });
    viewport.addEventListener("dblclick", function (ev) {
      ev.preventDefault();
      toggleFullscreen();
    });
    playBtn.addEventListener("click", togglePlay);
    restartBtn.addEventListener("click", function () {
      video.currentTime = 0;
      syncProgress();
      if (video.paused) togglePlay();
    });
    rateBtn.addEventListener("click", function () {
      playbackRate = playbackRate === 1 ? 0.5 : 1;
      video.playbackRate = playbackRate;
      rateBtn.textContent = playbackRate === 0.5 ? "0.5×" : "1×";
      rateBtn.setAttribute("aria-pressed", String(playbackRate === 0.5));
    });
    fsBtn.addEventListener("click", toggleFullscreen);

    scrubber.addEventListener("input", function () {
      seeking = true;
      const ratio = Number(scrubber.value) / 1000;
      scrubber.style.setProperty("--progress", (ratio * 100).toFixed(2) + "%");
      if (Number.isFinite(video.duration) && video.duration > 0) {
        video.currentTime = ratio * video.duration;
        timeEl.textContent =
          formatTime(video.currentTime) + " / " + formatTime(video.duration);
      }
    });
    scrubber.addEventListener("change", function () {
      seeking = false;
      syncProgress();
    });

    video.addEventListener("loadedmetadata", function () {
      video.playbackRate = playbackRate;
      syncProgress();
    });
    video.addEventListener("timeupdate", syncProgress);
    video.addEventListener("play", syncPlayState);
    video.addEventListener("pause", syncPlayState);
    video.addEventListener("ended", syncPlayState);

    syncPlayState();
    syncProgress();

    return {
      video: video,
      resetProgress: function () {
        scrubber.value = "0";
        scrubber.style.setProperty("--progress", "0%");
        timeEl.textContent = "0:00 / --:--";
      },
      applyRate: function () {
        video.playbackRate = playbackRate;
      },
      togglePlay: togglePlay,
    };
  }

  function enhanceShowcase(showcase) {
    const recording = showcase.querySelector(".tutorial-recording");
    if (!recording) return;
    const player = enhanceRecording(recording);
    if (!player) return;

    const thumbs = Array.from(showcase.querySelectorAll(".fundamentals-thumb"));
    const numEl = showcase.querySelector(".fundamentals-stage__num");
    const titleEl = showcase.querySelector(".fundamentals-stage__title");
    const captionEl = showcase.querySelector(".fundamentals-stage__caption");
    const ctaEl = showcase.querySelector(".fundamentals-stage__cta");
    const sourceEl = player.video.querySelector("source");
    const fallbackLink = player.video.querySelector("a");

    const prefersReducedMotion =
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let activeIndex = Math.max(
      0,
      thumbs.findIndex(function (el) {
        return el.getAttribute("aria-selected") === "true";
      })
    );

    function selectLesson(index, autoplay) {
      const idx = (index + thumbs.length) % thumbs.length;
      const thumb = thumbs[idx];
      if (!thumb) return;
      activeIndex = idx;

      thumbs.forEach(function (btn, i) {
        btn.setAttribute("aria-selected", String(i === idx));
        btn.tabIndex = i === idx ? 0 : -1;
      });

      const num = thumb.dataset.num || "";
      const title = thumb.dataset.title || "";
      const caption = thumb.dataset.caption || "";
      const href = thumb.dataset.href || "#";
      const src = thumb.dataset.src || "";
      const poster = thumb.dataset.poster || "";

      if (numEl) numEl.textContent = num;
      if (titleEl) titleEl.textContent = title;
      if (captionEl) captionEl.textContent = caption;
      if (ctaEl) {
        ctaEl.setAttribute("href", href);
        ctaEl.setAttribute("aria-label", "Open lesson " + num + ": " + title);
      }

      player.video.pause();
      player.video.setAttribute("poster", poster);
      player.video.setAttribute("aria-label", caption);
      if (sourceEl) {
        sourceEl.setAttribute("src", src);
      } else {
        player.video.setAttribute("src", src);
      }
      if (fallbackLink) fallbackLink.setAttribute("href", src);

      player.resetProgress();
      player.video.load();
      player.applyRate();

      if (autoplay && !prefersReducedMotion) {
        const playPromise = player.video.play();
        if (playPromise && typeof playPromise.catch === "function") {
          playPromise.catch(function () {});
        }
      }
    }

    thumbs.forEach(function (thumb, idx) {
      thumb.addEventListener("click", function () {
        if (idx === activeIndex) {
          player.togglePlay();
        } else {
          selectLesson(idx, true);
        }
      });
    });

    showcase.addEventListener("keydown", function (ev) {
      if (ev.target && ev.target.tagName === "INPUT") return;
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        selectLesson(activeIndex + 1, true);
        thumbs[activeIndex].focus();
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        selectLesson(activeIndex - 1, true);
        thumbs[activeIndex].focus();
      }
    });
  }

  function init() {
    document.querySelectorAll(".fundamentals-showcase").forEach(enhanceShowcase);
    document.querySelectorAll(".tutorial-recording").forEach(enhanceRecording);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

/*
 * Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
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

(() => {
    let stopActiveClip = null;

    for (const clip of document.querySelectorAll(".atomic-skill-clip")) {
        const image = clip.querySelector("img");
        const action = clip.querySelector(".atomic-skill-clip__action");
        const poster = image.getAttribute("src");

        clip.setAttribute("role", "button");
        clip.setAttribute("aria-label", `Play ${image.alt}`);
        clip.setAttribute("aria-pressed", "false");

        function stop() {
            image.src = poster;
            action.textContent = "Play";
            clip.setAttribute("aria-pressed", "false");
            stopActiveClip = null;
        }

        function toggle() {
            if (stopActiveClip === stop) {
                stop();
                return;
            }

            stopActiveClip?.();
            image.src = clip.href;
            action.textContent = "Stop";
            clip.setAttribute("aria-pressed", "true");
            stopActiveClip = stop;
        }

        clip.addEventListener("click", (event) => {
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) {
                return;
            }
            event.preventDefault();
            toggle();
        });

        clip.addEventListener("keydown", (event) => {
            if (event.key === " ") {
                event.preventDefault();
                if (!event.repeat) toggle();
            }
        });
    }
})();

# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Versioned public resources for native MicroDuck policy replay."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import ModuleType
from urllib.request import Request, urlopen

JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

POLLEN = "pollen-robotics/microduck_rl"
POLLEN_REV = "29fe1f1a50ba2f05f196c3979da8b42622413d21"
POLLEN_MODELS_REV = "236d1835b03ac7b45d962efbf2fe3a6940206112"
BAM_REV = "7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec"
SOURCE_BRANCHES = {
    "pollen": (POLLEN, POLLEN_REV, ("scripts", "src/mjlab_microduck")),
    "bam": ("Rhoban/bam", BAM_REV, ("bam",)),
}
POLICY_URL = f"https://huggingface.co/pollen-robotics/microduck-policies/resolve/{POLLEN_MODELS_REV}"


@dataclass(frozen=True)
class Replay:
    """Asset identity and presentation timing for a public policy."""

    file: str
    motion: str
    seconds: float
    sha256: str
    group: str = "official"
    model: str | None = None
    mass: float | None = None
    source_url: str | None = None

    @property
    def url(self) -> str:
        return self.source_url or f"{POLICY_URL}/{self.file}"


REPLAYS = {
    "standup": Replay(
        "alpha_stand.onnx",
        "getup",
        4,
        "1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b",
    ),
    "sitstand": Replay(
        "alpha_sitstand.onnx",
        "sit",
        7,
        "a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254",
    ),
    "roulade": Replay(
        "roulade.onnx",
        "roll",
        4.5,
        "3d60da08fc13f29c1b57f41977aa898132c0d60042100149d8e775affcbca32b",
    ),
    "kick-left": Replay(
        "ball_kick_left.onnx",
        "kick-left",
        2.5,
        "d6928284dccd3dd61e08bf2f760effa74309fbefd97b2b31afb2a60f526d196a",
    ),
    "kick-right": Replay(
        "ball_kick_right.onnx",
        "kick-right",
        2.5,
        "147a32c388c6b19111b3ac3b550a9a6dc8b8bf267118af4d8c3712522eedb5af",
    ),
}
WALK_HANDOFF = Replay(
    "velstand.onnx",
    "velstand",
    7,
    "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a",
)


HD_REV = "4a4a34a5ab0bbef5b9229e7759abdac8030a149d"
PLAYGROUND = "Vottivott/microduck-playground"
PLAYGROUND_REV = "c1ba96f596df5e99829cbb6590971eca97d96e2d"
SOURCE_BRANCHES.update(
    {
        "hd": (
            "Ley-WL/microduck-rl",
            HD_REV,
            ("scripts", "src/mjlab_microduck", "models"),
        ),
        "playground": (
            PLAYGROUND,
            PLAYGROUND_REV,
            ("scripts", "src/mjlab_microduck", "experiments/desk-climb/source"),
        ),
    }
)
REPLAYS.update(
    {
        "walking": Replay(
            "alpha_walking.onnx",
            "walk",
            4,
            "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c",
        ),
        "velstand": Replay(
            "velstand.onnx",
            "velstand",
            7,
            "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a",
        ),
        "ground-pick": Replay(
            "alpha_ground_pick.onnx",
            "pick",
            4,
            "ffbf5109982ff999b0ba53afe86b9ae731bbec679d67fb7f8ab4c52152c88872",
        ),
        "roller": Replay(
            "roller.onnx",
            "roller",
            5,
            "7b581097a9bc4782a695fd7654edb0c565649ad593ae439563ddf4b2b2e8a8c7",
        ),
        "roller-crouch": Replay(
            "roller_crouch.onnx",
            "roller-crouch",
            5.5,
            "a1a084be240469c76ac9d3fa44d4792f16d4b1da60398b3ecd3cfc5e2244d990",
        ),
        "jump": Replay(
            "jump.onnx",
            "jump",
            3.5,
            "0b10d7f50f2225467771c1fd11e027490e775b762c2e50c9e25f82c0f488e5c4",
            group="318",
            source_url="https://github.com/Liyucheng1997/318_lab-microduck-simulator/tree/512d4bec6fc3ba321d29c93312be72856ad21268",
        ),
        "long-jump": Replay(
            "policy.onnx",
            "long-jump",
            12,
            "cbd366e4ec6b95dd989d795cb73e1cf28731f85114c60368542dc9605a46fe06",
            group="community",
            model="long-jump",
            source_url="https://huggingface.co/HannesVonEssen/microduck-long-jump/resolve/fdcdc787e72b8784bb842159ee70607859cd17ed/policy.onnx",
        ),
        "backflip": Replay(
            "policy.onnx",
            "backflip",
            12,
            "59dd61ea1e8566a3bad9f8b24dd18530664906c33964b1c05e6ed6e821e16a24",
            group="community",
            model="backflip",
            source_url="https://huggingface.co/HannesVonEssen/microduck-backflip/resolve/0aff1c74c8ad3953f331193a5a671257ef5aab37/policy.onnx",
        ),
        "basketball": Replay(
            "policy.onnx",
            "basketball",
            10,
            "e105148b160b3a86170621648215be38dd5018e955930ce182394f4513c7569b",
            group="community",
            model="basketball",
            source_url="https://huggingface.co/HannesVonEssen/microduck-basketball/resolve/6e61a733aeff338bdd352148819bc99cf9a51491/policy.onnx",
        ),
        "chimney-enter": Replay(
            "enter/policy.onnx",
            "chimney-enter",
            10,
            "bee5f371dfa4d0d656bc459f877f97653a08e2a634cf8ef0ae0292435bc5e707",
            group="community",
            model="chimney-climb",
            source_url="https://huggingface.co/HannesVonEssen/microduck-chimney-climb/resolve/1dea21224039f74fb2557456b9bcdec870d96fd7/enter/policy.onnx",
        ),
        "chimney-climb": Replay(
            "policy.onnx",
            "chimney-climb",
            25,
            "b8007bd41b5efb0d4d48302395593079ad769dd9c24fcb0b9edd4863db7f129e",
            group="community",
            model="chimney-climb",
            source_url="https://huggingface.co/HannesVonEssen/microduck-chimney-climb/resolve/1dea21224039f74fb2557456b9bcdec870d96fd7/policy.onnx",
        ),
        "chimney-exit": Replay(
            "exit/policy.onnx",
            "chimney-exit",
            8,
            "a2f9dcb955ada7eabbf84982fc18e3d94b9034b41c97359580d718b28aedd789",
            group="community",
            model="chimney-climb",
            source_url="https://huggingface.co/HannesVonEssen/microduck-chimney-climb/resolve/1dea21224039f74fb2557456b9bcdec870d96fd7/exit/policy.onnx",
        ),
        "desk-climb": Replay(
            "models/climber.onnx",
            "desk-climb",
            20,
            "9d8872e3cc32c7e75f3ac84d5e47b404769d4762043a1e45b3418b3b14bff9a4",
            group="community",
            model="climb",
            source_url="https://huggingface.co/HannesVonEssen/microduck-climb/resolve/15723878fa5cc31e326ce522ab16e25d5142632e/models/climber.onnx",
        ),
        "desk-getup": Replay(
            "models/getup.onnx",
            "desk-getup",
            5,
            "11a9693ed87f550c6f6859caaad69c9e86890692c4b6f046a41eaa3ec77d20ad",
            group="community",
            model="climb",
            source_url="https://huggingface.co/HannesVonEssen/microduck-climb/resolve/15723878fa5cc31e326ce522ab16e25d5142632e/models/getup.onnx",
        ),
        "hd-crouch_hd1910_823g_3000": Replay(
            "crouch_hd1910_823g_3000/policy.onnx",
            "crouch",
            5,
            "a5bcb51c82fd21737ba1dce3cb7e93c78d98b0909ae6926f57708fcde2fb4cfe",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/crouch_hd1910_823g_3000/policy.onnx",
        ),
        "hd-flamingo_right_hd1910_3000": Replay(
            "flamingo_right_hd1910_3000/policy.onnx",
            "flamingo",
            5,
            "e01fa49f018b6ead35760b39df67102328cba439cfb985c1daf2ee9f213785f2",
            group="hd",
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/flamingo_right_hd1910_3000/policy.onnx",
        ),
        "hd-pick_hd1910_1001": Replay(
            "pick_hd1910_1001/policy.onnx",
            "pick",
            5,
            "b9f88799be0f979115f8d22fefbc3d4db8c95e4567f6ac04f42c6203cece5141",
            group="hd",
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/pick_hd1910_1001/policy.onnx",
        ),
        "hd-pick_hd1910_823g_1001": Replay(
            "pick_hd1910_823g_1001/policy.onnx",
            "pick",
            5,
            "6e26c9deafe7812dd29dffa0247ef48ecdf796e3b9a710107f28371346ef644a",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/pick_hd1910_823g_1001/policy.onnx",
        ),
        "hd-roll_hd1910_823g_10000": Replay(
            "roll_hd1910_823g_10000/policy.onnx",
            "roll",
            5,
            "f992714ea08e8c7a2157071160b077b87f5a5a7814b40b74957815b1db74edd4",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/roll_hd1910_823g_10000/policy.onnx",
        ),
        "hd-roulade_hd1910_1000": Replay(
            "roulade_hd1910_1000/policy.onnx",
            "roll",
            5,
            "4d2b2a72ba69dfebc4762854352f5077b85a90e4b29d7845db72ffab5b4c23ec",
            group="hd",
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/roulade_hd1910_1000/policy.onnx",
        ),
        "hd-sitstand_hd1910_3000": Replay(
            "sitstand_hd1910_3000/policy.onnx",
            "sit",
            7,
            "9efda06548a55789bab1a5bcb424a6fca0d883c8ab02d0a534e2d799b3e93eba",
            group="hd",
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/sitstand_hd1910_3000/policy.onnx",
        ),
        "hd-sitstand_hd1910_823g_10000": Replay(
            "sitstand_hd1910_823g_10000/policy.onnx",
            "sit",
            7,
            "1f72ffdf18e67f5895bba4a10d9567b76e69718104d108ab78d1b8187f87bdca",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/sitstand_hd1910_823g_10000/policy.onnx",
        ),
        "hd-standup_hd1910_823g_10000": Replay(
            "standup_hd1910_823g_10000/policy.onnx",
            "getup",
            5,
            "e14d8f4d6d80b02efefbbb23b69b27e244de35ef92dd4ed65ae8305f9fa6dd3d",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/standup_hd1910_823g_10000/policy.onnx",
        ),
        "hd-standup_hd1910_823g_20000": Replay(
            "standup_hd1910_823g_20000/policy.onnx",
            "getup",
            5,
            "f8612a5f60f375121615910f6722775fbf77ef064ca3ff8f6e18e6a78eddb25b",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/standup_hd1910_823g_20000/policy.onnx",
        ),
        "hd-swizzle_823g_10000": Replay(
            "swizzle_823g_10000/policy.onnx",
            "swizzle",
            5,
            "50282524d226c95bf5469140714d9499e55226f67ac74ee3b680209c6441f1d8",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/swizzle_823g_10000/policy.onnx",
        ),
        "hd-walk_observer_hd1910_5000": Replay(
            "walk_observer_hd1910_5000/policy.onnx",
            "walk",
            5,
            "e3b90ac0e5359f91e14306b7e2143e0d5a1f4cd49cb256bca3fd71835250d895",
            group="hd",
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/walk_observer_hd1910_5000/policy.onnx",
        ),
        "hd-walk_observer_hd1910_823g_ft11000": Replay(
            "walk_observer_hd1910_823g_ft11000/policy.onnx",
            "walk",
            5,
            "21a3afdf6a120ad910227b5023e16456c263e1c73e38275ad52aca0e1bb8000f",
            group="hd",
            mass=0.823,
            source_url="https://raw.githubusercontent.com/Ley-WL/microduck-rl/4a4a34a5ab0bbef5b9229e7759abdac8030a149d/models/walk_observer_hd1910_823g_ft11000/policy.onnx",
        ),
    }
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a resource."""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require_download(path: Path, digest: str) -> Path:
    """Load a prepared asset with its recorded content identity."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the matching policy with --prepare."
        )
    if sha256_file(path) != digest:
        raise ValueError(
            f"Checksum mismatch for {path}. Run the matching policy with --prepare."
        )
    return path


def download(url: str, path: Path, digest: str) -> Path:
    """Publish a complete hash-verified download to the local cache."""
    if path.is_file() and sha256_file(path) == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = Request(url, headers={"User-Agent": "EmbodiChain MicroDuck replay"})
        with (
            urlopen(request, timeout=60) as response,
            NamedTemporaryFile(dir=path.parent, delete=False) as handle,
        ):
            temporary = Path(handle.name)
            shutil.copyfileobj(response, handle)
        if sha256_file(temporary) != digest:
            raise ValueError(f"Checksum mismatch for {url}")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def source_path(cache: Path, name: str, *, prepare: bool = False) -> Path:
    """Resolve or prepare a source checkout at the exact recorded commit."""
    repo, revision, paths = SOURCE_BRANCHES[name]
    path = cache / f"{name}-repo"
    url = f"https://github.com/{repo}.git"
    if not path.is_dir():
        if not prepare:
            raise FileNotFoundError(
                f"Missing {path}. Run the matching policy with --prepare."
            )
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temporary:
            checkout = Path(temporary)
            subprocess.run(["git", "init", "--quiet"], cwd=checkout, check=True)
            subprocess.run(
                ["git", "remote", "add", "origin", url], cwd=checkout, check=True
            )
            subprocess.run(
                [
                    "git",
                    "fetch",
                    "--quiet",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "origin",
                    revision,
                ],
                cwd=checkout,
                check=True,
            )
            subprocess.run(
                ["git", "sparse-checkout", "set", *paths], cwd=checkout, check=True
            )
            subprocess.run(
                ["git", "checkout", "--quiet", "--detach", revision],
                cwd=checkout,
                check=True,
            )
            try:
                checkout.rename(path)
            except OSError:
                if not path.is_dir():
                    raise
    current = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()
    remote = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=path, text=True
    ).strip()
    edited = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=path
    ).returncode
    if (
        current != revision
        or remote != url
        or edited
        or not all((path / p).exists() for p in paths)
    ):
        raise ValueError(
            f"{path} does not contain the clean, pinned source {repo}@{revision}. Use a fresh --cache."
        )
    return path


def fixture_path(
    task: str,
    source: Path,
    cache: Path,
    duration: float,
    seed: int,
    *,
    prepare: bool = False,
) -> Path:
    """Resolve or export the community release reset for one task and seed."""
    target = cache / "fixtures-v1" / f"{task}-{seed}"
    if (target / "profile.json").is_file():
        return target
    if not prepare:
        raise FileNotFoundError(f"Missing {target}. Run --prepare for {task}.")
    target.parent.mkdir(parents=True, exist_ok=True)
    # The release scene builder has an older Warp/MuJoCo stack than the
    # EmbodiChain World. Only assets and numeric state cross this boundary.
    env = os.environ.copy()
    executable = env.get("MICRODUCK_SCENE_PREPARATION_PYTHON", sys.executable)
    prep_path = env.get("MICRODUCK_SCENE_PREPARATION_PYTHONPATH")
    if prep_path is not None:
        env["PYTHONPATH"] = prep_path
    elif executable != sys.executable:
        env.pop("PYTHONPATH", None)
    with TemporaryDirectory(dir=target.parent) as folder:
        build = Path(folder) / "fixture"
        subprocess.run(
            [
                executable,
                "-m",
                "examples.learning.microduck_policies._fixture_export",
                task,
                str(source),
                str(build),
                str(duration),
                str(seed),
            ],
            env=env,
            cwd=Path(__file__).resolve().parents[3],
            check=True,
        )
        try:
            build.rename(target)
        except OSError:
            if not (target / "profile.json").is_file():
                raise
    return target


def actor_path(cache: Path, replay: Replay, *, prepare: bool = False) -> Path:
    """Resolve an ONNX actor by its source and content digest."""
    group = replay.model or replay.group
    if replay.group == "hd":
        tracked = cache / "hd-repo" / "models" / replay.file
        if tracked.is_file():
            return require_download(tracked, replay.sha256)
    path = cache / "models" / group / replay.file
    if prepare:
        return download(replay.url, path, replay.sha256)
    return require_download(path, replay.sha256)


def fallback_for(replay: Replay) -> Replay | None:
    """Select the matching gait for the lead-in and recovery of a one-shot."""
    if replay.group == "hd" and replay.motion in {"roll", "pick"}:
        name = (
            "hd-walk_observer_hd1910_823g_ft11000"
            if replay.mass
            else "hd-walk_observer_hd1910_5000"
        )
        return REPLAYS[name]
    if replay.motion == "roller-crouch":
        return REPLAYS["roller"]
    if replay.motion in {"pick", "roll", "kick-left", "kick-right", "jump"}:
        return WALK_HANDOFF
    return None


def load_script(path: Path) -> ModuleType:
    """Load a reset or actuator helper from a verified source checkout."""
    spec = importlib.util.spec_from_file_location("_microduck_release_helper", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

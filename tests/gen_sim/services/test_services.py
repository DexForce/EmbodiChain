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

"""Observable replacement, configuration, lifecycle and protocol contracts."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
from threading import Barrier
from types import SimpleNamespace
import pytest
from PIL import Image
from embodichain.gen_sim.services import (
    GenSimServices,
    GenSimServicesCfg,
    ServiceRegistry,
    ChatRequest,
    ChatResponse,
    ChatMessage,
    TextPart,
    ImagePart,
    ServiceConfigurationError,
    CapabilityError,
    SubmissionUnknown,
    GeometryRequest,
    ReconstructedObject,
    GeometryResult,
)
from embodichain.gen_sim.services.config import resolve_profile, load_services_config
from embodichain.gen_sim.services.compat import VisionFacade


class Chat:
    def __init__(self, text="ok"):
        self.text, self.closed = text, 0
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return ChatResponse(self.text)

    def close(self):
        self.closed += 1


def configured(adapter="test", roles=("task_interpretation",)):
    return GenSimServicesCfg(
        profiles={"chosen": {"adapter": adapter}},
        roles={role: "chosen" for role in roles},
    )


def test_vision_facade_preserves_order_of_multiple_reference_images(
    tmp_path: Path,
) -> None:
    client = Chat()
    reference = tmp_path / "source.png"
    candidates = tmp_path / "candidates.png"
    with GenSimServices(
        configured(roles=("scene_understanding",)),
        injected={"scene_understanding": client},
    ) as services:
        response = VisionFacade(services, "scene_understanding").complete_images(
            system_prompt="Review heading.",
            user_prompt="Reference first.",
            image_paths=(reference, candidates),
        )

    assert response == "ok"
    assert client.requests[0].messages[1].content == (
        TextPart("Reference first."),
        ImagePart(reference),
        ImagePart(candidates),
    )


def test_profiles_and_concurrent_runs_are_isolated():
    created = []
    registry = ServiceRegistry()

    def factory(profile):
        client = Chat(profile["model"])
        created.append(client)
        return client

    registry.register("test", factory, roles=("task_interpretation",))
    cfg = configured()
    cfg.profiles["chosen"]["model"] = "first"
    with GenSimServices(cfg, registry=registry) as first:
        cfg.profiles["chosen"]["model"] = "second"
        with GenSimServices(cfg, registry=registry) as second:

            def complete(run):
                return run.get("task_interpretation").complete(ChatRequest(())).text

            with ThreadPoolExecutor(max_workers=4) as pool:
                assert list(pool.map(complete, [first, second, first, second])) == [
                    "first",
                    "second",
                    "first",
                    "second",
                ]
    assert len(created) == 2
    assert [client.closed for client in created] == [1, 1]


def test_captures_isolate_concurrent_invocations_on_the_same_service_run():
    role = "task_interpretation"
    entered = Barrier(2)

    class ConcurrentChat(Chat):
        def complete(self, request: ChatRequest) -> ChatResponse:
            entered.wait(timeout=5)
            return ChatResponse("ok")

    def complete(run: GenSimServices, model: str) -> list[dict[str, object]]:
        with run.capture_records() as records:
            run.get(role).complete(ChatRequest((), model=model))
        return records

    with (
        GenSimServices(configured(), injected={role: ConcurrentChat()}) as run,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(complete, run, "first")
        second = pool.submit(complete, run, "second")
        first_records, second_records = first.result(), second.result()
        assert [record["model"] for record in first_records] == ["first"]
        assert [record["model"] for record in second_records] == ["second"]
        assert {record["model"] for record in run.records()} == {"first", "second"}


def test_borrowed_instances_bypass_configuration_and_are_not_closed():
    client = Chat()
    cfg = GenSimServicesCfg(
        profiles={
            "bad": {
                "adapter": "not_registered",
                "api_key_env": "MISSING_SERVICE_TEST_KEY",
            }
        },
        roles={"task_interpretation": "bad"},
    )
    with GenSimServices(cfg, injected={"task_interpretation": client}) as run:
        assert run.get("task_interpretation").complete(ChatRequest(())).text == "ok"
        assert run.selections()["task_interpretation"]["source"] == "injected"
    assert client.closed == 0


def test_partial_initialization_closes_owned_clients_on_failure():
    created = []
    registry = ServiceRegistry()

    def factory(profile):
        client = Chat()
        created.append(client)
        if profile.get("model") == "bad":

            def health():
                raise RuntimeError("unhealthy")

            client.check_health = health
        return client

    registry.register(
        "test", factory, roles=("task_interpretation", "scene_understanding")
    )
    cfg = configured(roles=("task_interpretation", "scene_understanding"))
    cfg.profiles["bad"] = {
        "adapter": "test",
        "model": "bad",
        "api_key": "hidden",
        "base_url": "http://internal",
    }
    cfg.roles["scene_understanding"] = "bad"
    with (
        pytest.raises(RuntimeError, match="unhealthy"),
        GenSimServices(cfg, registry=registry) as run,
        run.capture_records() as records,
    ):
        run.get("task_interpretation")
        run.get("scene_understanding")
    assert [client.closed for client in created] == [1, 1]
    assert records == [
        {
            "role": "scene_understanding",
            "operation": "initialize",
            "status": "failed",
            "error": "RuntimeError",
            "attempts": 0,
            "adapter": "test",
            "model": "bad",
            "source": "python",
        }
    ]


def test_role_capability_is_checked_before_factory():
    registry = ServiceRegistry()
    registry.register(
        "test",
        lambda _: pytest.fail("must not construct"),
        roles=("task_interpretation",),
    )
    with GenSimServices(
        configured(roles=("geometry_reconstruction",)), registry=registry
    ) as run:
        with pytest.raises(CapabilityError):
            run.get("geometry_reconstruction")


def test_explicit_environment_references_are_atomic_and_lazy(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text(
        "TEST_SERVICE_KEY=file-key\nTEST_SERVICE_MODEL=file-model\nOPENAI_BASE_URL=http://unrelated\n"
    )
    monkeypatch.setenv("EMBODICHAIN_ENV_FILE", str(path))
    monkeypatch.setenv("TEST_SERVICE_KEY", "process-key")
    profile = {
        "adapter": "test",
        "api_key_env": "TEST_SERVICE_KEY",
        "model": {"env": "TEST_SERVICE_MODEL"},
    }
    resolved = resolve_profile(profile)
    assert resolved["api_key"] == "process-key"
    assert resolved["model"] == "file-model"
    assert "base_url" not in resolved
    assert profile["api_key_env"] == "TEST_SERVICE_KEY"
    with GenSimServices(
        GenSimServicesCfg(
            profiles={"unused": {"adapter": "test", "api_key_env": "MISSING_KEY"}},
            roles={},
        )
    ):
        pass


def test_legacy_resolution_does_not_mix_key_and_endpoint_sources(tmp_path, monkeypatch):
    from embodichain.gen_sim.services import legacy

    path = tmp_path / ".env"
    path.write_text(
        "OPENAI_API_KEY=file-key\nOPENAI_BASE_URL=http://file/v1\nOPENAI_MODEL=file-model\nTASK_ENGINE_LLM_MODEL=task-model\n"
    )
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(legacy, "_GEN_SIM_ENV_PATH", path)
    monkeypatch.setattr(legacy, "_GEN_CONFIG_PATH", config)
    for key in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "LLM_URL",
        "TASK_ENGINE_LLM_MODEL",
        "ACTION_ENGINE_LLM_MODEL",
        "OPENAI_MODEL",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "process-key-with-no-endpoint")
    settings = legacy._load_llm_settings(model=None)
    assert (settings["api_key"], settings["base_url"], settings["model"]) == (
        "file-key",
        "http://file/v1",
        "task-model",
    )
    monkeypatch.setenv("OPENAI_MODEL", "process-model")
    assert legacy.instruction_model(None) == "process-model"
    assert legacy.instruction_model("explicit") == "explicit"


def test_json_configuration_is_opt_in(tmp_path, monkeypatch):
    from embodichain.gen_sim.services import config

    monkeypatch.delenv("EMBODICHAIN_MODEL_SERVICES_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty-home"))
    path = tmp_path / "gen_config.json"
    path.write_text(json.dumps({"llm": {}}))
    monkeypatch.setattr(config, "DEFAULT_JSON", path)
    assert load_services_config() is None
    path.write_text(
        json.dumps(
            {
                "model_services": {
                    "profiles": {"one": {"adapter": "test"}},
                    "roles": {"task_interpretation": "one"},
                }
            }
        )
    )
    assert load_services_config(path).roles == {"task_interpretation": "one"}


@pytest.mark.parametrize(
    ("bind_deepseek", "configure_deepseek", "model", "endpoint", "credential"),
    [
        (
            False,
            False,
            "original-model",
            "https://original.example/v1",
            "original-key",
        ),
        (
            False,
            True,
            "original-model",
            "https://original.example/v1",
            "original-key",
        ),
        (
            True,
            True,
            "deepseek-flash",
            "https://api.deepseek.com",
            "deepseek-key",
        ),
    ],
)
def test_shared_chat_profiles_use_their_own_credentials_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bind_deepseek: bool,
    configure_deepseek: bool,
    model: str,
    endpoint: str,
    credential: str,
) -> None:
    from embodichain.gen_sim.services.runtime import CHAT_ROLES

    root = Path(__file__).resolve().parents[3] / "embodichain/gen_sim/services"
    monkeypatch.setenv("EMBODICHAIN_ENV_FILE", str(tmp_path / "unused.env"))
    monkeypatch.setenv("OPENAI_API_KEY", "original-key")
    monkeypatch.setenv("OPENAI_MODEL", "original-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://original.example/v1")
    for name in ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    if configure_deepseek:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
        monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    cfg = load_services_config(root / "model_services.example.json")
    assert cfg is not None
    if bind_deepseek:
        for role in CHAT_ROLES:
            cfg.roles[role] = "deepseek"
    with GenSimServices(cfg) as services:
        for role in CHAT_ROLES:
            adapter = services.get(role)
            assert adapter.model == model
            assert adapter.base_url == endpoint
            assert adapter.api_key == credential
            assert adapter.options == (
                {"thinking": {"type": "disabled"}, "max_tokens": 16384}
                if bind_deepseek
                else {}
            )


@pytest.mark.parametrize(
    ("model", "base_url", "options"),
    [
        ("mimo-test", "http://test/v1", {}),
        (
            "deepseek-flash",
            "https://api.deepseek.com",
            {"thinking": {"type": "disabled"}, "max_tokens": 16384},
        ),
    ],
)
def test_multimodal_order_and_provider_options_stay_in_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    base_url: str,
    options: dict[str, object],
) -> None:
    from embodichain.gen_sim.services.adapters import chat

    image = tmp_path / "view.png"
    Image.new("RGB", (2, 3)).save(image)
    captured = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def urlopen(request, **kwargs):
        captured.append(request)
        return Response()

    monkeypatch.setattr(chat, "urlopen", urlopen)
    adapter = chat.ChatCompletionsAdapter(
        model=model, api_key="secret", base_url=base_url, options=options
    )
    adapter.complete(
        ChatRequest(
            (
                ChatMessage(
                    "user",
                    (
                        TextPart("front"),
                        ImagePart(image),
                        TextPart("back"),
                        ImagePart(image),
                    ),
                ),
            )
        )
    )
    assert captured[0].full_url == base_url + "/chat/completions"
    assert captured[0].get_header("Authorization") == "Bearer secret"
    payload = json.loads(captured[0].data)
    assert payload["model"] == model
    parts = payload["messages"][0]["content"]
    assert [part["type"] for part in parts] == [
        "text",
        "image_url",
        "text",
        "image_url",
    ]
    assert [parts[0]["text"], parts[2]["text"]] == ["front", "back"]
    assert payload["thinking"] == {"type": "disabled"}
    for key, value in options.items():
        assert payload[key] == value


def test_openai_compatible_chat_can_omit_authentication(monkeypatch):
    from embodichain.gen_sim.services.adapters import chat

    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return b'{"choices":[{"message":{"content":"ok"}}]}'

    def urlopen(request, **_):
        requests.append(request)
        return Response()

    monkeypatch.setattr(chat, "urlopen", urlopen)
    cfg = GenSimServicesCfg(
        profiles={
            "local": {
                "adapter": "openai_compatible",
                "model": "local-model",
                "base_url": "http://localhost/v1",
            }
        },
        roles={"task_interpretation": "local"},
    )
    with GenSimServices(cfg) as services:
        result = services.get("task_interpretation").complete(ChatRequest(()))
    assert result.text == "ok"
    assert requests[0].get_header("Authorization") is None


def test_selected_adapter_entry_point_is_loaded_lazily(monkeypatch):
    from embodichain.gen_sim.services import runtime

    loaded = []

    class EntryPoint:
        def __init__(self, name):
            self.name = name

        def load(self):
            loaded.append(self.name)
            if self.name == "unused":
                pytest.fail("unselected adapter must not be imported")

            def register(registry):
                registry.register(
                    "plugin_chat",
                    lambda _: Chat("plugin"),
                    roles=("task_interpretation",),
                )

            return register

    monkeypatch.setattr(
        runtime,
        "entry_points",
        lambda **_: [EntryPoint("plugin_chat"), EntryPoint("unused")],
    )
    with GenSimServices(configured("plugin_chat")) as services:
        result = services.get("task_interpretation").complete(ChatRequest(()))
    assert result.text == "plugin"
    assert loaded == ["plugin_chat"]


def test_records_count_transport_attempts_without_leaking_credentials(monkeypatch):
    from urllib.error import HTTPError
    from embodichain.gen_sim.services.adapters import chat

    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return b'{"choices":[{"message":{"content":"ok"}}]}'

    def urlopen(request, **kwargs):
        calls.append(request)
        if len(calls) == 1:
            raise HTTPError("http://private", 503, "SECRET", {}, None)
        return Response()

    monkeypatch.setattr(chat, "urlopen", urlopen)
    cfg = GenSimServicesCfg(
        profiles={
            "chat": {
                "adapter": "openai_compatible",
                "model": "model",
                "api_key": "SECRET",
                "base_url": "http://private",
                "max_attempts": 2,
            }
        },
        roles={"task_interpretation": "chat"},
    )
    with GenSimServices(cfg) as run:
        run.get("task_interpretation").complete(ChatRequest(()))
        records = run.records()
    assert len(calls) == 2
    assert records[0]["attempts"] == 2
    assert "SECRET" not in json.dumps(records)
    assert "http://private" not in json.dumps(records)


@pytest.mark.parametrize("kind", ["image", "geometry", "articulation"])
def test_uncertain_generation_submissions_are_never_retried(tmp_path, kind):
    import requests
    from embodichain.gen_sim.services.adapters.normalized import (
        ImageAdapter,
        GeometryAdapter,
        ArticulationAdapter,
    )

    image = tmp_path / "input.png"
    Image.new("RGB", (2, 2)).save(image)

    class Session:
        calls = 0

        def post(self, *args, **kwargs):
            self.calls += 1
            raise requests.Timeout("credential or provider details")

        def close(self):
            pass

    session = Session()
    kwargs = dict(
        base_url="http://test",
        timeout_s=1,
        max_attempts=3,
        health_path="/health",
        session=session,
    )
    if kind == "image":
        client = ImageAdapter(**kwargs, generate_image_by_prompt_path="/generate")
        invoke = lambda: client.generate_image_by_prompt(
            prompt="test", output_path=tmp_path / "output.png"
        )
    elif kind == "geometry":
        client = GeometryAdapter(**kwargs, generate_objects_path="/generate")
        invoke = lambda: client.generate_objects(
            image_path=image, object_masks=[("one", image)], output_root=tmp_path
        )
    else:
        client = ArticulationAdapter(**kwargs, generate_path="/generate")
        invoke = lambda: client.generate_articulated_object(
            prompt="test", image_path=image
        )
    with pytest.raises(SubmissionUnknown):
        invoke()
    assert session.calls == 1


@pytest.mark.parametrize(
    ("outcomes", "error_code"),
    [
        (("timeout", "timeout"), "timeout"),
        (("transport", "transport"), "transport"),
        (("timeout", "malformed"), "response"),
    ],
    ids=["timeout", "transport", "malformed-after-retry"],
)
def test_articulation_generation_records_health_failure(
    tmp_path: Path, outcomes: tuple[str, ...], error_code: str
) -> None:
    import requests

    from embodichain.gen_sim.asset_engine.pipeline._generation import (
        generate_articulation,
    )
    from embodichain.gen_sim.services import (
        ServiceResponseError,
        ServiceTimeout,
        ServiceTransportError,
    )
    from embodichain.gen_sim.services.adapters.normalized import ArticulationAdapter

    class Session:
        def __init__(self) -> None:
            self.urls: list[str] = []

        def get(self, url: str, **kwargs: object) -> SimpleNamespace:
            outcome = outcomes[len(self.urls)]
            self.urls.append(url)
            if outcome == "timeout":
                raise requests.Timeout("provider timeout")
            if outcome == "transport":
                raise requests.ConnectionError("provider unavailable")
            return SimpleNamespace(content=b"[]", raise_for_status=lambda: None)

    role = "articulated_generation"
    session = Session()
    adapter = ArticulationAdapter(
        base_url="http://test",
        timeout_s=1,
        max_attempts=2,
        health_path="/health",
        generate_path="/generate",
        session=session,
    )
    error_type = {
        "timeout": ServiceTimeout,
        "transport": ServiceTransportError,
        "response": ServiceResponseError,
    }[error_code]
    output = tmp_path / "run"
    with (
        GenSimServices(configured(roles=(role,)), injected={role: adapter}) as run,
        pytest.raises(error_type) as error,
    ):
        generate_articulation("a hinged box", output, services=run)

    assert session.urls == ["http://test/health", "http://test/health"]
    if error_code != "response":
        assert error.value.attempts == len(session.urls)
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error"] == error_code
    assert not (output / "asset.usdc").exists()
    (record,) = json.loads((output / "service_calls.json").read_text())["calls"]
    assert record["operation"] == "initialize"
    assert record["status"] == "failed"
    assert record["error"] == error_code
    assert record["attempts"] == len(session.urls)


@pytest.mark.parametrize("interrupt", [False, True], ids=["failed", "interrupted"])
def test_articulation_records_submitted_id_after_polling_failure(
    tmp_path: Path, interrupt: bool
) -> None:
    from embodichain.gen_sim.services import ArticulationRequest, ServiceResponseError
    from embodichain.gen_sim.services.adapters.normalized import ArticulationAdapter

    request_id = "accepted-articulation"

    def response(payload: dict[str, object]) -> SimpleNamespace:
        return SimpleNamespace(
            content=json.dumps(payload).encode(), raise_for_status=lambda: None
        )

    class Session:
        posts = 0

        def post(self, url: str, **kwargs: object) -> SimpleNamespace:
            self.posts += 1
            return response({"request_id": request_id})

        def get(self, url: str, **kwargs: object) -> SimpleNamespace:
            if url.endswith("/health"):
                return response({"ok": True})
            assert url.endswith(f"/tasks/{request_id}")
            if interrupt:
                raise KeyboardInterrupt
            return response({"status": "failed", "error": "provider diagnostic"})

    role = "articulated_generation"
    session = Session()
    adapter = ArticulationAdapter(
        base_url="http://test",
        timeout_s=1,
        max_attempts=3,
        health_path="/health",
        generate_path="/generate",
        session=session,
    )
    expected = KeyboardInterrupt if interrupt else ServiceResponseError
    with (
        GenSimServices(configured(roles=(role,)), injected={role: adapter}) as run,
        run.capture_records() as records,
        pytest.raises(expected),
    ):
        run.get(role).generate(
            ArticulationRequest("a hinged box", tmp_path / "box.usdc")
        )

    (record,) = records
    assert session.posts == 1
    assert record["request_id"] == request_id
    assert record["status"] == "failed"
    assert not record["artifacts"]


def test_contract_import_has_no_configuration_or_provider_side_effects():
    script = "from embodichain.gen_sim.services import ChatRequest, ChatService; import sys; assert not any(name in sys.modules for name in ('torch', 'openai', 'requests', 'bpy', 'embodichain.lab.sim'))"
    result = subprocess.run(
        [sys.executable, "-c", script], text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr


def test_services_never_import_business_engines():
    import ast

    root = Path(__file__).parents[3] / "embodichain/gen_sim/services"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(
                    (
                        "embodichain.gen_sim.task_engine",
                        "embodichain.gen_sim.scene_engine",
                        "embodichain.gen_sim.asset_engine",
                        "embodichain.lab",
                        "bpy",
                    )
                ), path


def test_registered_chat_runs_image_task_without_provider_credentials(tmp_path):
    from embodichain.gen_sim.task_engine.image_planning import (
        generate_semantic_task_graph_from_image,
    )

    fixture = json.loads(
        (
            Path(__file__).parents[1] / "task_engine/data/semantic_graph_contract.json"
        ).read_text()
    )
    step = fixture["candidate"]["draft"]["steps"][0]
    step.update(task_type="E1", relation="inside", orientation_goal="none")
    step["object"]["reference"] = "red cup"
    step["target"] = dict(step["object"], reference="tray")
    intent = {"steps": [step]}
    grounding = {
        "objects": [
            {"id": "red_cup", "description": "red cup", "bbox": [200, 400, 400, 800]},
            {"id": "tray", "description": "tray", "bbox": [500, 200, 900, 600]},
        ],
        "bindings": {"step_01.object": ["red_cup"], "step_01.target": ["tray"]},
    }

    for entity in grounding["objects"]:
        entity["provenance"] = "observed"
    plan = {
        "nodes": [
            {
                "id": "pick",
                "step_id": "step_01",
                "call": {"kind": "pick", "object": "red_cup", "resources": {}},
                "depends_on": [],
                "semantic": {
                    "object": "red_cup",
                    "reference": "tray",
                    "relation": "inside",
                    "intent": {"relation": "inside"},
                },
            },
            {
                "id": "place",
                "step_id": "step_01",
                "call": {
                    "kind": "place",
                    "object": "red_cup",
                    "inside": "cup_in_tray",
                    "resources": {},
                },
                "depends_on": ["pick"],
                "semantic": {
                    "object": "red_cup",
                    "reference": "tray",
                    "relation": "inside",
                    "intent": {"relation": "inside"},
                },
            },
        ],
        "requirements": [
            {
                "id": "placement",
                "quote": "place the red cup in the tray",
                "node_ids": ["pick", "place"],
            }
        ],
    }

    class IndependentChat:
        def complete(self, request):
            value = (
                intent
                if request.schema is not None
                else (
                    grounding
                    if any(
                        isinstance(part, ImagePart)
                        for message in request.messages
                        for part in message.content
                    )
                    else plan
                )
            )
            return ChatResponse(
                json.dumps(value),
                structured=value if request.schema is not None else None,
            )

    registry = ServiceRegistry()
    registry.register(
        "independent",
        lambda _: IndependentChat(),
        roles=("task_interpretation", "task_image_grounding", "task_semantic_planning"),
    )
    image = tmp_path / "image.png"
    Image.new("RGB", (100, 80)).save(image)
    cfg = configured(
        "independent",
        roles=("task_interpretation", "task_image_grounding", "task_semantic_planning"),
    )
    with GenSimServices(cfg, registry=registry) as run:
        result = generate_semantic_task_graph_from_image(
            image, "place the red cup in the tray", services=run
        )
        assert result["image_grounding"]["bindings"] == grounding["bindings"]
        assert result["semantic_task_graph"]["nodes"][1]["call"]["kind"] == "place"
        assert {record["role"] for record in run.records()} == {
            "task_interpretation",
            "task_image_grounding",
            "task_semantic_planning",
        }


def test_registered_services_run_scene_stages_with_canonical_geometry(
    tmp_path, monkeypatch
):
    from embodichain.gen_sim.scene_engine.pipeline import api
    from embodichain.gen_sim.scene_engine.core.scene import Scene
    from embodichain.gen_sim.scene_engine.core.scene_object import SceneObject
    from embodichain.gen_sim.scene_engine.core.scene_graph import (
        SceneGraph,
        SceneGraphNode,
    )
    from embodichain.gen_sim.services import SegmentationResult

    image = tmp_path / "image.png"
    Image.new("RGB", (10, 8)).save(image)
    scene = Scene(
        objects=[
            SceneObject(
                id="table",
                kind="table",
                category="table",
                name="table",
                description="table",
            )
        ]
    )
    graph = SceneGraph(nodes=[SceneGraphNode(object_id="table", parent_id=None)])

    class IndependentGeometry:
        def reconstruct(self, request):
            path = request.output_root / "table.glb"
            path.write_bytes(b"glTF-test")
            return GeometryResult(
                (
                    ReconstructedObject(
                        "table",
                        path,
                        (1.0, 2.0, 3.0),
                        (0.0, 0.0, 0.0, 1.0),
                        (1.0, 1.0, 1.0),
                    ),
                )
            )

    class IndependentSegmentation:
        def segment(self, request):
            return SegmentationResult((), (10, 8))

    registry = ServiceRegistry()
    registry.register("chat", lambda _: Chat(), roles=("scene_understanding",))
    registry.register(
        "geometry", lambda _: IndependentGeometry(), roles=("geometry_reconstruction",)
    )
    registry.register(
        "segmentation",
        lambda _: IndependentSegmentation(),
        roles=("image_segmentation",),
    )
    cfg = GenSimServicesCfg(
        profiles={
            name: {"adapter": name} for name in ("chat", "geometry", "segmentation")
        },
        roles={
            "scene_understanding": "chat",
            "geometry_reconstruction": "geometry",
            "image_segmentation": "segmentation",
        },
    )

    def understand(**kwargs):
        assert (
            kwargs["vlm_client"].complete(
                system_prompt="scene", user_prompt="describe", image_path=image
            )
            == "ok"
        )
        assert (
            kwargs["image_segmentation_client"].segment_single_object(
                image_path=image, prompt="table"
            )
            == []
        )
        return scene, graph

    def refine(**kwargs):
        # Asset physics resolves its role from the run, not from a client.
        assert kwargs["services"] is run
        result = kwargs["geometry_generation_client"].reconstruct(
            GeometryRequest(image, (("table", image),), tmp_path)
        )
        assert result.objects[0].quaternion_xyzw == (0.0, 0.0, 0.0, 1.0)
        assert result.objects[0].position == (1.0, 2.0, 3.0)
        return kwargs["scene"]

    monkeypatch.setattr(api, "understand_scene", understand)
    monkeypatch.setattr(api, "generate_scene_and_refine", refine)
    monkeypatch.setattr(
        api, "_export_materialization", lambda **kwargs: kwargs["scene"]
    )
    with GenSimServices(cfg, registry=registry) as run:
        blueprint = api.analyze_image(image, tmp_path, services=run)
        original = blueprint.scene.to_dict()
        api.materialize_blueprint(blueprint, services=run)
        assert blueprint.scene.to_dict() == original
        assert {record["role"] for record in run.records()} == {
            "scene_understanding",
            "geometry_reconstruction",
            "image_segmentation",
        }


def test_legacy_public_client_uses_same_transport_and_response_contract(tmp_path):
    from embodichain.gen_sim.scene_engine.clients.geometry_generation import (
        GeometryGenerationClient,
    )

    class Response:
        content = b"glTF-test"

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "ok": True,
                "result": {
                    "objects": [
                        {
                            "name": "one",
                            "mesh": "/one.glb",
                            "rotation_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                            "translation": [1.0, 2.0, 3.0],
                            "scale": [2.0, 2.0, 2.0],
                        }
                    ]
                },
            }

    class Session:
        def post(self, *args, **kwargs):
            return Response()

        def get(self, *args, **kwargs):
            return Response()

        def close(self):
            pass

    image = tmp_path / "input.png"
    Image.new("RGB", (2, 2)).save(image)
    client = GeometryGenerationClient(
        base_url="http://test",
        timeout_s=1,
        max_attempts=1,
        health_path="/health",
        generate_objects_path="/objects",
        session=Session(),
    )
    request = GeometryRequest(image, (("one", image),), tmp_path)
    result = client.reconstruct(request)
    assert result.objects[0].quaternion_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert result.objects[0].position == (1.0, 2.0, 3.0)
    _, original = client.generate_objects(
        image_path=image, object_masks=[("one", image)], output_root=tmp_path
    )
    assert original[0]["rotation_quaternion_wxyz"] == [1.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("configured", "result_declaration", "object_declaration", "expected", "source"),
    [
        (None, None, None, (0.5, 0.5, 0.5, 0.5), "default"),
        ("glb_column", None, None, (0.5, 0.5, 0.5, 0.5), "configuration"),
        (
            "sam3d_row_conjugated",
            None,
            None,
            (-0.5, -0.5, -0.5, 0.5),
            "configuration",
        ),
        (
            "glb_column",
            "sam3d_row_conjugated",
            None,
            (-0.5, -0.5, -0.5, 0.5),
            "response_result",
        ),
        (
            "sam3d_row_conjugated",
            "sam3d_row_conjugated",
            "glb_column",
            (0.5, 0.5, 0.5, 0.5),
            "response_object",
        ),
    ],
)
def test_legacy_geometry_pose_conventions_preserve_translation_scale_and_wire_audit(
    tmp_path: Path,
    configured: str | None,
    result_declaration: str | None,
    object_declaration: str | None,
    expected: tuple[float, float, float, float],
    source: str,
) -> None:
    from embodichain.gen_sim.services.adapters.geometry_generation import (
        _parse_objects_response,
    )
    from embodichain.gen_sim.services.adapters.normalized import (
        GeometryAdapter,
        geometry_result,
    )

    raw_object = {
        "name": "cabinet",
        "mesh": "/cabinet.glb",
        "rotation_quaternion_wxyz": [0.5, 0.5, 0.5, 0.5],
        "translation": [1.0, 2.0, 3.0],
        "scale": [2.0, 3.0, 4.0],
        "pose_coordinate_system": "glb_y_up",
    }
    raw = {"ok": True, "result": {"objects": [raw_object]}}
    if result_declaration is not None:
        raw["result"]["pose_convention"] = result_declaration
    if object_declaration is not None:
        raw_object["pose_convention"] = object_declaration
    original = json.loads(json.dumps(raw))
    client = GeometryAdapter(
        base_url="http://unused",
        timeout_s=1,
        max_attempts=1,
        health_path="/health",
        generate_objects_path="/objects",
        pose_convention=configured,
    )
    client.generate_objects = lambda **_: (
        raw,
        _parse_objects_response(raw, object_ids=["cabinet"]),
    )
    try:
        result = geometry_result(
            client,
            GeometryRequest(tmp_path / "image.png", (("cabinet", tmp_path),), tmp_path),
        )
    finally:
        client.close()
    obj = result.objects[0]

    assert obj.quaternion_xyzw == expected
    assert obj.position == (1.0, 2.0, 3.0)
    assert obj.scale == (2.0, 3.0, 4.0)
    assert obj.source_quaternion_wxyz == (0.5, 0.5, 0.5, 0.5)
    assert obj.pose_coordinate_system == "glb_y_up"
    assert obj.pose_convention == (
        object_declaration or result_declaration or configured or "glb_column"
    )
    assert obj.pose_convention_source == source
    assert json.loads(result.audit_path.read_text()) == original == raw


@pytest.mark.parametrize(
    ("field", "declaration"),
    [("pose_convention", "unknown"), ("pose_coordinate_system", "camera_z_up")],
)
def test_legacy_geometry_rejects_unknown_pose_declarations(
    tmp_path: Path, field: str, declaration: str
) -> None:
    from embodichain.gen_sim.services import ServiceResponseError
    from embodichain.gen_sim.services.adapters.geometry_generation import (
        _parse_objects_response,
    )
    from embodichain.gen_sim.services.adapters.normalized import geometry_result

    raw = {
        "ok": True,
        "result": {
            "objects": [
                {
                    "name": "cabinet",
                    "mesh": "/cabinet.glb",
                    "rotation_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "translation": [1.0, 2.0, 3.0],
                    "scale": [2.0, 3.0, 4.0],
                    field: declaration,
                }
            ]
        },
    }
    client = SimpleNamespace(
        generate_objects=lambda **_: (
            raw,
            _parse_objects_response(raw, object_ids=["cabinet"]),
        )
    )

    with pytest.raises(ServiceResponseError, match=field):
        geometry_result(
            client,
            GeometryRequest(tmp_path / "image.png", (("cabinet", tmp_path),), tmp_path),
        )
    assert (
        json.loads((tmp_path / "geometry_generation_response.json").read_text()) == raw
    )


def test_geometry_profile_and_legacy_env_resolve_pose_convention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.gen_sim.services.adapters import geometry_generation
    from embodichain.gen_sim.services.runtime import _http_adapter

    env_key = "SCENE_ENGINE_GEOMETRY_GENERATION_POSE_CONVENTION"
    monkeypatch.setattr(
        geometry_generation,
        "read_scene_engine_env_values",
        lambda *_: {
            "SCENE_ENGINE_GEOMETRY_GENERATION_BASE_URL": "http://unused",
            "SCENE_ENGINE_GEOMETRY_GENERATION_TIMEOUT_S": "1",
            "SCENE_ENGINE_GEOMETRY_GENERATION_MAX_ATTEMPTS": "1",
            "SCENE_ENGINE_GEOMETRY_GENERATION_HEALTH_PATH": "/health",
            "SCENE_ENGINE_GEOMETRY_GENERATION_OBJECTS_PATH": "/objects",
        },
    )
    monkeypatch.setattr(
        geometry_generation, "_load_local_env", lambda: {env_key: "glb_column"}
    )
    monkeypatch.setenv(env_key, "sam3d_row_conjugated")
    cfg = geometry_generation._load_dotenv_config()
    assert cfg["pose_convention"] == "sam3d_row_conjugated"

    client = _http_adapter(
        "geometry_reconstruction",
        {
            "base_url": "http://unused",
            "timeout_s": 1,
            "max_attempts": 1,
            "options": {
                "health_path": "/health",
                "generate_objects_path": "/objects",
                "pose_convention": cfg["pose_convention"],
            },
        },
    )
    try:
        assert client.pose_convention == "sam3d_row_conjugated"
        assert client.pose_convention_source == "configuration"
    finally:
        client.close()
    monkeypatch.delenv(env_key)
    assert geometry_generation._load_dotenv_config()["pose_convention"] == "glb_column"
    monkeypatch.setenv(env_key, "unknown")
    with pytest.raises(ValueError, match="pose_convention"):
        geometry_generation.GeometryGenerationClient.from_dotenv()


def test_closed_run_rejects_use_and_cannot_write_into_sealed_bundle(tmp_path):
    client = Chat()
    run = GenSimServices(configured(), injected={"task_interpretation": client})
    service = run.get("task_interpretation")
    run.close()
    from embodichain.gen_sim.services import ServiceError
    from embodichain.gen_sim.services.runtime import validate_service_record_destination

    with pytest.raises(ServiceError, match="closed"):
        service.complete(ChatRequest(()))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "integration_fingerprint.json").write_text("{}")
    with pytest.raises(ServiceConfigurationError, match="sealed"):
        validate_service_record_destination(bundle / "fresh" / "service_calls.json")
    assert not (bundle / "fresh").exists()
    with pytest.raises(ServiceConfigurationError, match="sealed"):
        run.write_records(bundle / "service_calls.json")


@pytest.mark.parametrize(
    "outcome", ["succeeded", "poll_failure", "download_failure", "malformed_response"]
)
def test_geometry_job_records_request_id_without_resubmitting(tmp_path, outcome):
    from embodichain.gen_sim.services.adapters.normalized import GeometryAdapter
    from embodichain.gen_sim.services import ServiceResponseError

    image = tmp_path / "input.png"
    Image.new("RGB", (2, 2)).save(image)

    class Response:
        def __init__(self, payload, content=b""):
            self.payload = payload
            self.content = content

        def raise_for_status(self):
            pass

        def json(self):
            if self.payload is None:
                raise ValueError("malformed task JSON")
            return self.payload

    class Session:
        posts = 0

        def post(self, *args, **kwargs):
            self.posts += 1
            if outcome == "malformed_response":
                return Response({"unexpected": True})
            return Response({"status": "waiting", "request_id": "accepted"})

        def get(self, url, **kwargs):
            if url.endswith("/health"):
                return Response({"ok": True})
            if url.endswith("/tasks/accepted"):
                if outcome == "poll_failure":
                    return Response(None)
                return Response(
                    {
                        "status": "succeeded",
                        "ok": True,
                        "result": {
                            "objects": [
                                {
                                    "name": "one",
                                    "mesh": "/one.glb",
                                    "rotation_quaternion_wxyz": [1, 0, 0, 0],
                                    "translation": [0, 0, 0],
                                    "scale": [1, 1, 1],
                                }
                            ]
                        },
                    }
                )
            assert url.endswith("/one.glb")
            return Response(
                {}, b"invalid" if outcome == "download_failure" else b"glTF"
            )

        def close(self):
            pass

    session = Session()
    client = GeometryAdapter(
        base_url="http://test",
        timeout_s=1,
        max_attempts=4,
        health_path="/health",
        generate_objects_path="/objects",
        session=session,
    )
    role = "geometry_reconstruction"
    with GenSimServices(configured(roles=(role,)), injected={role: client}) as run:
        geometry = run.get(role)
        request = GeometryRequest(image, (("one", image),), tmp_path)
        if outcome == "succeeded":
            assert geometry.reconstruct(request).objects[0].mesh_path.is_file()
        else:
            expected = (
                SubmissionUnknown if outcome == "poll_failure" else ServiceResponseError
            )
            with pytest.raises(expected):
                geometry.reconstruct(request)
        (record,) = run.records()

    assert record["status"] == ("succeeded" if outcome == "succeeded" else "failed")
    assert record.get("request_id") == (
        None if outcome == "malformed_response" else "accepted"
    )
    assert session.posts == 1


def test_legacy_run_and_simready_imports_do_not_initialize_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EMBODICHAIN_MODEL_SERVICES_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty-home"))
    script = "from embodichain.gen_sim.services import GenSimServices; import sys; run = GenSimServices(); run.close(); assert 'torch' not in sys.modules; import embodichain.gen_sim.asset_engine.utils.simready_utils as module; assert not hasattr(module, 'client'); assert not hasattr(module, 'DEPLOYMENT')"
    result = subprocess.run(
        [sys.executable, "-c", script], text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr


def test_shared_owned_instance_closes_once_and_model_lookup_needs_no_credentials(
    monkeypatch,
):
    shared = Chat()
    registry = ServiceRegistry()
    registry.register(
        "shared", lambda _: shared, roles=("task_interpretation", "graph_localization")
    )
    cfg = configured("shared", roles=("task_interpretation", "graph_localization"))
    with GenSimServices(cfg, registry=registry) as run:
        run.get("task_interpretation")
        run.get("graph_localization")
    assert shared.closed == 1
    monkeypatch.setenv("MODEL_ONLY_TEST", "selected-model")
    cfg.profiles["chosen"].update(
        model={"env": "MODEL_ONLY_TEST"}, api_key_env="MISSING_KEY"
    )
    with GenSimServices(cfg, registry=registry) as run:
        assert run.model("task_interpretation") == "selected-model"


@pytest.mark.parametrize("selection", ["env", "xdg", "home", "explicit"])
def test_external_discovery_precedence_and_python_override(
    tmp_path, monkeypatch, selection
):
    from embodichain.gen_sim.services import config

    monkeypatch.delenv("EMBODICHAIN_MODEL_SERVICES_CONFIG", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    def write(path, model):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "model_services": {
                        "profiles": {"one": {"adapter": "test", "model": model}},
                        "roles": {"task_interpretation": "one"},
                    }
                }
            )
        )
        return path

    bundled = write(tmp_path / "bundled.json", "bundled")
    monkeypatch.setattr(config, "DEFAULT_JSON", bundled)
    user = write(tmp_path / "xdg/embodichain/model_services.json", "xdg")
    write(tmp_path / "home/.config/embodichain/model_services.json", "home")
    explicit = write(tmp_path / "explicit.json", "explicit")
    if selection in {"env", "explicit"}:
        monkeypatch.setenv("EMBODICHAIN_MODEL_SERVICES_CONFIG", str(explicit))
    elif selection == "home":
        monkeypatch.delenv("XDG_CONFIG_HOME")
    with GenSimServices() as run:
        assert (
            run.model("task_interpretation")
            == {
                "env": "explicit",
                "explicit": "explicit",
                "xdg": "xdg",
                "home": "home",
            }[selection]
        )
    if selection == "explicit":
        assert load_services_config(bundled).profiles["one"]["model"] == "bundled"
    if selection == "explicit":
        from ..task_engine.test_image_planning import _fixture
        from embodichain.gen_sim.task_engine import TaskAgent

        step, _, _ = _fixture()
        monkeypatch.setenv(
            "EMBODICHAIN_MODEL_SERVICES_CONFIG", str(tmp_path / "missing")
        )
        with GenSimServices(
            configured(), injected={"task_interpretation": Chat()}
        ) as run:
            assert run.get("task_interpretation").complete(ChatRequest(())).text == "ok"
            result = TaskAgent(
                services=run, caller=lambda **_: {"steps": [step]}
            ).generate("priority", "执行测试任务", candidate_count=1)
            assert (
                result["candidates"][0]["draft"]["steps"][0]["object"]["reference"]
                == "source"
            )


@pytest.mark.parametrize(
    "content", [None, "not json", "[]", "{}", '{"model_services":null}']
)
def test_selected_external_config_fails_without_provider_fallback(
    tmp_path, monkeypatch, content
):
    path = tmp_path / "selected.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setenv("EMBODICHAIN_MODEL_SERVICES_CONFIG", str(path))
    with pytest.raises(ServiceConfigurationError):
        GenSimServices()


def test_invalid_default_user_file_is_not_ignored(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBODICHAIN_MODEL_SERVICES_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    p = tmp_path / "embodichain/model_services.json"
    p.parent.mkdir()
    p.write_text("{}")
    with pytest.raises(ServiceConfigurationError):
        load_services_config()


@pytest.mark.parametrize(
    "mesh_url,redirect,authorized",
    [
        ("/mesh.glb", None, [True]),
        ("http://service.test:80/mesh.glb", None, [True]),
        ("http://files.test/mesh.glb", None, [False]),
        ("http://service.test:8080/mesh.glb", None, [False]),
        ("/mesh.glb", "http://files.test/mesh.glb", [True, False]),
        ("/mesh.glb", "https://service.test/mesh.glb", [True, False]),
        ("/mesh.glb", "/download.glb", [True, True]),
    ],
)
def test_geometry_download_keeps_profile_key_on_service_origin(
    tmp_path, mesh_url, redirect, authorized
):
    import io
    import requests
    from embodichain.gen_sim.services.runtime import _http_adapter

    observed = []

    class Transport(requests.adapters.BaseAdapter):
        def send(self, request, **kwargs):
            observed.append(request.headers.get("Authorization"))
            response = requests.Response()
            response.status_code = 302 if redirect and len(observed) == 1 else 200
            if response.status_code == 302:
                response.headers["Location"] = redirect
            response._content = b"glTFtest"
            response.raw = io.BytesIO(response._content)
            response.url, response.request = request.url, request
            return response

        def close(self):
            pass

    client = _http_adapter(
        "geometry_reconstruction",
        {
            "base_url": "http://service.test",
            "api_key": "test-service-token",
            "timeout_s": 1,
            "max_attempts": 1,
            "options": {"health_path": "/health", "generate_objects_path": "/objects"},
        },
    )
    client._session.trust_env = False
    transport = Transport()
    client._session.mount("http://", transport)
    client._session.mount("https://", transport)
    try:
        client._download_glb(mesh_url, tmp_path / "mesh.glb")
        assert observed == [
            "Bearer test-service-token" if value else None for value in authorized
        ]
        assert (tmp_path / "mesh.glb").read_bytes() == b"glTFtest"
    finally:
        client.close()

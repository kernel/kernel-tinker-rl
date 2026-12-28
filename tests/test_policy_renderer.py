import json
from unittest.mock import AsyncMock, Mock

import pytest
from tinker_cookbook import checkpoint_utils
from tml_renderers import renderers

from core.env import BrowserReplDatasetBuilder
from examples import get_env
from scripts.evaluate import CLIConfig


@pytest.fixture(autouse=True)
def kernel(monkeypatch):
    client = Mock()
    client.browser_pools.acquire = AsyncMock(side_effect=AssertionError("Unexpected acquisition"))
    monkeypatch.setattr("core.env.AsyncKernel", lambda: client)
    return client


def build_dataset(**overrides):
    cfg = CLIConfig(**overrides)
    env = get_env(cfg.env)
    return BrowserReplDatasetBuilder(
        env_name=env.name,
        system_prompt=env.system_prompt,
        evaluation_criteria=env.evaluation_criteria,
        task_file=env.task_file,
        model_name=cfg.model_name,
        renderer_name=cfg.renderer_name,
        pool_name="unused",
        batch_size=1,
        group_size=1,
        max_tasks=1,
        webjudge_model=None,
    )


async def test_default_agent_auth_initial_observation_without_browser(kernel):
    builder = build_dataset()
    dataset, _ = await builder()
    (group,) = dataset.get_batch(0)
    try:
        (env,) = await group.make_envs()
        observation, stop = await env.initial_observation()
        renderer = builder.get_renderer()
        assert renderer == renderers.Qwen35.disable_thinking()
        assert stop == renderer.stop()
        assert "browser_repl" in renderer.tokenizer.decode(observation.to_ints())
        metadata = {}
        checkpoint_utils.add_renderer_to_user_metadata(metadata, renderer)
        assert renderers.from_config(json.loads(metadata["renderer_config"])) == renderer
    finally:
        await group.cleanup()
    kernel.browser_pools.acquire.assert_not_called()


@pytest.mark.parametrize("renderer_name", ["default", "tml_v0"])
def test_inkling_uses_model_specific_renderer(renderer_name):
    builder = build_dataset(
        model_name="thinkingmachines/Inkling-2-Mini:peft:262144", renderer_name=renderer_name
    )
    assert builder.get_renderer() == renderers.Inkling2()


def test_incompatible_renderer_is_rejected():
    with pytest.raises(ValueError, match="wrong tokenizer"):
        build_dataset(renderer_name="qwen4_disable_thinking").get_renderer()

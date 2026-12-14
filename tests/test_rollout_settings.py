from copy import copy
from unittest.mock import AsyncMock, Mock

from tinker_cookbook.rl.rollout_settings import with_rollout_settings
from tinker_cookbook.rl.rollout_strategy import RetryOnFailure

from core.env import BrowserReplEnvGroupBuilder, BrowserTask, make_rollout_config


async def test_copied_rollout_groups_keep_retry_and_cleanup_state_separate():
    release = AsyncMock()
    kernel = Mock(browser_pools=Mock(release=release))
    renderer = Mock()
    renderer.create_conversation_prefix_with_tools.return_value = []
    builder = BrowserReplEnvGroupBuilder(
        task=BrowserTask("example", "https://example.com", "Find the sign-in page"),
        group_size=1,
        kernel=kernel,
        pool_name="unused",
        renderer=renderer,
        system_prompt="",
        webjudge=None,
        rollout_config=make_rollout_config(max_turns=2, max_trajectory_tokens=4096),
        env_name="agent_auth",
        acquire_timeout_seconds=1,
        repl_timeout_sec=1,
    )
    # RLTestSetEvaluator shallow-copies the wrapped builder for each evaluation.
    template = with_rollout_settings(builder, strategy=RetryOnFailure())
    first, second = copy(template), copy(template)
    await first.make_envs()
    await second.make_envs()
    await first.make_envs()  # Retry in the first evaluation only.

    assert not builder.tools and not builder.rewards
    assert [len(group.tools) for group in (first, second)] == [2, 1]
    for group in (first, second):
        assert [reward.tool for reward in group.rewards] == group.tools

    first.tools[0].session_id = "first-session"
    second.tools[0].session_id = "second-session"
    await first.cleanup()
    release.assert_awaited_once_with("unused", session_id="first-session", reuse=True)
    assert second.tools[0].session_id == "second-session"
    await second.cleanup()

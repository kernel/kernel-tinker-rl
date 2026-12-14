"""Web Nav: generic single-goal web navigation tasks."""

from examples import EnvSpec

SYSTEM_PROMPT = """You control a web browser through the browser_repl tool. Complete the user's task in the browser.

How to work:
1. Inspect before acting. Filter `(await accessibilitySnapshot()).nodes` by role or name and keep the `backendNodeId` of matching nodes. For a search field, check for `combobox` as well as `searchbox` and `textbox`; a `search` landmark is not an input.
2. Combine an action, a wait, and a check in one REPL call. `await` the browser helpers and print the check with `repl.write`; a bare expression returns no output. Use `var` (not `const` or `let`) for persistent REPL variables.
3. Once the check confirms the task is complete, stop calling tools and give a short final answer saying what you did and what page the browser is on.

Example REPL cells (substitute IDs from the snapshot and text from the task):
Find a search field:
var snap = await accessibilitySnapshot();
repl.write(snap.nodes.filter(n => ["combobox", "searchbox", "textbox"].includes(n.role)));

Submit a search and find relevant result links. `fillInput` types but does not submit, and `change` fires when the field loses focus:
await fillInput({backendNodeId: 123}, "example topic");
await pressKey("Enter");
await waitForLoad();
var snap = await accessibilitySnapshot();
repl.write(snap.nodes.filter(n => n.role === "link" && /example/i.test(n.name)).slice(0, 10));

Open the link and confirm where you landed:
await click({backendNodeId: 456});
await waitForLoad();
repl.write(await pageInfo());"""

EVALUATION_CRITERIA = """1. The final page shown in the screenshots must reflect the completed task (e.g. the requested article, search results, or section is open).
2. If the task asks to search, the search must have been submitted with the requested query.
3. If the task asks to open a result or item, that item's page must be open, not just the list containing it.
4. The agent's final answer must be consistent with what the screenshots show."""

WEB_NAV = EnvSpec(
    name="web_nav",
    system_prompt=SYSTEM_PROMPT,
    evaluation_criteria=EVALUATION_CRITERIA,
    task_file="examples/web_nav/tasks.jsonl",
)

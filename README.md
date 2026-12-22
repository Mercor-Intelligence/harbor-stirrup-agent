# stirrup-agent

Mercor's Stirrup agent, exposed over [ACP](https://agentclientprotocol.com) so it can run on
Harbor's hosted compute.

Hosted Harbor only accepts built-in agents or a custom ACP agent from a GitHub repo. The agent
we ship inside task packages uses Harbor's `import_path` mechanism, which hosted rejects. This
repo is the same agent behind an ACP front door.

## How it works

The orchestrator is not in this repo. It is baked into each published task image at
`/agent_runner`. This package is a thin shim:

```
prompt arrives over ACP
  -> write messages, agent config and orchestrator args into a private per-prompt directory
  -> run: cd /agent_runner && uv run --no-sync python -m runner.main ... --output trajectory.native.json
  -> convert the native trajectory to ATIF-v1.7
  -> publish completed artifacts to /logs/agent and remove the private directory
  -> stream the finish summary back, then the run's usage and cost
  -> return a stop reason, with token counts on the response
```

Harbor builds its own ATIF from the ACP stream, so token counts ride the
`PromptResponse` and cost rides a `usage_update`. Cost only appears when the
runner priced the calls, which needs `accounting_mode: cost_accounting` below.
Without it the Hub's Cost column stays empty.

Two things to know before turning that on. It folds context-summarization calls
into the reported token totals, so a run with it on is not token-comparable with
one without (no effect on a run that never compacts). And when litellm cannot
resolve a model's rates the runner prices it at a default $10/M in, $30/M out
rather than giving up, which is indistinguishable here from a measured price.

`trajectory.py` is copied verbatim from the task adapter so both paths produce identical ATIF.

Each prompt runs in a private directory (`0700`). The agent uses the private
trajectory for its ACP response. It stages owner-only copies (`0600`) in a
private directory on the log volume before publishing the six files under
their usual names. It removes the previous `trajectory.json` before switching
files and publishes the new one last. Each rename is atomic. The agent
withdraws stale and partial exports on publication errors and keeps only
the diagnostic log, if available, on runner failure.

Give each trial its own `STIRRUP_LOG_DIR`. The agent sets the sticky bit on
directories it owns (`1777`) and preserves host-owned mount permissions,
including `0777`. Collect hooks can still write their own archives. On a
non-sticky shared mount other users can replace published names. Treat those
copies as diagnostics and use the ACP stream for the authoritative result.

## Configuration

Agent kwargs arrive as JSON in `STIRRUP_AGENT_KWARGS`, since ACP has no kwargs channel:

```json
{
  "agent_config_id": "stirrup_agent",
  "agent_name": "Stirrup Agent",
  "model_name": "gemini/gemini-3.8-flash",
  "agent_config_values": {"timeout": 10800, "max_turns": 200,
                          "accounting_mode": "cost_accounting"},
  "orchestrator_extra_args": {"reasoning_effort": "xhigh"}
}
```

| Variable | Purpose |
| --- | --- |
| `STIRRUP_AGENT_KWARGS` | agent config as JSON |
| `STIRRUP_INFERENCE` | `hosted` or `direct`, overrides the default choice |
| `HOSTED_INFERENCE_URL` / `_TOKEN` | Harbor's inference broker, mapped onto `LITELLM_PROXY_*` |
| `GEMINI_API_KEY` etc. | a provider key, used directly |
| `STIRRUP_RUNNER_DIR` | defaults to `/agent_runner` |
| `STIRRUP_LOG_DIR` | defaults to `/logs/agent` |

### Which credential gets used

A provider key wins over hosted inference, so supplying `GEMINI_API_KEY` bills that key rather
than Harbor's broker. Set `STIRRUP_INFERENCE` to force either path. When hosted inference is
used the model is prefixed with `litellm_proxy/`, because that token only authenticates the
broker.

## Launching

```json
{
  "config": {
    "job_name": "gdpval-hosted",
    "agents": [{
      "name": "acp",
      "source": {"type": "github", "repo": "<owner>/<repo>", "manifest": "harbor-agent.json", "ref": "v1.2.0"},
      "model_name": "gemini/gemini-3.8-flash",
      "secrets": ["GEMINI_API_KEY"]
    }],
    "datasets": [{"name": "mercor/gdpval", "ref": "latest"}],
    "n_attempts": 1,
    "n_concurrent_trials": 20
  },
  "organization": "mercor",
  "job_secrets": {"GEMINI_API_KEY": "..."},
  "dry_run": true
}
```

## Versioning

`pyproject.toml` holds the version; the agent reads it back through package
metadata, and `harbor-agent.json` carries its own copy because Harbor parses
that file from the checkout before anything is installed. A test asserts the
two agree, and a release refuses to publish if they do not.

Pin `source.ref` to a release tag rather than a commit SHA. Harbor clones
whatever ref you name, so an unpinned job silently follows main, and a job
pinned to a SHA cannot be read without resolving it. Pushing a `v*` tag runs
the tests and publishes the release.

`POST /job-submit` with an `Idempotency-Key` header. Keep `dry_run` true to validate the repo,
manifest, and dataset without creating a job.

## Tests

```bash
uv run python test_acp.py          # end to end over ACP against a stubbed runner
uv run python test_credentials.py  # which credential path wins
uv run python test_log_dir.py      # workspace isolation and artifact publication
```

These tests use synthetic data and require no task image or API key.

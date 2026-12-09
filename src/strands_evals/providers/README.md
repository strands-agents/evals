# Trace Providers

Trace providers fetch agent execution data from observability backends and convert it into the format the evaluation pipeline expects. This lets you run evaluators against traces from production or staging agents without re-running them.

## Available Providers

| Provider | Backend | Auth |
|----------|---------|------|
| `CloudWatchProvider` | AWS CloudWatch Logs (Bedrock AgentCore runtime logs) | AWS credentials (boto3) |
| `LangfuseProvider` | Langfuse | API keys |
| `OpenSearchProvider` | OpenSearch (via Data Prepper) | Basic auth, SigV4, or none |

## Quick Start

### CloudWatch

```python
from strands_evals.providers import CloudWatchProvider

# Option 1: Provide the log group directly
provider = CloudWatchProvider(
    log_group="/aws/bedrock-agentcore/runtimes/my-agent-abc123-DEFAULT",
    region="us-east-1",
)

# Option 2: Discover the log group from the agent name
provider = CloudWatchProvider(agent_name="my-agent", region="us-east-1")
```

### Langfuse

```python
from strands_evals.providers import LangfuseProvider

# Reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY from env by default
provider = LangfuseProvider()

# Or pass credentials explicitly
provider = LangfuseProvider(
    public_key="pk-...",
    secret_key="sk-...",
    host="https://us.cloud.langfuse.com",
)
```

### OpenSearch

```python
from strands_evals.providers import OpenSearchProvider

# Local / development (basic auth)
provider = OpenSearchProvider(
    host="https://localhost:9200",
    auth=("admin", "password"),
    verify_certs=False,
)

# Amazon OpenSearch Service (SigV4)
from opensearchpy import RequestsAWSV4SignerAuth
import boto3

credentials = boto3.Session().get_credentials()
auth = RequestsAWSV4SignerAuth(credentials, "us-east-1", "es")
provider = OpenSearchProvider(
    host="https://my-domain.us-east-1.es.amazonaws.com",
    auth=auth,
)
```

## Core API

All providers implement the `TraceProvider` interface:

```python
# Fetch traces for a session, ready for evaluation
data = provider.get_evaluation_data(session_id="my-session-id")
# data["output"]     -> str (final agent response)
# data["trajectory"] -> Session (traces and spans)
```

## Running Evaluators on Remote Traces

Pass the provider's data into the standard `Experiment` pipeline:

```python
from strands_evals import Case, Experiment
from strands_evals.evaluators import CoherenceEvaluator, OutputEvaluator
from strands_evals.providers import CloudWatchProvider

provider = CloudWatchProvider(log_group="/aws/...", region="us-east-1")

def task(case: Case) -> dict:
    return provider.get_evaluation_data(case.input)

cases = [Case(name="session_1", input="my-session-id", expected_output="any")]
evaluators = [
    OutputEvaluator(rubric="Score 1.0 if the output is coherent. Score 0.0 otherwise."),
    CoherenceEvaluator(),
]

experiment = Experiment(cases=cases, evaluators=evaluators)
reports = experiment.run_evaluations(task)

for report in reports:
    print(f"{report.overall_score:.2f} - {report.reasons}")
```

## Evaluating Many Sessions

A provider whose backend can list sessions overrides `list_sessions`, which takes an optional `SessionFilter` and yields session IDs. `evaluate_sessions` then discovers the sessions, builds one `Case` per session ID, and runs the evaluators over all of them:

```python
from datetime import datetime, timedelta, timezone

from strands_evals import SessionFilter, evaluate_sessions
from strands_evals.evaluators import CoherenceEvaluator

report = evaluate_sessions(
    provider,  # a provider that overrides `list_sessions`
    evaluators=[CoherenceEvaluator()],
    session_filter=SessionFilter(
        start_time=datetime.now(timezone.utc) - timedelta(hours=24),
        limit=100,
    ),
)

print(f"Evaluated {len(report.cases)} rows, overall score {report.overall_score:.2f}")
```

- `SessionFilter` has the fields `start_time`, `end_time` and `limit`; anything specific to one backend goes in `additional_fields`. An unknown field raises a `ValidationError`, and so does a `limit` below 1 or a `start_time` after `end_time`.
- The time bounds are inclusive. Use timezone-aware datetimes, as in the example: a naive datetime carries no zone and reaches the provider as it is, and one naive bound with one aware bound is rejected. Which timestamp of a session the bounds are compared with depends on the backend, so a provider that overrides `list_sessions` documents it.
- `evaluate_sessions` returns one `EvaluationReport` with a row for each (session, evaluator) pair. A session ID that the provider lists more than once is evaluated once.
- The `name`, `input` and `session_id` of each case are the session ID. An evaluator that reads the case input as the request of the user gets the session ID in its place: `OutputEvaluator` and `InteractionsEvaluator` put it in the judge prompt as `<Input>`, and `SkillSelectionAccuracyEvaluator` as the task. Evaluators that read the trajectory, such as `CoherenceEvaluator`, are not affected.
- A session that the provider cannot fetch does not stop the batch: its rows fail, and their reason carries the error.
- `max_workers` defaults to 1 (sequential). Raise it only when the provider is safe to call concurrently.
- `list_sessions` is optional. The default raises `NotImplementedError`, and so does `evaluate_sessions` for such a provider. `CloudWatchProvider`, `LangfuseProvider` and `OpenSearchProvider` do not override it yet: use `get_evaluation_data` with a known session ID for them.

## Error Handling

```python
from strands_evals.providers import SessionNotFoundError, ProviderError

try:
    data = provider.get_evaluation_data("unknown-session")
except SessionNotFoundError:
    print("No traces found for that session")
except ProviderError:
    print("Provider unreachable or query failed")
```

## Implementing a Custom Provider

Subclass `TraceProvider` and implement `get_evaluation_data`:

```python
from strands_evals.providers import TraceProvider

class MyProvider(TraceProvider):
    def get_evaluation_data(self, session_id: str) -> dict:
        # Fetch traces from your backend, return:
        # {"output": "final response text", "trajectory": Session(...)}
        ...
```

To support `evaluate_sessions`, also override `list_sessions`:

```python
from collections.abc import Iterator

from strands_evals.providers import SessionFilter, TraceProvider

class MyProvider(TraceProvider):
    ...

    def list_sessions(self, session_filter: SessionFilter | None = None) -> Iterator[str]:
        # Query your backend with the filter and yield the matching session IDs
        ...
```

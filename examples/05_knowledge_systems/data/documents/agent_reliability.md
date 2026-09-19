# Agent Reliability

AI agents often depend on external services, tools, files, APIs, and model responses. These components can fail temporarily or behave differently from what the agent expects. A reliable agent should therefore treat failures as part of normal system behavior rather than assuming every operation will succeed on the first attempt.

Retry logic is one common reliability mechanism. When an operation fails because of a temporary problem such as a network interruption or service timeout, the system can retry the operation after a delay. Backoff strategies increase the delay between attempts so that repeated failures do not immediately overload the same external service.

Not every failure should be retried. Deterministic problems such as invalid input, missing permissions, malformed paths, or incorrect program logic usually require a code or configuration change instead of another attempt. Reliability depends on distinguishing transient failures from permanent or deterministic failures.

Fallback behavior can help a system continue operating when the preferred operation is unavailable. A fallback may return a simpler result, use a secondary data source, or safely stop the workflow with a clear error. The goal is not to hide failures, but to make system behavior predictable and recoverable.

Human approval is another important reliability mechanism for actions that modify files, send messages, execute commands, or affect external systems. The agent can prepare an action automatically while requiring explicit approval before performing the side effect. This reduces the risk of an incorrect model decision causing an unintended change.

Logging and observable state are essential for debugging agent workflows. A reliable system should make it possible to identify which operation failed, how many attempts occurred, what fallback was used, and whether a human decision affected the workflow. Clear logs make failures easier to reproduce and separate deterministic software bugs from model or external-service behavior.
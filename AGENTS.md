# AGENTS.md

Shared wire-protocol core for Lingma HTTP/SSE and DeepSeek DSML tool markup parser/sanitizer.

## Responsibilities

`lingma-protocol-go` is a pure Go module (no external framework dependencies, stdlib only).
It owns:
- SSE stream envelope unwrapping (`envelope.go`)
- Upstream error handling and status code classification (`error.go`)
- Token usage unmarshaling across variants (`usage.go`)
- DeepSeek DSML tool call parser & streaming sanitizer (`dsml.go`, `sanitizer.go`, `argument.go`)
- Agent ID inference and message normalization (`messages.go`)

It deliberately does **not** own HTTP servers, logging frameworks, retry loops, database storage, or auth.

## Consumers

1. `CLIProxyAPI` (`cpa/CLIProxyAPI`):
   - `internal/translator/lingma/`
   - `provider-plugins/internal/lingma/`
2. `lingma-tap` (`cpa/lingma-tap`):
   - `internal/bridge/`

## Testing & Quality

- Tests: `go test -v ./...`
- Test with race detector: `go test -race ./...`
- Coverage: `go test -cover ./...`
- Always verify all downstream consumers after protocol changes:
  - `cd ../CLIProxyAPI && go test ./internal/translator/lingma/...`
  - `cd ../CLIProxyAPI/provider-plugins && go test ./internal/lingma/...`
  - `cd ../lingma-tap && go test ./...`

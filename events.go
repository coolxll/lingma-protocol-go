package lingmawire

import (
	"encoding/json"
	"fmt"
)

// SSEEvent is one normalized upstream stream event.
type SSEEvent struct {
	// Type is "data", "finish", or "done".
	Type string
	// Content is the delta.content text (for text streaming).
	Content string
	// ReasoningContent is the delta.reasoning_content text (thinking/reasoning).
	ReasoningContent string
	// ToolCalls carries tool call deltas.
	ToolCalls []ToolCallDelta
	// FinishReason is set when the model finishes (e.g. "tool_calls", "stop").
	FinishReason string
	// Usage carries token usage (from finish/usage events).
	Usage *Usage
	// FirstTokenDuration is time-to-first-token in milliseconds from Lingma
	// finish metadata.
	FirstTokenDuration int
	// HasError indicates the event contains an error.
	HasError bool
	// ErrorMsg is the error message when HasError is true.
	ErrorMsg string
	// ErrorType is the error type when HasError is true.
	ErrorType string
	// ErrorCode is the upstream error code when present.
	ErrorCode string
	// Raw is the raw inner JSON payload.
	Raw []byte
}

// ToolCallDelta is a single streamed tool call.
type ToolCallDelta struct {
	Index     int
	ID        string
	Name      string
	Arguments string
}

// Usage holds token accounting for one upstream response.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
	// Aliyun/Lingma aliases.
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	// Cached and reasoning tokens.
	CachedTokens    int `json:"cached_tokens,omitempty"`
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
	// Nested details extracted from the Lingma response.
	PromptTokensDetails     *TokenDetails `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *TokenDetails `json:"completion_tokens_details,omitempty"`
	InputTokensDetails      *TokenDetails `json:"input_tokens_details,omitempty"`
	OutputTokensDetails     *TokenDetails `json:"output_tokens_details,omitempty"`
}

// TokenDetails holds nested token counters.
type TokenDetails struct {
	CachedTokens    int `json:"cached_tokens,omitempty"`
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// UnmarshalJSON accepts the snake_case, camelCase, and provider-specific token
// counter names observed across Lingma envelope revisions.
func (u *Usage) UnmarshalJSON(data []byte) error {
	type usageAlias Usage
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	var alias usageAlias
	_ = json.Unmarshal(data, &alias)
	*u = Usage(alias)
	if hasUsageKey(raw, "prompt_tokens", "promptTokens") {
		u.PromptTokens = firstUsageInt(raw, u.PromptTokens, "prompt_tokens", "promptTokens")
		u.InputTokens = u.PromptTokens
	} else {
		u.PromptTokens = firstUsageInt(raw, u.PromptTokens, "input_tokens", "inputTokens", "inputTokenCount")
		u.InputTokens = u.PromptTokens
	}

	if hasUsageKey(raw, "completion_tokens", "completionTokens") {
		u.CompletionTokens = firstUsageInt(raw, u.CompletionTokens, "completion_tokens", "completionTokens")
		u.OutputTokens = u.CompletionTokens
	} else {
		u.CompletionTokens = firstUsageInt(raw, u.CompletionTokens, "output_tokens", "outputTokens", "outputTokenCount")
		u.OutputTokens = u.CompletionTokens
	}

	u.TotalTokens = firstUsageInt(raw, u.TotalTokens, "total_tokens", "totalTokens", "totalTokenCount")
	u.CachedTokens = firstUsageInt(raw, u.CachedTokens, "cached_tokens", "cachedTokens")
	if u.CachedTokens == 0 {
		u.CachedTokens = firstUsageInt(raw, 0, "cache_read_input_tokens", "cacheReadInputTokens")
	}
	u.ReasoningTokens = firstUsageInt(raw, u.ReasoningTokens, "reasoning_tokens", "reasoningTokens", "thinking_tokens", "thinkingTokens")

	u.Consolidate()
	return nil
}

func hasUsageKey(raw map[string]json.RawMessage, keys ...string) bool {
	for _, k := range keys {
		if _, ok := raw[k]; ok {
			return true
		}
	}
	return false
}

func rawUsageInt(raw map[string]json.RawMessage, key string) (int, bool) {
	v, ok := raw[key]
	if !ok || string(v) == "null" {
		return 0, false
	}
	var n int
	if err := json.Unmarshal(v, &n); err == nil {
		return n, true
	}
	var f float64
	if err := json.Unmarshal(v, &f); err == nil {
		return int(f), true
	}
	var s string
	if err := json.Unmarshal(v, &s); err == nil {
		var parsed int
		if _, err := fmt.Sscanf(s, "%d", &parsed); err == nil {
			return parsed, true
		}
	}
	return 0, false
}

func firstUsageInt(raw map[string]json.RawMessage, current int, keys ...string) int {
	if current != 0 {
		return current
	}
	foundZero := false
	for _, key := range keys {
		n, ok := rawUsageInt(raw, key)
		if !ok {
			continue
		}
		if n != 0 {
			return n
		}
		foundZero = true
	}
	if foundZero {
		return 0
	}
	return current
}

// Consolidate fills the OpenAI aliases and hoists nested counters.
func (u *Usage) Consolidate() {
	if u == nil {
		return
	}
	if u.PromptTokens == 0 && u.InputTokens != 0 {
		u.PromptTokens = u.InputTokens
	}
	if u.InputTokens == 0 && u.PromptTokens != 0 {
		u.InputTokens = u.PromptTokens
	}
	if u.CompletionTokens == 0 && u.OutputTokens != 0 {
		u.CompletionTokens = u.OutputTokens
	}
	if u.OutputTokens == 0 && u.CompletionTokens != 0 {
		u.OutputTokens = u.CompletionTokens
	}
	if u.TotalTokens == 0 {
		u.TotalTokens = u.PromptTokens + u.CompletionTokens
	}
	if u.CachedTokens == 0 && u.InputTokensDetails != nil && u.InputTokensDetails.CachedTokens > 0 {
		u.CachedTokens = u.InputTokensDetails.CachedTokens
	}
	if u.CachedTokens == 0 && u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens > 0 {
		u.CachedTokens = u.PromptTokensDetails.CachedTokens
	}
	if u.ReasoningTokens == 0 && u.OutputTokensDetails != nil && u.OutputTokensDetails.ReasoningTokens > 0 {
		u.ReasoningTokens = u.OutputTokensDetails.ReasoningTokens
	}
	if u.ReasoningTokens == 0 && u.CompletionTokensDetails != nil && u.CompletionTokensDetails.ReasoningTokens > 0 {
		u.ReasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	}
}

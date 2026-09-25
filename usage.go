package lingmawire

import (
	"encoding/json"

	"github.com/tidwall/gjson"
)

// NormalizeUsage converts Lingma usage payloads into canonical OpenAI
// Chat Completions usage format. It delegates alias resolution to
// Usage.UnmarshalJSON so both streaming and non-streaming paths share
// a single field-name table.
func NormalizeUsage(usage gjson.Result) json.RawMessage {
	if !usage.Exists() {
		return nil
	}
	var u Usage
	if err := json.Unmarshal([]byte(usage.Raw), &u); err != nil {
		return json.RawMessage(usage.Raw)
	}
	return usageToOpenAI(&u)
}

// usageToOpenAI renders a Usage struct as canonical OpenAI JSON.
func usageToOpenAI(u *Usage) json.RawMessage {
	out := map[string]any{
		"prompt_tokens":     u.PromptTokens,
		"completion_tokens": u.CompletionTokens,
		"total_tokens":      u.TotalTokens,
	}
	if u.CachedTokens > 0 {
		out["prompt_tokens_details"] = map[string]any{"cached_tokens": u.CachedTokens}
	}
	if u.ReasoningTokens > 0 {
		out["completion_tokens_details"] = map[string]any{"reasoning_tokens": u.ReasoningTokens}
	}
	encoded, err := json.Marshal(out)
	if err != nil {
		return nil
	}
	return encoded
}

// NormalizeUsageBytes parses raw JSON bytes and returns canonical OpenAI usage JSON.
func NormalizeUsageBytes(raw []byte) json.RawMessage {
	if len(raw) == 0 || !gjson.ValidBytes(raw) {
		return nil
	}
	res := gjson.ParseBytes(raw)
	if usageNode := res.Get("usage"); usageNode.Exists() {
		return NormalizeUsage(usageNode)
	}
	return NormalizeUsage(res)
}

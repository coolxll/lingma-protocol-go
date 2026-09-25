package lingmawire

import (
	"encoding/json"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/tidwall/gjson"
)

func TestContractFixture_ProviderErrorDetailsString(t *testing.T) {
	data, err := os.ReadFile("testdata/provider_error_details_string.sse")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}

	info, ok := ParseError(data)
	if !ok || info == nil {
		t.Fatal("expected ParseError to return true, got false")
	}

	wantMsg := "Messages with role 'tool' must be a response to a preceding message with 'tool_calls'."
	if info.Message != wantMsg {
		t.Errorf("Message = %q, want %q", info.Message, wantMsg)
	}
	if info.StatusCode != http.StatusBadRequest {
		t.Errorf("StatusCode = %d, want %d", info.StatusCode, http.StatusBadRequest)
	}
	if info.Type != "invalid_request_error" {
		t.Errorf("Type = %q, want invalid_request_error", info.Type)
	}
	if info.Code != "invalid_request_error" {
		t.Errorf("Code = %q, want invalid_request_error", info.Code)
	}
}

func TestContractFixture_ProviderErrorDetailsObject(t *testing.T) {
	data, err := os.ReadFile("testdata/provider_error_details_object.sse")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}

	info, ok := ParseError(data)
	if !ok || info == nil {
		t.Fatal("expected ParseError to return true, got false")
	}

	if info.StatusCode != http.StatusTooManyRequests {
		t.Errorf("StatusCode = %d, want %d", info.StatusCode, http.StatusTooManyRequests)
	}
	if info.Message != "Rate limit reached" {
		t.Errorf("Message = %q, want Rate limit reached", info.Message)
	}
	if info.Type != "rate_limit_error" {
		t.Errorf("Type = %q, want rate_limit_error", info.Type)
	}
	if info.Code != "rate_limit_exceeded" {
		t.Errorf("Code = %q, want rate_limit_exceeded", info.Code)
	}
}

func TestContractFixture_AssistantNullToolContent(t *testing.T) {
	data, err := os.ReadFile("testdata/assistant_null_tool_content.json")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}

	var messages []map[string]any
	if errUnmarshal := json.Unmarshal(data, &messages); errUnmarshal != nil {
		t.Fatalf("unmarshal fixture: %v", errUnmarshal)
	}

	normalized := NormalizeAssistantToolCallContent(messages)
	if len(normalized) != len(messages) {
		t.Fatalf("len = %d, want %d", len(normalized), len(messages))
	}

	// 1. Original input is not mutated
	if messages[2]["content"] != nil {
		t.Fatalf("original messages[2][content] mutated: %v", messages[2]["content"])
	}

	// 2. Normalized assistant message has content == ""
	if normalized[2]["content"] != "" {
		t.Fatalf("normalized[2][content] = %v, want \"\"", normalized[2]["content"])
	}

	// 3. User with content: null at index 4 remains nil
	if normalized[4]["content"] != nil {
		t.Fatalf("normalized[4][content] = %v, want nil", normalized[4]["content"])
	}

	// 4. Tool calls and tool result preserved
	if !HasToolCalls(normalized[2]["tool_calls"]) {
		t.Fatal("tool_calls lost in normalized[2]")
	}
	if normalized[3]["role"] != "tool" || normalized[3]["content"] != "{\"temp\": 25}" {
		t.Fatalf("tool message corrupted: %v", normalized[3])
	}
}

func TestContractFixture_ToolCallStream(t *testing.T) {
	data, err := os.ReadFile("testdata/tool_call_stream.sse")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}

	lines := strings.Split(string(data), "\n")
	var chunks [][]byte
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		chunks = append(chunks, []byte(trimmed))
	}

	if len(chunks) != 3 {
		t.Fatalf("expected 3 chunks, got %d", len(chunks))
	}

	// First chunk contains tool call delta
	unwrapped0 := UnwrapBody(chunks[0])
	res0 := gjson.ParseBytes(unwrapped0)
	if res0.Get("choices.0.delta.tool_calls.0.id").String() != "call_abc" {
		t.Errorf("chunk 0 tool_call id = %q, want call_abc", res0.Get("choices.0.delta.tool_calls.0.id").String())
	}
	if IsDone(chunks[0]) {
		t.Error("chunk 0 should not be done")
	}

	// Second chunk contains arguments delta
	unwrapped1 := UnwrapBody(chunks[1])
	res1 := gjson.ParseBytes(unwrapped1)
	if res1.Get("choices.0.delta.tool_calls.0.function.arguments").String() != ":\"golang\"}" {
		t.Errorf("chunk 1 arguments = %q", res1.Get("choices.0.delta.tool_calls.0.function.arguments").String())
	}
	if IsDone(chunks[1]) {
		t.Error("chunk 1 should not be done")
	}

	// Third chunk is [DONE]
	if !IsDone(chunks[2]) {
		t.Error("chunk 2 should be done")
	}
}

func TestContractFixture_UsageVariants(t *testing.T) {
	data, err := os.ReadFile("testdata/usage_variants.sse")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}

	unwrapped := UnwrapBody(data)
	normalized := NormalizeUsageBytes(unwrapped)
	if len(normalized) == 0 {
		t.Fatal("expected normalized usage, got nil")
	}

	res := gjson.ParseBytes(normalized)
	if res.Get("prompt_tokens").Int() != 120 {
		t.Errorf("prompt_tokens = %d, want 120", res.Get("prompt_tokens").Int())
	}
	if res.Get("completion_tokens").Int() != 45 {
		t.Errorf("completion_tokens = %d, want 45", res.Get("completion_tokens").Int())
	}
	if res.Get("total_tokens").Int() != 165 {
		t.Errorf("total_tokens = %d, want 165", res.Get("total_tokens").Int())
	}
	if res.Get("prompt_tokens_details.cached_tokens").Int() != 30 {
		t.Errorf("cached_tokens = %d, want 30", res.Get("prompt_tokens_details.cached_tokens").Int())
	}
	if res.Get("completion_tokens_details.reasoning_tokens").Int() != 15 {
		t.Errorf("reasoning_tokens = %d, want 15", res.Get("completion_tokens_details.reasoning_tokens").Int())
	}
}

func TestAgentHelpers(t *testing.T) {
	if AgentID("kmodel") != AgentCommon {
		t.Errorf("AgentID(kmodel) = %q, want %q", AgentID("kmodel"), AgentCommon)
	}
	if AgentID("mmodel") != AgentCommon {
		t.Errorf("AgentID(mmodel) = %q, want %q", AgentID("mmodel"), AgentCommon)
	}
	if AgentID("gm51model") != AgentChat {
		t.Errorf("AgentID(gm51model) = %q, want %q", AgentID("gm51model"), AgentChat)
	}

	if ModelConfigSource("kmodel") != "" {
		t.Errorf("ModelConfigSource(kmodel) = %q, want empty", ModelConfigSource("kmodel"))
	}
	if ModelConfigSource("gm51model") != SourceSystem {
		t.Errorf("ModelConfigSource(gm51model) = %q, want %q", ModelConfigSource("gm51model"), SourceSystem)
	}
}

func TestParseError_NumericStatusCodes(t *testing.T) {
	cases := []struct {
		name       string
		payload    string
		wantCode   string
		wantStatus int
		wantMsg    string
	}{
		{
			name:       "string 418 teapot",
			payload:    `{"code":"418","message":"Unknown sse issue"}`,
			wantCode:   "418",
			wantStatus: 418,
			wantMsg:    "Unknown sse issue",
		},
		{
			name:       "integer 500 error",
			payload:    `{"code":500,"message":"Internal Server Error"}`,
			wantCode:   "500",
			wantStatus: 500,
			wantMsg:    "Internal Server Error",
		},
		{
			name:       "integer 400 bad request",
			payload:    `{"code":400,"message":"Bad Request"}`,
			wantCode:   "400",
			wantStatus: 400,
			wantMsg:    "Bad Request",
		},
		{
			name:       "provider error with custom code",
			payload:    `{"code":"rate_limit_exceeded","message":"Too many requests","type":"rate_limit_error"}`,
			wantCode:   "rate_limit_exceeded",
			wantStatus: http.StatusTooManyRequests,
			wantMsg:    "Too many requests",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info, ok := ParseError([]byte(tc.payload))
			if !ok || info == nil {
				t.Fatalf("expected ParseError to succeed for %s", tc.payload)
			}
			if info.Code != tc.wantCode {
				t.Errorf("Code = %q, want %q", info.Code, tc.wantCode)
			}
			if info.StatusCode != tc.wantStatus {
				t.Errorf("StatusCode = %d, want %d", info.StatusCode, tc.wantStatus)
			}
			if info.Message != tc.wantMsg {
				t.Errorf("Message = %q, want %q", info.Message, tc.wantMsg)
			}
		})
	}
}

func TestParseError_DoubleJSONEnvelope(t *testing.T) {
	raw := `data: {"headers":{"Content-Type":["application/json"]},"body":"{\"code\":\"418\",\"message\":\"Unknown sse issue\"}","statusCodeValue":418,"statusCode":"I_AM_A_TEAPOT"}`
	info, ok := ParseError([]byte(raw))
	if !ok || info == nil {
		t.Fatal("expected ParseError to succeed for double-JSON envelope")
	}
	if info.StatusCode != 418 {
		t.Errorf("StatusCode = %d, want 418", info.StatusCode)
	}
	if info.Code != "418" {
		t.Errorf("Code = %q, want 418", info.Code)
	}
	if info.Message != "Unknown sse issue" {
		t.Errorf("Message = %q, want Unknown sse issue", info.Message)
	}
}

func TestUsageUnmarshalJSON_Variants(t *testing.T) {
	raw := `{
		"inputTokens": 100,
		"outputTokens": 50,
		"totalTokenCount": 150,
		"cacheReadInputTokens": 20,
		"thinkingTokens": 15,
		"input_tokens_details": {"cached_tokens": 20},
		"output_tokens_details": {"reasoning_tokens": 15}
	}`
	var u Usage
	if err := json.Unmarshal([]byte(raw), &u); err != nil {
		t.Fatalf("Unmarshal failed: %v", err)
	}
	if u.PromptTokens != 100 {
		t.Errorf("PromptTokens = %d, want 100", u.PromptTokens)
	}
	if u.CompletionTokens != 50 {
		t.Errorf("CompletionTokens = %d, want 50", u.CompletionTokens)
	}
	if u.TotalTokens != 150 {
		t.Errorf("TotalTokens = %d, want 150", u.TotalTokens)
	}
	if u.CachedTokens != 20 {
		t.Errorf("CachedTokens = %d, want 20", u.CachedTokens)
	}
	if u.ReasoningTokens != 15 {
		t.Errorf("ReasoningTokens = %d, want 15", u.ReasoningTokens)
	}

	// String numbers and aliases consolidation
	stringRaw := `{
		"prompt_tokens": "80",
		"completion_tokens": "40"
	}`
	var u2 Usage
	if err := json.Unmarshal([]byte(stringRaw), &u2); err != nil {
		t.Fatalf("Unmarshal failed: %v", err)
	}
	if u2.PromptTokens != 80 || u2.InputTokens != 80 {
		t.Errorf("PromptTokens/InputTokens = %d/%d, want 80", u2.PromptTokens, u2.InputTokens)
	}
	if u2.CompletionTokens != 40 || u2.OutputTokens != 40 {
		t.Errorf("CompletionTokens/OutputTokens = %d/%d, want 40", u2.CompletionTokens, u2.OutputTokens)
	}
	if u2.TotalTokens != 120 {
		t.Errorf("TotalTokens = %d, want 120 (consolidated)", u2.TotalTokens)
	}
}

func TestParseError_NonErrorPayloads(t *testing.T) {
	// These payloads contain code + message but are NOT errors.
	// Regression guard for the removed open-ended whitelist.
	negatives := []struct {
		name    string
		payload string
	}{
		{"chat.completion", `{"code":"chat.completion","message":"hi"}`},
		{"numeric 1", `{"code":"1","message":"success response"}`},
		{"streaming", `{"code":"streaming","message":"chunk data"}`},
		{"normal completion", `{"choices":[{"delta":{"content":"hello"},"index":0}]}`},
		{"whitelist 0", `{"code":"0","message":"ok"}`},
		{"whitelist 200", `{"code":"200","message":"ok"}`},
		{"whitelist success", `{"code":"success","message":"done"}`},
	}
	for _, tc := range negatives {
		t.Run(tc.name, func(t *testing.T) {
			info, ok := ParseError([]byte(tc.payload))
			if ok {
				t.Errorf("ParseError(%s) = (%+v, true), want (nil, false)", tc.payload, info)
			}
		})
	}
}

func TestNormalizeUsage_CamelCaseAliases(t *testing.T) {
	// Ensures NormalizeUsage and Usage.UnmarshalJSON share the same
	// alias table — camelCase and *TokenCount must be recognized.
	raw := `{"promptTokens":100,"outputTokens":50,"thinkingTokens":15}`
	res := gjson.Parse(raw)
	normalized := NormalizeUsage(res)
	if normalized == nil {
		t.Fatal("NormalizeUsage returned nil")
	}
	out := gjson.ParseBytes(normalized)
	if out.Get("prompt_tokens").Int() != 100 {
		t.Errorf("prompt_tokens = %d, want 100", out.Get("prompt_tokens").Int())
	}
	if out.Get("completion_tokens").Int() != 50 {
		t.Errorf("completion_tokens = %d, want 50", out.Get("completion_tokens").Int())
	}
	if out.Get("completion_tokens_details.reasoning_tokens").Int() != 15 {
		t.Errorf("reasoning_tokens = %d, want 15",
			out.Get("completion_tokens_details.reasoning_tokens").Int())
	}
}

func TestRegisterAgentCommonModel(t *testing.T) {
	RegisterAgentCommonModel("testmodel")
	defer delete(agentCommonModels, "testmodel")

	if !IsAgentCommonModel("testmodel") {
		t.Error("registered model not recognized")
	}
	if AgentID("testmodel") != AgentCommon {
		t.Errorf("AgentID = %q, want %q", AgentID("testmodel"), AgentCommon)
	}
}

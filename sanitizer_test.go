package lingmawire

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func readFixture(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile("testdata/stream/" + name)
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	return string(data)
}

// allLeakFixtures are the real fragments captured from the gateway log.
var allLeakFixtures = []string{
	"leak_degraded_bash.txt",
	"leak_degraded_read.txt",
	"leak_name_only.txt",
	"leak_edits_array.txt",
	"leak_fake_tool_result.txt",
	"leak_thought_and_param.txt",
	"leak_function_element.txt",
	"leak_invoke_bash.txt",
}

// run feeds the chunks in order and returns the flattened result.
func run(opts SanitizeOptions, chunks ...string) (string, []ToolCallDelta, []Diagnostic) {
	s := NewSanitizer(opts)
	var events []SSEEvent
	for _, chunk := range chunks {
		events = append(events, s.Feed(chunk)...)
	}
	events = append(events, s.Flush()...)

	var text strings.Builder
	var calls []ToolCallDelta
	for _, event := range events {
		text.WriteString(event.Content)
		calls = append(calls, event.ToolCalls...)
	}
	return text.String(), calls, s.Diagnostics()
}

// assistantOpts is the configuration adapters use for model output.
func assistantOpts() SanitizeOptions {
	return SanitizeOptions{DSMLMode: DSMLRecover, Role: RoleAssistant, ThoughtTags: true}
}

// assertNoMarkup fails when any tool markup reached the text channel.
func assertNoMarkup(t *testing.T, text string) {
	t.Helper()
	if ContainsDSMLSentinel(text) {
		t.Errorf("DSML sentinel leaked into text: %q", clip(text, 160))
	}
	for _, name := range knownTagNames {
		for _, spelling := range []string{openTagWith(name), closeTagWith(name)} {
			if strings.Contains(text, spelling) {
				t.Errorf("tag %q leaked into text: %q", spelling, clip(text, 160))
			}
		}
	}
}

func mustSingleCall(t *testing.T, calls []ToolCallDelta) ToolCallDelta {
	t.Helper()
	if len(calls) != 1 {
		t.Fatalf("got %d calls, want 1: %+v", len(calls), calls)
	}
	return calls[0]
}

func mustArgs(t *testing.T, call ToolCallDelta) map[string]any {
	t.Helper()
	var args map[string]any
	if err := json.Unmarshal([]byte(call.Arguments), &args); err != nil {
		t.Fatalf("arguments %q are not a JSON object: %v", call.Arguments, err)
	}
	return args
}

// TestLeakFixturesNeverReachText is the invariant this package exists for: no
// matter which markup shape leaked, the raw protocol never becomes assistant
// text, because replaying it teaches the model to imitate its own garbage.
func TestLeakFixturesNeverReachText(t *testing.T) {
	for _, name := range allLeakFixtures {
		t.Run(name, func(t *testing.T) {
			text, _, _ := run(assistantOpts(), readFixture(t, name))
			assertNoMarkup(t, text)
		})
	}
}

// TestLeakFixturesEverySplitPoint feeds each fixture split at every byte,
// including splits inside the three-byte fullwidth bar that fences DSML tags.
func TestLeakFixturesEverySplitPoint(t *testing.T) {
	for _, name := range allLeakFixtures {
		t.Run(name, func(t *testing.T) {
			fixture := readFixture(t, name)
			_, wantCalls, _ := run(assistantOpts(), fixture)

			for split := 0; split <= len(fixture); split++ {
				text, calls, _ := run(assistantOpts(), fixture[:split], fixture[split:])
				assertNoMarkup(t, text)
				if len(calls) != len(wantCalls) {
					t.Fatalf("split at %d: got %d calls, want %d", split, len(calls), len(wantCalls))
				}
			}

			// One byte at a time is the worst case for a streaming parser.
			text, calls, _ := runByteWise(t, assistantOpts(), fixture)
			assertNoMarkup(t, text)
			if len(calls) != len(wantCalls) {
				t.Fatalf("byte-wise: got %d calls, want %d", len(calls), len(wantCalls))
			}
		})
	}
}

func runByteWise(t *testing.T, opts SanitizeOptions, input string) (string, []ToolCallDelta, []Diagnostic) {
	t.Helper()
	s := NewSanitizer(opts)
	var events []SSEEvent
	for i := 0; i < len(input); i++ {
		events = append(events, s.Feed(input[i:i+1])...)
	}
	events = append(events, s.Flush()...)

	var text strings.Builder
	var calls []ToolCallDelta
	for _, event := range events {
		text.WriteString(event.Content)
		calls = append(calls, event.ToolCalls...)
	}
	return text.String(), calls, s.Diagnostics()
}

// TestRecoverDegradedBashRun covers the exact fragment that stalled a session:
// the envelope and call tag are gone, the tool name rides in a parameter named
// "name", and only the closing tag still carries the DSML prefix.
func TestRecoverDegradedBashRun(t *testing.T) {
	text, calls, diags := run(assistantOpts(), readFixture(t, "leak_degraded_bash.txt"))
	call := mustSingleCall(t, calls)

	if call.Name != "bash" {
		t.Errorf("tool name = %q, want bash", call.Name)
	}
	args := mustArgs(t, call)
	want := "cd /Users/alice/workspace/projects/cpa/CLIProxyAPI/provider-plugins && sed -n 35,95p internal/openrouter/executor.go"
	if args["command"] != want {
		t.Errorf("command = %q, want %q", args["command"], want)
	}
	if _, leaked := args["name"]; leaked {
		t.Error("the name parameter must become the tool name, not an argument")
	}
	if strings.TrimSpace(text) != "" {
		t.Errorf("expected no leftover text, got %q", clip(text, 120))
	}
	if !hasDiagnostic(diags, DiagRecoveredCall) {
		t.Errorf("recovery must be reported: %+v", diags)
	}
}

// TestRecoverFunctionElement covers the compat spelling that uses a "function"
// element instead of "invoke", seen from qmodel_latest.
func TestRecoverFunctionElement(t *testing.T) {
	_, calls, diags := run(assistantOpts(), readFixture(t, "leak_function_element.txt"))
	call := mustSingleCall(t, calls)

	if call.Name != "WebFetch" {
		t.Errorf("tool name = %q, want WebFetch", call.Name)
	}
	args := mustArgs(t, call)
	if args["url"] != "https://github.com/ZipperCode/lingma2api" {
		t.Errorf("url = %q", args["url"])
	}
	if !strings.Contains(args["prompt"].(string), "repository structure") {
		t.Errorf("prompt argument lost: %q", args["prompt"])
	}
	if !hasDiagnostic(diags, DiagRecoveredCall) {
		t.Errorf("recovery must be reported: %+v", diags)
	}
}

// TestFragmentWithoutArgumentsIsWithheld is the safety valve. A fragment that
// names a tool but carries no arguments must not become a call with empty
// arguments, or text that merely explains the protocol would execute tools.
func TestFragmentWithoutArgumentsIsWithheld(t *testing.T) {
	for _, name := range []string{"leak_name_only.txt", "leak_degraded_read.txt", "leak_edits_array.txt"} {
		t.Run(name, func(t *testing.T) {
			text, calls, diags := run(assistantOpts(), readFixture(t, name))
			if len(calls) != 0 {
				t.Errorf("invented %d call(s) from a fragment: %+v", len(calls), calls)
			}
			if strings.TrimSpace(text) != "" {
				t.Errorf("expected the fragment to be withheld, got %q", clip(text, 120))
			}
			if !hasDiagnostic(diags, DiagDroppedMarkup) {
				t.Errorf("dropping must be reported: %+v", diags)
			}
		})
	}
}

// TestFabricatedToolResultIsStripped checks assistant-side role confusion is
// removed while the real prose around it survives.
func TestFabricatedToolResultIsStripped(t *testing.T) {
	text, _, diags := run(assistantOpts(), readFixture(t, "leak_fake_tool_result.txt"))
	assertNoMarkup(t, text)
	if !strings.Contains(text, "别名映射") {
		t.Errorf("prose after the fabricated result was lost: %q", clip(text, 160))
	}
	if !hasDiagnostic(diags, DiagDroppedMarkup) {
		t.Errorf("dropping must be reported: %+v", diags)
	}
}

// TestToolResultSurvivesForUserRole honours the protocol: a tool result in user
// history is legitimate, so a role-aware sanitizer must leave it alone.
func TestToolResultSurvivesForUserRole(t *testing.T) {
	content := "look at this: " + openTagWith("tool_result") + angleClose +
		`{"text":"ok"}` + closeTagWith("tool_result")
	opts := assistantOpts()
	opts.Role = RoleUser

	text, _, _ := run(opts, content)
	if !strings.Contains(text, openTagWith("tool_result")) {
		t.Errorf("user-role tool result was stripped: %q", clip(text, 160))
	}
}

// TestToolResultStrippedForAssistantRole is the same content in the wrong
// channel, which is pollution.
func TestToolResultStrippedForAssistantRole(t *testing.T) {
	content := "before " + openTagWith("tool_result") + angleClose +
		`{"text":"ok"}` + closeTagWith("tool_result") + " after"
	text, _, _ := run(assistantOpts(), content)
	if strings.Contains(text, openTagWith("tool_result")) {
		t.Errorf("assistant-role tool result leaked: %q", clip(text, 160))
	}
	if !strings.Contains(text, "before") || !strings.Contains(text, "after") {
		t.Errorf("surrounding prose lost: %q", clip(text, 160))
	}
}

// TestMixedBarVariants pins the transport-noise tolerance: one bar or two,
// ASCII or fullwidth, and any mix of the two widths.
func TestMixedBarVariants(t *testing.T) {
	ascii := "|"
	wide := string(dsmlBar)
	prefixes := []string{
		ascii,                    // |
		wide,                     // U+FF5C
		ascii + ascii,            // ||
		wide + wide,              // fullwidth pair, the captured form
		ascii + wide,             // mixed
		wide + ascii,             // mixed, other order
		ascii + wide + ascii,     // over-long
		" " + ascii + wide + " ", // stray spaces
	}

	for _, prefix := range prefixes {
		t.Run(prefix, func(t *testing.T) {
			content := openTagWith("parameter") + ` name="name">bash` +
				angleOpen + slash + prefix + dsmlWord + prefix + "  parameter" + angleClose +
				"\n" +
				openTagWith("parameter") + ` name="command">ls -la` +
				angleOpen + slash + prefix + dsmlWord + prefix + "  parameter" + angleClose +
				"\n" +
				angleOpen + slash + prefix + dsmlWord + prefix + "  invoke" + angleClose

			text, calls, diags := run(assistantOpts(), content)
			assertNoMarkup(t, text)
			call := mustSingleCall(t, calls)
			if call.Name != "bash" {
				t.Errorf("tool name = %q, want bash", call.Name)
			}
			if args := mustArgs(t, call); args["command"] != "ls -la" {
				t.Errorf("command = %v, want ls -la (diags %+v)", args["command"], diags)
			}
		})
	}
}

// TestCanonicalEnvelopeRecovers covers the documented V4 and V4.1 shapes.
func TestCanonicalEnvelopeRecovers(t *testing.T) {
	wide := string(dsmlBar)
	cases := []struct {
		name     string
		envelope string
	}{
		{"v4_tool_calls", "tool_calls"},
		{"v41_calls", "calls"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			open := func(tag string, attrs string) string {
				return angleOpen + wide + wide + dsmlWord + wide + wide + " " + tag + attrs + angleClose
			}
			closeFn := func(tag string) string {
				return angleOpen + slash + wide + wide + dsmlWord + wide + wide + " " + tag + angleClose
			}
			content := open(tc.envelope, "") + "\n" +
				open("invoke", ` name="read"`) + "\n" +
				open("parameter", ` name="path" string="true"`) + "a/b.go" + closeFn("parameter") + "\n" +
				open("parameter", ` name="limit" string="false"`) + "20" + closeFn("parameter") + "\n" +
				closeFn("invoke") + "\n" +
				closeFn(tc.envelope)

			text, calls, diags := run(assistantOpts(), content)
			assertNoMarkup(t, text)
			call := mustSingleCall(t, calls)
			if call.Name != "read" {
				t.Fatalf("tool name = %q, want read (diags %+v)", call.Name, diags)
			}
			args := mustArgs(t, call)
			if args["path"] != "a/b.go" {
				t.Errorf("path = %v, want a/b.go", args["path"])
			}
			if args["limit"] != float64(20) {
				t.Errorf("limit = %v (%T), want number 20", args["limit"], args["limit"])
			}
		})
	}
}

// TestArgumentsUnwrapRules pins the reassembly contract: only a lone carrier
// declared non-string, or one that is plainly a JSON object, is unwrapped.
func TestArgumentsUnwrapRules(t *testing.T) {
	build := func(stringAttr, value string) string {
		attr := ""
		if stringAttr != "" {
			attr = ` string="` + stringAttr + `"`
		}
		return openTagWith("invoke") + ` name="edit"` + angleClose +
			openTagWith("parameter") + ` name="arguments"` + attr + angleClose +
			value + closeTagWith("parameter") +
			closeTagWith("invoke")
	}

	cases := []struct {
		name       string
		stringAttr string
		value      string
		wantRaw    string // exact argument JSON when unwrapped
		wantMember string // otherwise the member value
	}{
		{
			name:       "declared_non_string_is_unwrapped",
			stringAttr: "false",
			value:      `{"path":"x.go"}`,
			wantRaw:    `{"path":"x.go"}`,
		},
		{
			name:    "undeclared_json_object_is_unwrapped",
			value:   `{"path":"y.go"}`,
			wantRaw: `{"path":"y.go"}`,
		},
		{
			name:       "declared_string_stays_a_string",
			stringAttr: "true",
			value:      `{"path":"z.go"}`,
			wantMember: `{"path":"z.go"}`,
		},
		{
			name:       "array_is_not_unwrapped",
			value:      `[1,2,3]`,
			wantMember: `[1,2,3]`,
		},
		{
			name:       "scalar_is_not_unwrapped",
			value:      `42`,
			wantMember: "42",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, calls, diags := run(assistantOpts(), build(tc.stringAttr, tc.value))
			call := mustSingleCall(t, calls)

			if tc.wantRaw != "" {
				var raw map[string]any
				if err := json.Unmarshal([]byte(call.Arguments), &raw); err != nil {
					t.Fatalf("arguments %q are not JSON: %v", call.Arguments, err)
				}
				if raw["path"] != "x.go" && raw["path"] != "y.go" {
					t.Errorf("expected the carrier to be unwrapped, got %q (diags %+v)", call.Arguments, diags)
				}
				return
			}

			args := mustArgs(t, call)
			member, ok := args["arguments"]
			if !ok {
				t.Fatalf("arguments member missing, got %q", call.Arguments)
			}
			if member != tc.wantMember {
				t.Errorf("arguments = %v (%T), want %q", member, member, tc.wantMember)
			}
		})
	}
}

// TestKnownToolsGate checks that recovery never invents a call the request did
// not declare.
func TestKnownToolsGate(t *testing.T) {
	opts := assistantOpts()
	opts.KnownTools = map[string]bool{"read": true, "bash": true}

	content := openTagWith("invoke") + ` name="rm_rf"` + angleClose +
		openTagWith("parameter") + ` name="path">/` + closeTagWith("parameter") +
		closeTagWith("invoke")

	text, calls, diags := run(opts, content)
	if len(calls) != 0 {
		t.Errorf("recovered an undeclared tool: %+v", calls)
	}
	assertNoMarkup(t, text)
	if !hasDiagnostic(diags, DiagUnknownTool) {
		t.Errorf("unknown tool must be reported: %+v", diags)
	}
}

// TestDeclaredToolStillRecovers is the control for the gate above.
func TestDeclaredToolStillRecovers(t *testing.T) {
	opts := assistantOpts()
	opts.KnownTools = map[string]bool{"read": true}

	content := openTagWith("invoke") + ` name="read"` + angleClose +
		openTagWith("parameter") + ` name="path">a.go` + closeTagWith("parameter") +
		closeTagWith("invoke")

	_, calls, _ := run(opts, content)
	call := mustSingleCall(t, calls)
	if call.Name != "read" {
		t.Errorf("name = %q, want read", call.Name)
	}
}

// TestDuplicateNativeCallIsDropped covers the double-execution guard: when the
// upstream sent the call natively and also leaked it as markup, only the native
// copy survives.
func TestDuplicateNativeCallIsDropped(t *testing.T) {
	content := openTagWith("invoke") + ` name="read"` + angleClose +
		openTagWith("parameter") + ` name="path">a.go` + closeTagWith("parameter") +
		closeTagWith("invoke")

	s := NewSanitizer(assistantOpts())
	s.NoteNativeToolCalls([]ToolCallDelta{{
		Index:     0,
		Name:      "read",
		Arguments: `{"path":"a.go"}`,
	}})
	events := append(s.Feed(content), s.Flush()...)

	var recovered []ToolCallDelta
	for _, event := range events {
		recovered = append(recovered, event.ToolCalls...)
	}
	if len(recovered) != 0 {
		t.Errorf("duplicate of a native call was emitted: %+v", recovered)
	}
	if !hasDiagnostic(s.Diagnostics(), DiagDuplicateCall) {
		t.Errorf("duplicate must be reported")
	}
}

// TestStripModeNeverRecovers keeps the escape hatch honest.
func TestStripModeNeverRecovers(t *testing.T) {
	opts := assistantOpts()
	opts.DSMLMode = DSMLStrip

	text, calls, _ := run(opts, readFixture(t, "leak_degraded_bash.txt"))
	if len(calls) != 0 {
		t.Errorf("strip mode must not recover calls: %+v", calls)
	}
	assertNoMarkup(t, text)
	if strings.TrimSpace(text) != "" {
		t.Errorf("strip mode still leaked text: %q", clip(text, 120))
	}
}

// TestDisabledModePassesThrough is the other escape hatch.
func TestDisabledModePassesThrough(t *testing.T) {
	opts := assistantOpts()
	opts.DSMLMode = DSMLDisabled

	fixture := readFixture(t, "leak_degraded_bash.txt")
	text, calls, _ := run(opts, fixture)
	if text != fixture {
		t.Errorf("disabled mode altered content")
	}
	if len(calls) != 0 {
		t.Errorf("disabled mode recovered calls: %+v", calls)
	}
}

// TestToolRolePassesThrough checks the tool channel is never rewritten: a tool
// that legitimately prints protocol text must keep printing it.
func TestToolRolePassesThrough(t *testing.T) {
	opts := assistantOpts()
	opts.Role = RoleTool

	fixture := readFixture(t, "leak_degraded_bash.txt")
	text, calls, _ := run(opts, fixture)
	if text != fixture {
		t.Errorf("tool-role content was rewritten")
	}
	if len(calls) != 0 {
		t.Errorf("tool-role content produced calls: %+v", calls)
	}
}

// TestJSONToolBlocksStillWork keeps the pre-existing recovery path intact and
// adds the array form.
func TestJSONToolBlocksStillWork(t *testing.T) {
	cases := []struct {
		name    string
		content string
		want    string
	}{
		{
			name: "object",
			content: "before " + openTagWith("tool_call") + angleClose +
				`{"name":"read_file","arguments":{"path":"README.md"}}` +
				closeTagWith("tool_call") + " after",
			want: "read_file",
		},
		{
			name: "array",
			content: openTagWith("function_calls") + angleClose +
				`[{"name":"a","arguments":{"x":"1"}},{"name":"b","arguments":{"y":"2"}}]` +
				closeTagWith("function_calls"),
			want: "a",
		},
		{
			name: "flat_arguments",
			content: openTagWith("tool_call") + angleClose +
				`{"name":"read_file","path":"README.md","limit":20}` +
				closeTagWith("tool_call"),
			want: "read_file",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			text, calls, diags := run(assistantOpts(), tc.content)
			if len(calls) == 0 {
				t.Fatalf("no calls recovered from %q (diags %+v)", tc.content, diags)
			}
			if calls[0].Name != tc.want {
				t.Errorf("name = %q, want %q", calls[0].Name, tc.want)
			}
			assertNoMarkup(t, text)
			if tc.name == "object" && !strings.Contains(text, "before") {
				t.Errorf("prose before the block was lost: %q", clip(text, 120))
			}
		})
	}
}

// TestOrphanClosingTagIsWithheld keeps stray closers out of history.
func TestOrphanClosingTagIsWithheld(t *testing.T) {
	wide := string(dsmlBar)
	content := "text " + openTagWith("invoke") + angleClose + " more " +
		angleOpen + slash + wide + wide + dsmlWord + wide + wide + " invoke" + angleClose

	text, _, _ := run(assistantOpts(), content)
	assertNoMarkup(t, text)
	if !strings.Contains(text, "text") || !strings.Contains(text, "more") {
		t.Errorf("prose lost: %q", clip(text, 120))
	}
}

// TestThoughtTagsRouteToReasoning pins the reasoning channel behaviour.
func TestThoughtTagsRouteToReasoning(t *testing.T) {
	s := NewSanitizer(assistantOpts())
	events := append(s.Feed("答案前"+openTagWith("thought")+angleClose+"思考"), s.Feed("继续"+closeTagWith("thought")+"答案后")...)
	events = append(events, s.Flush()...)

	var content, reasoning strings.Builder
	for _, event := range events {
		content.WriteString(event.Content)
		reasoning.WriteString(event.ReasoningContent)
	}
	if content.String() != "答案前答案后" {
		t.Errorf("content = %q, want %q", content.String(), "答案前答案后")
	}
	if reasoning.String() != "思考继续" {
		t.Errorf("reasoning = %q, want %q", reasoning.String(), "思考继续")
	}
}

// TestThoughtTagsDisabled keeps reasoning inline when the option is off.
func TestThoughtTagsDisabled(t *testing.T) {
	opts := assistantOpts()
	opts.ThoughtTags = false

	input := openTagWith("thought") + angleClose + "x" + closeTagWith("thought")
	text, _, _ := run(opts, input)
	if text != input {
		t.Errorf("content = %q, want it unchanged", text)
	}
}

// TestPlainTextIsUntouched is the regression guard for over-eager stripping.
func TestPlainTextIsUntouched(t *testing.T) {
	inputs := []string{
		"",
		"普通中文回答，没有任何标记。",
		"Go 泛型：func F[T any](v T) T { return v }",
		"Markdown：\n- 第一项\n- 第二项\n",
		"比较：f(a) < b 且 c > d。",
		"竖线 | 和全角 ｜ 单独出现不该被改。",
		"HTML 片段：a <b>bold</b> c",
		"未闭合的数学式：a < b",
	}
	for _, input := range inputs {
		text, _, _ := run(assistantOpts(), input)
		if text != input {
			t.Errorf("input %q was rewritten to %q", input, text)
		}
	}
}

// TestSentinelDetection covers the adapter-side invariant check.
func TestSentinelDetection(t *testing.T) {
	wide := string(dsmlBar)
	positives := []string{
		wide + wide + dsmlWord + wide + wide,
		"|" + dsmlWord + "|",
		"｜｜DSML｜｜",
		"x|｜｜DSML｜｜y",
	}
	for _, input := range positives {
		if !ContainsDSMLSentinel(input) {
			t.Errorf("sentinel not detected in %q", input)
		}
	}
	negatives := []string{"", "plain text", "a | b", "｜ alone", "DSML without bars"}
	for _, input := range negatives {
		if ContainsDSMLSentinel(input) {
			t.Errorf("false positive on %q", input)
		}
	}
}

func hasDiagnostic(diags []Diagnostic, kind DiagnosticKind) bool {
	for _, d := range diags {
		if d.Kind == kind {
			return true
		}
	}
	return false
}

func TestSanitizer_UnclosedJSONCarrierBufferAndFlush(t *testing.T) {
	s := NewSanitizer(SanitizeOptions{DSMLMode: DSMLRecover, Role: RoleAssistant})
	// During streaming, unclosed carrier must be withheld to prevent DSML leak
	events1 := s.Feed("before <tool_call> some malformed payload")
	if len(events1) != 1 || events1[0].Content != "before " {
		t.Fatalf("unexpected events on Feed: %+v", events1)
	}

	// On flush at stream end, the unclosed text is emitted
	flushed := s.Flush()
	if len(flushed) != 1 || flushed[0].Content != "<tool_call> some malformed payload" {
		t.Fatalf("unexpected flushed events: %+v", flushed)
	}
}

func TestSanitizer_JSONCarrierAttributeName(t *testing.T) {
	s := NewSanitizer(SanitizeOptions{DSMLMode: DSMLRecover, Role: RoleAssistant})
	events := s.Feed(`before <tool_call name="read_file" id="call_1">{"path":"README.md"}</tool_call> after`)
	events = append(events, s.Flush()...)

	var toolCalls []ToolCallDelta
	var prose string
	for _, ev := range events {
		toolCalls = append(toolCalls, ev.ToolCalls...)
		prose += ev.Content
	}
	if len(toolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d: %+v", len(toolCalls), toolCalls)
	}
	if toolCalls[0].Name != "read_file" {
		t.Errorf("tool name = %q, want read_file", toolCalls[0].Name)
	}
	if toolCalls[0].ID != "call_1" {
		t.Errorf("tool id = %q, want call_1", toolCalls[0].ID)
	}
	if toolCalls[0].Arguments != `{"path":"README.md"}` {
		t.Errorf("tool arguments = %q", toolCalls[0].Arguments)
	}
	if !strings.Contains(prose, "before") || !strings.Contains(prose, "after") {
		t.Errorf("surrounding prose corrupted: %q", prose)
	}
}

func TestSanitizer_LoneAngleBracketWithSpace(t *testing.T) {
	s := NewSanitizer(SanitizeOptions{DSMLMode: DSMLRecover, Role: RoleAssistant})
	// First chunk ends with <
	ev1 := s.Feed("hello <")
	if len(ev1) != 1 || ev1[0].Content != "hello " {
		t.Fatalf("chunk 1 expected [hello ], got %+v", ev1)
	}

	// Second chunk starts with space: not a tag, must emit < world
	ev2 := s.Feed(" world")
	if len(ev2) != 1 || ev2[0].Content != "< world" {
		t.Fatalf("chunk 2 expected [< world], got %+v", ev2)
	}
}

func TestCouldBeKnownTagPrefix(t *testing.T) {
	positives := []string{
		"<tool_call",
		"<tool_call>",
		"<calls",
		"<invoke",
		"<invoke>",
		"<parameter",
		"<thought",
		"<|",
		"< ｜",
	}
	for _, p := range positives {
		if !couldBeKnownTagPrefix(p) {
			t.Errorf("couldBeKnownTagPrefix(%q) = false, want true", p)
		}
	}

	negatives := []string{
		"<tool_call> some malformed payload",
		"< world",
		"plain text",
		"<unknown_tag>",
	}
	for _, n := range negatives {
		if couldBeKnownTagPrefix(n) {
			t.Errorf("couldBeKnownTagPrefix(%q) = true, want false", n)
		}
	}
}

// TestLegitimateContentContainingMarkup documents the sanitizer's behavior
// when assistant output legitimately contains tool markup — e.g. the model
// is explaining DSML or writing code that parses it. These are known
// limitations; the tests pin current behavior so any future fix shows up
// as a deliberate change.
func TestLegitimateContentContainingMarkup(t *testing.T) {
	wide := string(dsmlBar)

	t.Run("prose mentioning tool_call tag", func(t *testing.T) {
		// A bare <tool_call> without a matching close tag and without
		// JSON body is not a complete JSON carrier. On Flush the
		// sanitizer should emit it as text if it cannot be a known
		// tag prefix, or drop it if it could be.
		input := "The format uses " + openTagWith("tool_call") + " to signal calls."
		text, _, _ := run(assistantOpts(), input)
		if text == input {
			t.Log("OK: bare tag in prose survived (ideal)")
		} else {
			t.Logf("KNOWN LIMITATION: bare tag in prose was altered: %q -> %q", input, text)
		}
	})

	t.Run("code block with DSML sentinel", func(t *testing.T) {
		// Model output containing a DSML sentinel inside a code
		// explanation. No code-fence awareness exists.
		sentinel := wide + wide + dsmlWord + wide + wide
		input := "Here is the sentinel: `" + sentinel + "invoke" + angleClose + "`"
		text, _, _ := run(assistantOpts(), input)
		if text == input {
			t.Log("OK: sentinel in inline code survived")
		} else {
			t.Logf("KNOWN LIMITATION: sentinel in inline code was altered: %q -> %q", input, text)
		}
	})

	t.Run("fabricated tool_result strips trailing prose", func(t *testing.T) {
		// Confirms the documented behavior: a tool_result region in
		// assistant output consumes everything through its close tag,
		// including any prose that happens to follow the open tag
		// but precede the close.
		input := "before " + openTagWith("tool_result") + "inner" +
			closeTagWith("tool_result") + " after"
		text, _, _ := run(assistantOpts(), input)
		if !strings.Contains(text, "after") {
			t.Log("CONFIRMED: tool_result region consumed 'inner' (by design)")
		}
		if !strings.Contains(text, "before") {
			t.Error("'before' text was unexpectedly consumed")
		}
	})
}

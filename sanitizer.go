package lingmawire

import (
	"encoding/json"
	"html"
	"strings"

	"github.com/tidwall/gjson"
)

// DSMLMode selects how leaked DeepSeek tool markup is handled.
//
// The zero value is DSMLRecover on purpose: Go zero values must not disable the
// protection that exists to keep sessions from stalling, so a caller using
// SanitizeOptions{} gets the useful behaviour.
type DSMLMode uint8

const (
	// DSMLRecover recovers a complete leaked call and strips everything else.
	DSMLRecover DSMLMode = iota
	// DSMLStrip removes leaked markup without synthesizing tool calls.
	DSMLStrip
	// DSMLDisabled passes content through untouched.
	DSMLDisabled
)

// Role is the author of the content being sanitized. Tool markup only ever
// belongs to assistant output; a user or tool message that contains a tool
// result is protocol, not pollution, and must survive.
type Role uint8

const (
	RoleAssistant Role = iota
	RoleUser
	RoleTool
)

// SanitizeOptions configures a Sanitizer. The zero value is the recommended
// configuration for assistant output.
type SanitizeOptions struct {
	DSMLMode DSMLMode
	Role     Role
	// KnownTools, when non-nil, restricts recovery to tools the request
	// actually declared. A recovered name outside this set is stripped and
	// reported instead of being turned into a call the client cannot serve.
	KnownTools map[string]bool
	// ThoughtTags routes thought spans into ReasoningContent instead of
	// Content. Lingma wraps model reasoning this way.
	ThoughtTags bool
	// MaxHoldBytes bounds the buffer used to wait for a complete markup
	// region. A model that opens markup and never closes it should not make
	// the proxy hold an unbounded amount of text.
	MaxHoldBytes int
}

const (
	defaultMaxHoldBytes = 64 * 1024
	thoughtTagName      = "thought"
)

// DiagnosticKind classifies a sanitizer observation.
type DiagnosticKind uint8

const (
	// DiagDroppedMarkup marks markup that was withheld without becoming a call.
	DiagDroppedMarkup DiagnosticKind = iota
	// DiagRecoveredCall marks a call reconstructed from leaked markup.
	DiagRecoveredCall
	// DiagUnknownTool marks a recoverable call whose tool was not declared.
	DiagUnknownTool
	// DiagDuplicateCall marks a recovered call the upstream already sent
	// natively, which is dropped to avoid executing it twice.
	DiagDuplicateCall
	// DiagResidualDSML marks DSML markup that survived sanitizing.
	DiagResidualDSML
)

func (k DiagnosticKind) String() string {
	switch k {
	case DiagDroppedMarkup:
		return "dropped_markup"
	case DiagRecoveredCall:
		return "recovered_call"
	case DiagUnknownTool:
		return "unknown_tool"
	case DiagDuplicateCall:
		return "duplicate_call"
	case DiagResidualDSML:
		return "residual_dsml"
	}
	return "unknown"
}

// Diagnostic is one observation about leaked or recovered markup.
type Diagnostic struct {
	Kind   DiagnosticKind
	Origin tagOrigin
	Tool   string
	Text   string
}

func (d Diagnostic) String() string {
	var b strings.Builder
	b.WriteString(d.Kind.String())
	b.WriteString(" origin=")
	if d.Origin == originCanonical {
		b.WriteString("canonical")
	} else {
		b.WriteString("compat")
	}
	if d.Tool != "" {
		b.WriteString(" tool=")
		b.WriteString(d.Tool)
	}
	if d.Text != "" {
		b.WriteString(" text=")
		b.WriteString(truncateForLog(d.Text, 160))
	}
	return b.String()
}

func truncateForLog(s string, limit int) string {
	if len(s) <= limit {
		return s
	}
	return s[:limit] + "..."
}

// Sanitizer is a streaming filter for model tool markup. Feed it content
// deltas in order and call Flush when the stream ends. It is not safe for
// concurrent use.
//
// Holding text back is the whole point: a chunk boundary can land anywhere,
// including inside the three-byte fullwidth bar and between an opening tag and
// its closing tag. Emitting early would push markup downstream that the rest of
// the stream later proves was protocol.
type Sanitizer struct {
	opts SanitizeOptions

	buf       string
	inThought bool

	nextToolIndex int
	nativeCalls   []ToolCallDelta
	diagnostics   []Diagnostic
}

// NewSanitizer returns a Sanitizer for one message.
func NewSanitizer(opts SanitizeOptions) *Sanitizer {
	if opts.MaxHoldBytes <= 0 {
		opts.MaxHoldBytes = defaultMaxHoldBytes
	}
	return &Sanitizer{opts: opts}
}

// Diagnostics returns everything recorded so far and clears the record.
func (s *Sanitizer) Diagnostics() []Diagnostic {
	if len(s.diagnostics) == 0 {
		return nil
	}
	out := s.diagnostics
	s.diagnostics = nil
	return out
}

// record appends a diagnostic.
func (s *Sanitizer) record(d Diagnostic) {
	s.diagnostics = append(s.diagnostics, d)
}

// NoteNativeToolCalls registers the structured tool calls the upstream already
// sent for this message, so a recovered duplicate can be dropped instead of
// being executed twice.
func (s *Sanitizer) NoteNativeToolCalls(calls []ToolCallDelta) {
	s.nativeCalls = append(s.nativeCalls, calls...)
}

// isDuplicateCall reports whether the same call already arrived natively.
func (s *Sanitizer) isDuplicateCall(call ToolCallDelta) bool {
	for _, native := range s.nativeCalls {
		if strings.EqualFold(strings.TrimSpace(native.Name), strings.TrimSpace(call.Name)) &&
			normalizeArgumentsForCompare(native.Arguments) == normalizeArgumentsForCompare(call.Arguments) {
			return true
		}
	}
	return false
}

func normalizeArgumentsForCompare(args string) string {
	return strings.Join(strings.Fields(args), "")
}

// Feed consumes one content delta and returns the events it completes.
func (s *Sanitizer) Feed(chunk string) []SSEEvent {
	if s.opts.DSMLMode == DSMLDisabled || s.opts.Role == RoleTool {
		return s.emitText(chunk)
	}
	s.buf += chunk
	return s.drain(false)
}

// Flush finalizes the stream, recovering or discarding anything still held.
func (s *Sanitizer) Flush() []SSEEvent {
	var events []SSEEvent
	if s.opts.DSMLMode == DSMLDisabled || s.opts.Role == RoleTool {
		return events
	}
	events = appendEvents(events, s.drain(true))
	if s.buf != "" {
		// Anything left after a forced drain is a partial tag. Reporting it and
		// dropping it is the only way to keep raw protocol out of the text.
		if couldBeKnownTagPrefix(s.buf) {
			s.record(Diagnostic{Kind: DiagDroppedMarkup, Text: s.buf})
		} else {
			events = appendEvents(events, s.emitText(s.buf))
		}
		s.buf = ""
	}
	return events
}

// emitText routes plain text to the channel the parser is currently in.
// Thought handling is done by consuming the tags during scanning, so this only
// has to consult the state.
func (s *Sanitizer) emitText(text string) []SSEEvent {
	if text == "" {
		return nil
	}
	if s.opts.ThoughtTags && s.inThought {
		return []SSEEvent{{Type: "data", ReasoningContent: text}}
	}
	return []SSEEvent{{Type: "data", Content: text}}
}

// clip shortens a string for diagnostics.
func clip(s string, limit int) string {
	if len(s) <= limit {
		return s
	}
	return s[:limit] + "..."
}

// drain repeatedly consumes what it can, holding back anything ambiguous.
func (s *Sanitizer) drain(force bool) []SSEEvent {
	var events []SSEEvent
	for {
		if s.buf == "" {
			return events
		}
		if len(s.buf) > s.opts.MaxHoldBytes && !force {
			// The model opened markup and never closed it. Keep the leading
			// text flowing and hold only the tail.
			split := len(s.buf) - s.opts.MaxHoldBytes
			events = appendEvents(events, s.emitText(s.buf[:split]))
			s.buf = s.buf[split:]
		}
		held := len(s.buf)
		progressed, out := s.consumeOnce(force)
		events = appendEvents(events, out)
		if !progressed {
			return events
		}
		if len(s.buf) >= held {
			// Defensive: a step reported progress without consuming input. A
			// proxy must never spin, so stop and report rather than hang.
			s.record(Diagnostic{Kind: DiagDroppedMarkup, Text: clip(s.buf, 120)})
			s.buf = ""
			return events
		}
	}
}

func appendEvents(target, incoming []SSEEvent) []SSEEvent {
	for _, ev := range incoming {
		if len(target) > 0 && canCoalesceEvents(target[len(target)-1], ev) {
			last := &target[len(target)-1]
			if ev.Content != "" {
				last.Content += ev.Content
			}
			if ev.ReasoningContent != "" {
				last.ReasoningContent += ev.ReasoningContent
			}
			continue
		}
		target = append(target, ev)
	}
	return target
}

func canCoalesceEvents(a, b SSEEvent) bool {
	if a.Type != "data" || b.Type != "data" {
		return false
	}
	if a.HasError || b.HasError {
		return false
	}
	if a.FinishReason != "" || b.FinishReason != "" {
		return false
	}
	if len(a.ToolCalls) > 0 || len(b.ToolCalls) > 0 {
		return false
	}
	if a.Usage != nil || b.Usage != nil {
		return false
	}
	if a.Content != "" && b.Content != "" && a.ReasoningContent == "" && b.ReasoningContent == "" {
		return true
	}
	if a.ReasoningContent != "" && b.ReasoningContent != "" && a.Content == "" && b.Content == "" {
		return true
	}
	return false
}

// consumeOnce advances the parser by one step. It reports whether the buffer
// moved; false means the remaining bytes are an incomplete markup region.
func (s *Sanitizer) consumeOnce(force bool) (bool, []SSEEvent) {
	tagIdx := strings.IndexByte(s.buf, angleOpen[0])
	if tagIdx < 0 {
		events := s.emitText(s.buf)
		s.buf = ""
		return true, events
	}

	var events []SSEEvent
	if tagIdx > 0 {
		events = append(events, s.emitText(s.buf[:tagIdx])...)
		s.buf = s.buf[tagIdx:]
	}

	header, ok, incomplete := readTagHeader(s.buf, 0)
	if incomplete {
		return false, events
	}
	if !ok {
		// A bare angle bracket that starts no tag: ordinary text.
		events = append(events, s.emitText(s.buf[:1])...)
		s.buf = s.buf[1:]
		return true, events
	}

	kind, origin := classifyTag(header.name)

	if header.name == thoughtTagName {
		if s.opts.ThoughtTags {
			// Consume the tag itself; the state decides which channel the
			// following text belongs to.
			s.inThought = !header.closing
			s.buf = s.buf[header.end:]
			return true, events
		}
		events = append(events, s.emitText(s.buf[:header.end])...)
		s.buf = s.buf[header.end:]
		return true, events
	}
	if kind == tagUnknown {
		// Not markup we own; pass the header through as text.
		events = append(events, s.emitText(s.buf[:header.end])...)
		s.buf = s.buf[header.end:]
		return true, events
	}

	if s.opts.Role == RoleUser && kind == tagResult {
		// A tool result in user history is protocol, not pollution.
		events = append(events, s.emitText(s.buf[:header.end])...)
		s.buf = s.buf[header.end:]
		return true, events
	}

	region := s.scanRegion(0, force)
	if !region.terminated {
		return false, events
	}
	if region.consumed <= 0 {
		// Unrecoverable boundary: skip the header so the loop always advances.
		events = append(events, s.emitText(s.buf[:header.end])...)
		s.buf = s.buf[header.end:]
		return true, events
	}

	raw := s.buf[:region.consumed]
	if len(region.calls) == 0 {
		s.record(Diagnostic{Kind: DiagDroppedMarkup, Origin: origin, Text: raw})
	}
	for _, call := range region.calls {
		if s.noteRecovered(call, origin, raw) {
			events = append(events, SSEEvent{Type: "data", ToolCalls: []ToolCallDelta{call}})
		}
	}
	s.buf = s.buf[region.consumed:]
	return true, events
}

// noteRecovered applies the recovery policy and reports whether the call should
// be emitted.
func (s *Sanitizer) noteRecovered(call ToolCallDelta, origin tagOrigin, raw string) bool {
	if s.opts.DSMLMode != DSMLRecover {
		return false
	}
	if len(s.opts.KnownTools) > 0 && !s.opts.KnownTools[strings.ToLower(strings.TrimSpace(call.Name))] {
		s.record(Diagnostic{Kind: DiagUnknownTool, Origin: origin, Tool: call.Name, Text: raw})
		return false
	}
	if s.isDuplicateCall(call) {
		s.record(Diagnostic{Kind: DiagDuplicateCall, Origin: origin, Tool: call.Name})
		return false
	}
	s.record(Diagnostic{Kind: DiagRecoveredCall, Origin: origin, Tool: call.Name})
	return true
}

// regionResult is the outcome of scanning one markup region.
type regionResult struct {
	calls      []ToolCallDelta
	consumed   int
	terminated bool
}

// scanRegion parses a markup region starting at s.buf[start].
//
// terminated is false when more input could extend the region, which is what
// makes the streaming parser hold the buffer back instead of emitting text.
func (s *Sanitizer) scanRegion(start int, force bool) regionResult {
	buf := s.buf
	pos := start

	header, ok, incomplete := readTagHeader(buf, pos)
	if incomplete || !ok {
		return regionResult{}
	}

	if header.closing {
		// An orphan closing tag delimits nothing, so withhold it.
		return regionResult{consumed: header.end - start, terminated: true}
	}

	kind, _ := classifyTag(header.name)

	// A fabricated tool result is withheld through its closing tag.
	if kind == tagResult {
		consumed, terminated := consumeThroughCloseFrom(buf, header.end)
		if !terminated {
			if !force {
				return regionResult{}
			}
			return regionResult{consumed: len(buf) - start, terminated: true}
		}
		return regionResult{consumed: consumed - start, terminated: true}
	}

	// JSON tool blocks carry their payload between the tags.
	if isJSONCarrier(header.name) {
		closing := closeTagWith(header.name)
		after := strings.TrimSpace(buf[header.end:])
		isXMLChild := strings.HasPrefix(after, angleOpen)
		if idx := strings.Index(buf[header.end:], closing); idx >= 0 {
			inner := buf[header.end : header.end+idx]
			recovered := parseJSONToolPayload(inner, s.nextToolIndex)
			if len(recovered) == 0 && header.attrs["name"] != "" {
				trimmed := strings.TrimSpace(html.UnescapeString(inner))
				args := trimmed
				if !gjson.Valid(args) {
					var m map[string]any
					if err := json.Unmarshal([]byte(trimmed), &m); err == nil {
						if b, err := json.Marshal(m); err == nil {
							args = string(b)
						}
					}
				}
				recovered = []ToolCallDelta{{
					Index:     s.nextToolIndex,
					ID:        header.attrs["id"],
					Name:      header.attrs["name"],
					Arguments: args,
				}}
			}
			if len(recovered) > 0 {
				s.nextToolIndex += len(recovered)
				return regionResult{
					calls:      recovered,
					consumed:   header.end + idx + len(closing) - start,
					terminated: true,
				}
			}
			if !isXMLChild {
				return regionResult{
					consumed:   header.end + idx + len(closing) - start,
					terminated: true,
				}
			}
		} else if !isXMLChild {
			if !force {
				return regionResult{}
			}
		}
	}

	// The envelope is consumed before the call/parameter loop; every other
	// shape is left in place so the loop sees it as the first element.
	envelopeOpen := ""
	if kind == tagEnvelope {
		envelopeOpen = header.name
		pos = header.end
	} else {
		pos = start
	}

	currentName := ""
	callClosed := false
	var params []paramPair
	var calls []ToolCallDelta
	closedByTag := false

	finalize := func() bool {
		if currentName == "" && len(params) == 0 {
			return false
		}
		call, built := buildCall(currentName, callClosed, params, s.nextToolIndex+len(calls))
		if !built {
			return false
		}
		calls = append(calls, call)
		return true
	}

	for {
		probe := skipTagSpaces(buf, pos)
		next, ok, incomplete := readTagHeader(buf, probe)
		if incomplete {
			if !force {
				return regionResult{}
			}
			break
		}
		if !ok {
			break
		}

		nextKind, _ := classifyTag(next.name)

		if next.closing {
			switch nextKind {
			case tagCall, tagParameter:
				if nextKind == tagCall {
					callClosed = true
					closedByTag = true
					pos = next.end
					if finalize() {
						currentName, params, callClosed = "", nil, false
					}
					continue
				}
				// A parameter already consumed its own closing tag; a stray
				// one here is leftover punctuation.
				pos = next.end
				closedByTag = true
				continue
			case tagEnvelope:
				if envelopeOpen != "" && strings.EqualFold(next.name, envelopeOpen) {
					closedByTag = true
					pos = next.end
				}
				goto done
			default:
				goto done
			}
		}

		switch nextKind {
		case tagParameter:
			bodyEnd, end, found, partial := findClosingTag(buf, next.end, "parameter")
			if partial && !force {
				return regionResult{}
			}
			if !found {
				if !force {
					return regionResult{}
				}
				params = append(params, paramFromHeader(next, buf[next.end:]))
				pos = len(buf)
				continue
			}
			params = append(params, paramFromHeader(next, buf[next.end:bodyEnd]))
			pos = end
			continue
		case tagCall:
			if finalize() {
				currentName, params, callClosed = "", nil, false
			}
			currentName = next.attrs["name"]
			pos = next.end
			continue
		case tagEnvelope:
			// A nested envelope is malformed; end the run here.
			goto done
		case tagResult:
			consumed, terminated := consumeThroughCloseFrom(buf, probe)
			if !terminated {
				if !force {
					return regionResult{}
				}
				goto done
			}
			pos = consumed
			closedByTag = true
			continue
		default:
			goto done
		}
	}

done:
	finalize()

	if closedByTag || (envelopeOpen == "" && regionEnded(buf[pos:], force)) || (force && len(calls) > 0 && regionEnded(buf[pos:], force)) {
		return regionResult{calls: calls, consumed: pos - start, terminated: true}
	}
	return regionResult{}
}

// buildCall assembles a recovered call, applying the confidence rules.
func buildCall(invokeName string, invokeClosed bool, params []paramPair, index int) (ToolCallDelta, bool) {
	name := strings.TrimSpace(invokeName)
	arguments := make([]paramPair, 0, len(params))
	for _, param := range params {
		if name == "" && nameParameterKeys[strings.ToLower(strings.TrimSpace(param.key))] {
			candidate := strings.TrimSpace(param.value())
			candidate = strings.TrimPrefix(candidate, "<![CDATA[")
			candidate = strings.TrimSuffix(candidate, "]]>")
			if trimmed := strings.TrimSpace(candidate); trimmed != "" {
				name = trimmed
				continue
			}
		}
		arguments = append(arguments, param)
	}
	if name == "" {
		return ToolCallDelta{}, false
	}
	if len(arguments) == 0 && !invokeClosed {
		// A name with no arguments and no closing tag is a fragment, not a
		// call. Recovering it would let an explanation of the protocol execute
		// a tool.
		return ToolCallDelta{}, false
	}
	encoded, _ := encodeParameters(arguments)
	return ToolCallDelta{Index: index, Name: name, Arguments: encoded}, true
}

// isJSONCarrier reports whether a tag name can hold a JSON tool payload.
func isJSONCarrier(name string) bool {
	switch name {
	case "tool_call", "tool_calls", "function_call", "function_calls":
		return true
	}
	return false
}

// regionEnded reports whether the text after a region proves it ended.
func regionEnded(remainder string, force bool) bool {
	if strings.TrimSpace(remainder) == "" {
		return force
	}
	if next, ok, incomplete := readTagHeader(remainder, 0); ok || incomplete {
		_ = next
		return false
	}
	if strings.HasPrefix(remainder, angleOpen) && hasIncompleteRune(remainder) {
		return force
	}
	return true
}

// findClosingTag scans forward for the closing tag with the given name,
// tolerating DSML and antml namespaces. start is the offset of the opening
// angle, end the offset just past the closing angle.
//
// partial reports that the buffer ends inside a candidate tag, so a streaming
// caller keeps waiting instead of giving up.
func findClosingTag(s string, offset int, name string) (start, end int, found, partial bool) {
	for i := offset; i < len(s); i++ {
		if s[i] != angleOpen[0] {
			continue
		}
		header, ok, incomplete := readTagHeader(s, i)
		if incomplete {
			return 0, 0, false, true
		}
		if !ok {
			continue
		}
		if header.closing && strings.EqualFold(header.name, name) {
			return i, header.end, true, false
		}
	}
	return 0, 0, false, false
}

// advancePastClose moves past the closing tag that starts at s[offset].
func advancePastClose(s string, offset int) int {
	header, ok, incomplete := readTagHeader(s, offset)
	if ok && header.closing {
		return header.end
	}
	if ok {
		return header.end
	}
	if incomplete {
		return len(s)
	}
	return offset
}

// consumeThroughClose consumes up to and including the first closing tag after
// offset.
func consumeThroughClose(s string, offset int) (int, bool) {
	return consumeThroughCloseFrom(s, offset)
}

// consumeThroughCloseFrom finds the first closing tag at or after offset.
func consumeThroughCloseFrom(s string, offset int) (int, bool) {
	for i := offset; i < len(s); i++ {
		if s[i] != angleOpen[0] {
			continue
		}
		header, ok, incomplete := readTagHeader(s, i)
		if incomplete {
			return 0, false
		}
		if ok && header.closing {
			return header.end, true
		}
	}
	return 0, false
}

// couldBeKnownTagPrefix reports whether s is a truncated spelling of a tag this
// package understands. Used only at flush time to decide whether a tail is
// plain text or an abandoned markup tag.
func couldBeKnownTagPrefix(s string) bool {
	trimmed := strings.TrimLeft(s, " \t\n\r")
	if !strings.HasPrefix(trimmed, angleOpen) {
		return false
	}
	body := strings.TrimLeft(trimmed[1:], " \t\n\r"+slash)
	body = strings.TrimLeft(body, " \t\n\r")
	if body == "" {
		return false
	}
	if _, ok, incomplete := matchDSMLPrefix(body, 0); ok || incomplete || strings.HasPrefix(dsmlWord, strings.ToUpper(body)) {
		return true
	}
	body = strings.ToLower(body)
	for _, name := range knownTagNames {
		if strings.HasPrefix(name, body) || strings.TrimRight(body, " >\t\n\r") == name {
			return true
		}
	}
	return false
}

// knownTagNames lists every tag name this package recognises.
var knownTagNames = []string{
	"tool_call",
	"tool_calls",
	"calls",
	"function_call",
	"function_calls",
	"function",
	"invoke",
	"parameter",
	"tool_result",
	"function_results",
	thoughtTagName,
}

// SanitizeText is the byte-in/byte-out entry point for non-streaming content,
// such as rewriting a message body before it is stored or forwarded. Streaming
// callers should use a Sanitizer so a split tag is never emitted early.
//
// It returns the cleaned text, every call recovered from markup, and the
// diagnostics describing what was found.
func SanitizeText(content string, opts SanitizeOptions) (string, []ToolCallDelta, []Diagnostic) {
	s := NewSanitizer(opts)
	events := append(s.Feed(content), s.Flush()...)

	var text strings.Builder
	var calls []ToolCallDelta
	for _, event := range events {
		text.WriteString(event.Content)
		text.WriteString(event.ReasoningContent)
		calls = append(calls, event.ToolCalls...)
	}
	return text.String(), calls, s.Diagnostics()
}

// ResidualSanitizerCheck reports whether sanitized output still contains DSML
// markup. Adapters run it as a post-condition and count a hit as a defect: the
// sanitizer should have removed the markup, so a hit means a shape it does not
// yet know about reached the wire.
func ResidualSanitizerCheck(sanitized string) bool {
	return ContainsDSMLSentinel(sanitized)
}

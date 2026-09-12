package lingmawire

import (
	"encoding/json"
	"html"
	"strings"
)

// Recovered arguments have to satisfy two constraints at once: the tool must
// receive the JSON it expects, and a parameter that merely looks like JSON must
// not be silently restructured.
//
// The upstream encoder flattens OpenAI arguments before emitting DSML: it
// parses the arguments JSON string into a dictionary and writes one parameter
// per key, tagging non-string values with string="false". Reassembly therefore
// keys off the declared type rather than the value's shape:
//
//   - several parameters              -> an object with one member per parameter
//   - one parameter named "arguments" -> unwrap it only when the tag declared
//     string="false", or declared no type and the value is a JSON object
//   - string="true"                   -> always a string, even if it looks like JSON
//   - array or scalar payloads        -> never unwrapped, kept as a member so a
//     parameter that really is called "arguments" keeps its meaning

// paramPair is one recovered parameter.
type paramPair struct {
	key string
	// raw is the value exactly as it appeared between the tags.
	raw string
	// declaredString is true when the tag said string="true".
	declaredString bool
	// declaredNonString is true when the tag said string="false".
	declaredNonString bool
}

// value returns the parameter value with HTML entities resolved.
func (p paramPair) value() string {
	return html.UnescapeString(p.raw)
}

// looksLikeJSONObject reports whether the trimmed value is a JSON object.
func (p paramPair) looksLikeJSONObject() bool {
	trimmed := strings.TrimSpace(p.raw)
	if !strings.HasPrefix(trimmed, "{") {
		return false
	}
	return json.Valid([]byte(trimmed))
}

// isArgumentsCarrier reports whether this parameter holds the whole argument
// object rather than one member of it.
func (p paramPair) isArgumentsCarrier() bool {
	return strings.EqualFold(strings.TrimSpace(p.key), "arguments")
}

// shouldUnwrapArguments applies the reassembly rules for a lone carrier.
func shouldUnwrapArguments(p paramPair) bool {
	if p.declaredString {
		return false
	}
	if p.declaredNonString {
		return true
	}
	return p.looksLikeJSONObject()
}

// encodeParameters renders recovered parameters as the JSON object a tool call
// expects. It returns the encoded arguments and whether the payload is a bare
// JSON value rather than an object.
func encodeParameters(params []paramPair) (string, bool) {
	switch len(params) {
	case 0:
		return "{}", false
	case 1:
		if params[0].isArgumentsCarrier() && shouldUnwrapArguments(params[0]) {
			trimmed := strings.TrimSpace(params[0].value())
			if trimmed != "" && json.Valid([]byte(trimmed)) {
				return trimmed, true
			}
		}
	}

	out := make(map[string]any, len(params))
	for _, param := range params {
		key := strings.TrimSpace(param.key)
		if key == "" {
			continue
		}
		value := param.value()
		if !param.declaredString && param.declaredNonString {
			if trimmed := strings.TrimSpace(value); trimmed != "" && json.Valid([]byte(trimmed)) {
				out[key] = json.RawMessage(trimmed)
				continue
			}
		}
		out[key] = value
	}
	if len(out) == 0 {
		return "{}", false
	}
	encoded, err := json.Marshal(out)
	if err != nil {
		return "{}", false
	}
	return string(encoded), false
}

// encodeArguments normalizes a JSON-block payload into an argument string.
func encodeArguments(value any) string {
	switch typed := value.(type) {
	case nil:
		return "{}"
	case string:
		if strings.TrimSpace(typed) == "" {
			return "{}"
		}
		return typed
	default:
		encoded, err := json.Marshal(typed)
		if err != nil {
			return "{}"
		}
		return string(encoded)
	}
}

// parseTagAttributes extracts key/value pairs from a raw attribute string. It
// tolerates quoted, single-quoted and bare values, and ignores valueless
// attributes instead of derailing on them.
func parseTagAttributes(raw string) map[string]string {
	attributes := map[string]string{}
	i := 0
	for i < len(raw) {
		for i < len(raw) && isSpaceByte(raw[i]) {
			i++
		}
		keyStart := i
		for i < len(raw) && raw[i] != '=' && !isSpaceByte(raw[i]) {
			i++
		}
		key := strings.ToLower(strings.TrimSpace(raw[keyStart:i]))
		for i < len(raw) && isSpaceByte(raw[i]) {
			i++
		}
		if i >= len(raw) || raw[i] != '=' {
			if keyStart >= len(raw) {
				break
			}
			i = keyStart + 1
			continue
		}
		i++
		for i < len(raw) && isSpaceByte(raw[i]) {
			i++
		}
		if i >= len(raw) {
			break
		}
		if raw[i] == '"' || raw[i] == '\'' {
			quote := raw[i]
			valueStart := i + 1
			end := strings.IndexByte(raw[valueStart:], quote)
			if end < 0 {
				if key != "" {
					attributes[key] = html.UnescapeString(raw[valueStart:])
				}
				break
			}
			if key != "" {
				attributes[key] = html.UnescapeString(raw[valueStart : valueStart+end])
			}
			i = valueStart + end + 1
			continue
		}
		valueStart := i
		for i < len(raw) && !isSpaceByte(raw[i]) {
			i++
		}
		if key != "" {
			attributes[key] = html.UnescapeString(raw[valueStart:i])
		}
	}
	return attributes
}

func isSpaceByte(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r'
}

func paramFromHeader(header tagHeader, value string) paramPair {
	param := paramPair{key: header.attrs["name"], raw: value}
	switch strings.ToLower(strings.TrimSpace(header.attrs["string"])) {
	case "true":
		param.declaredString = true
	case "false":
		param.declaredNonString = true
	}
	return param
}

// nameParameterKeys are the parameter names that carry a tool name when the
// model dropped the call tag and promoted the name into the arguments.
var nameParameterKeys = map[string]bool{
	"name":          true,
	"tool":          true,
	"tool_name":     true,
	"toolname":      true,
	"function":      true,
	"function_name": true,
	"functionname":  true,
}

// parseJSONToolPayload turns the body of a JSON tool block into tool calls. It
// accepts a single object, an array of objects, or the child-element form.
func parseJSONToolPayload(inner string, startIndex int) []ToolCallDelta {
	trimmed := strings.TrimSpace(html.UnescapeString(inner))
	if trimmed == "" {
		return nil
	}

	var single map[string]any
	if err := json.Unmarshal([]byte(trimmed), &single); err == nil {
		if call, ok := toolCallFromMap(single, startIndex); ok {
			return []ToolCallDelta{call}
		}
	}

	var many []map[string]any
	if err := json.Unmarshal([]byte(trimmed), &many); err == nil {
		calls := make([]ToolCallDelta, 0, len(many))
		for offset, entry := range many {
			if call, ok := toolCallFromMap(entry, startIndex+offset); ok {
				calls = append(calls, call)
			}
		}
		return calls
	}

	fallback := map[string]any{
		"name": extractChildElement(trimmed, "name"),
		"arguments": firstNonEmptyValue(
			extractChildElement(trimmed, "arguments"),
			extractChildElement(trimmed, "input"),
			extractChildElement(trimmed, "parameters"),
		),
	}
	if call, ok := toolCallFromMap(fallback, startIndex); ok {
		return []ToolCallDelta{call}
	}
	return nil
}

func toolCallFromMap(payload map[string]any, index int) (ToolCallDelta, bool) {
	if payload == nil {
		return ToolCallDelta{}, false
	}
	name := firstNonEmptyValue(
		stringValue(payload["name"]),
		stringValue(payload["tool_name"]),
		stringValue(payload["tool"]),
		stringValue(payload["toolName"]),
	)
	var arguments any
	if function, ok := payload["function"].(map[string]any); ok {
		if name == "" {
			name = stringValue(function["name"])
		}
		arguments = function["arguments"]
	} else {
		arguments = firstPresentValue(payload, "arguments", "input", "parameters", "args")
	}
	if arguments == nil {
		arguments = extraArgumentFields(payload)
	}
	if strings.TrimSpace(name) == "" {
		return ToolCallDelta{}, false
	}
	return ToolCallDelta{
		Index:     index,
		ID:        stringValue(payload["id"]),
		Name:      strings.TrimSpace(name),
		Arguments: encodeArguments(arguments),
	}, true
}

func extraArgumentFields(payload map[string]any) map[string]any {
	extra := map[string]any{}
	for key, value := range payload {
		switch key {
		case "id", "name", "tool", "tool_name", "toolName", "function", "arguments", "input", "parameters", "args":
			continue
		}
		extra[key] = value
	}
	if len(extra) == 0 {
		return nil
	}
	return extra
}

// extractChildElement reads the text of the first child element with this name.
func extractChildElement(s, name string) string {
	open := openTagWith(name) + angleClose
	closing := closeTagWith(name)
	start := strings.Index(s, open)
	if start < 0 {
		return ""
	}
	rest := s[start+len(open):]
	end := strings.Index(rest, closing)
	if end < 0 {
		return ""
	}
	return strings.TrimSpace(html.UnescapeString(rest[:end]))
}

func firstNonEmptyValue(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}

func firstPresentValue(payload map[string]any, keys ...string) any {
	for _, key := range keys {
		if value, ok := payload[key]; ok {
			return value
		}
	}
	return nil
}

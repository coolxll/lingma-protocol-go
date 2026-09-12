package lingmawire

import (
	"strings"
	"unicode/utf8"
)

// DeepSeek DSML ("DeepSeek Markup Language") is the private wire format the
// model uses for tool calls. It wraps a tag name in pipe characters, and those
// pipes are fullwidth U+FF5C in the model's own output:
//
//	open  : angle, optional slash, one or more pipes, "DSML", one or more
//	        pipes, optional spaces, tag name, attributes, angle
//	close : same shape with a leading slash
//
// The pipe count and the ASCII/fullwidth choice are transport noise, not
// protocol semantics: hosts emit both "|" and U+FF5C, one bar per side or two,
// and they mix the two widths freely. Only the header is normalized; the
// payload is never touched, so text that merely contains a pipe character
// survives unchanged.
//
// The concrete spellings that motivated this parser, all copied from real
// gateway captures:
//
//	V4    : envelope "tool_calls", call "invoke", arguments "parameter"
//	V4.1  : envelope "calls",      call "invoke", arguments "parameter"
//	        (and the tag name may be preceded by one extra space)
//	degraded: the envelope and the call tag are missing entirely, the tool name
//	        travels inside a parameter named "name", and only the closing tag
//	        still carries the DSML prefix
//
// This file is deliberately written without any literal markup sequence: tags
// are composed from the pieces below. That keeps the source safe to copy
// through transports that treat such sequences as structural.

const (
	// dsmlBar is the fullwidth vertical line used by the model.
	dsmlBar = '\uff5c'
	// dsmlWord is the keyword between the pipe runs.
	dsmlWord = "DSML"
	// antmlNS is the Anthropic namespace prefix, handled by the same scanner.
	antmlNS = "antml:"
)

// Bracket pieces are composed rather than written literally.
const (
	angleOpen  = "<"
	angleClose = ">"
	slash      = "/"
)

// openTagWith returns the opening spelling of a tag name.
func openTagWith(name string) string { return angleOpen + name }

// closeTagWith returns the closing spelling of a tag name.
func closeTagWith(name string) string { return angleOpen + slash + name + angleClose }

func isBar(r rune) bool { return r == '|' || r == dsmlBar }

// hasIncompleteRune reports whether s ends in a truncated UTF-8 sequence. The
// fullwidth bar is three bytes, so a chunk boundary can land inside it.
func hasIncompleteRune(s string) bool {
	for i := len(s) - 1; i >= 0 && i > len(s)-utf8.UTFMax; i-- {
		b := s[i]
		if b < utf8.RuneSelf {
			return false
		}
		if b&0xC0 == 0x80 {
			continue
		}
		var need int
		switch {
		case b&0xE0 == 0xC0:
			need = 2
		case b&0xF0 == 0xE0:
			need = 3
		case b&0xF8 == 0xF0:
			need = 4
		default:
			return false
		}
		return len(s)-i < need
	}
	return false
}

// matchDSMLPrefix matches one or more pipes, "DSML", then one or more pipes at
// s[i:]. It returns the offset past the prefix.
//
// ok is false when the text is not a DSML prefix, and incomplete is true when
// the text could become one if more bytes arrived, which is what lets the
// streaming sanitizer hold a split prefix back.
func matchDSMLPrefix(s string, i int) (next int, ok bool, incomplete bool) {
	start := i
	i = skipTagSpaces(s, i)
	i, bars, partial := consumeBars(s, i)
	if partial {
		return start, false, true
	}
	if bars == 0 {
		return start, false, false
	}
	i = skipTagSpaces(s, i)
	if i+len(dsmlWord) > len(s) {
		if strings.HasPrefix(dsmlWord, strings.ToUpper(s[i:])) {
			return start, false, true
		}
		return start, false, false
	}
	if !strings.EqualFold(s[i:i+len(dsmlWord)], dsmlWord) {
		return start, false, false
	}
	i += len(dsmlWord)
	i = skipTagSpaces(s, i)
	i, bars, partial = consumeBars(s, i)
	if partial {
		return start, false, true
	}
	if bars == 0 {
		if i >= len(s) {
			return start, false, true
		}
		return start, false, false
	}
	return i, true, false
}

// consumeBars reads a run of pipe characters. partial is true when the input
// ends inside a multi-byte bar and more bytes would settle it.
func consumeBars(s string, i int) (next int, count int, partial bool) {
	for i < len(s) {
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && size == 1 {
			return i, count, true
		}
		if !isBar(r) {
			break
		}
		i += size
		count++
	}
	return i, count, false
}

// ContainsDSMLSentinel reports whether s carries any DSML pipe marker, whether
// or not it sits inside a well-formed tag.
//
// Adapters use it as a cheap post-condition: sanitized content that still
// matches means a leak slipped through and should be counted and logged. The
// check never rewrites anything, so it is safe to run on output that has
// already been sanitized.
func ContainsDSMLSentinel(s string) bool {
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if !isBar(r) {
			i += size
			continue
		}
		if _, ok, _ := matchDSMLPrefix(s, i); ok {
			return true
		}
		i += size
	}
	return false
}

// tagKind classifies a tag name for the sanitizer.
type tagKind uint8

const (
	tagUnknown tagKind = iota
	// tagEnvelope wraps a batch of calls: tool_calls, calls, tool_call.
	tagEnvelope
	// tagCall is a single call: invoke, function.
	tagCall
	// tagParameter carries one argument.
	tagParameter
	// tagResult is a fabricated tool result, never a call.
	tagResult
)

// tagOrigin records how confident the parser is that a spelling is real DSML.
type tagOrigin uint8

const (
	// originCanonical is the documented V4/V4.1 spelling.
	originCanonical tagOrigin = iota
	// originCompat is a tolerated alias seen in the wild or in sibling
	// integrations. Adapters log these so the source of a spelling is known.
	originCompat
)

// classifyTag maps a lowercased tag name to its role.
func classifyTag(name string) (tagKind, tagOrigin) {
	switch name {
	case "tool_calls", "calls", "tool_call":
		return tagEnvelope, originCompat
	case "invoke":
		return tagCall, originCanonical
	case "function":
		return tagCall, originCompat
	case "function_calls", "function_call":
		return tagEnvelope, originCompat
	case "parameter":
		return tagParameter, originCanonical
	case "tool_result", "function_results":
		return tagResult, originCompat
	}
	return tagUnknown, originCompat
}

// tagHeader is one parsed tag header.
type tagHeader struct {
	// ns is the namespace marker found, if any: "dsml" or "antml". An empty
	// namespace means the tag was written plainly.
	ns      string
	name    string
	closing bool
	// end is the offset just past the closing angle.
	end   int
	attrs map[string]string
}

// readTagHeader parses a tag header at s[offset], where s[offset] is an angle
// bracket. It tolerates DSML and antml namespaces and quote-aware attributes.
//
// ok is false when the bytes are not a tag header, and incomplete is true when
// more input could complete one, so a tag split across chunks is buffered
// instead of being treated as text.
func readTagHeader(s string, offset int) (header tagHeader, ok bool, incomplete bool) {
	if offset < 0 || offset >= len(s) || s[offset] != angleOpen[0] {
		return tagHeader{}, false, false
	}
	i := offset + 1
	if i < len(s) && s[i] == slash[0] {
		header.closing = true
		i++
	}
	if i < len(s) && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		afterSpaces := skipTagSpaces(s, i)
		if _, matched, partial := matchDSMLPrefix(s, afterSpaces); !matched && !partial {
			return tagHeader{}, false, false
		}
	}
	i = skipTagSpaces(s, i)

	// Namespace: DSML pipe marker first, then antml:.
	if next, matched, partial := matchDSMLPrefix(s, i); matched {
		header.ns = "dsml"
		i = skipTagSpaces(s, next)
	} else if partial {
		return tagHeader{}, false, true
	} else if strings.HasPrefix(s[i:], antmlNS) {
		header.ns = "antml"
		i += len(antmlNS)
		i = skipTagSpaces(s, i)
	} else if len(s)-i < len(antmlNS) && strings.HasPrefix(antmlNS, s[i:]) {
		return tagHeader{}, false, true
	}

	nameStart := i
	for i < len(s) && isTagNameByte(s[i]) {
		i++
	}
	if i == nameStart {
		// Not a tag header. If the name could still arrive, wait for it.
		if i >= len(s) {
			return tagHeader{}, false, true
		}
		return tagHeader{}, false, false
	}
	header.name = strings.ToLower(s[nameStart:i])

	// Attributes run to the closing angle, skipping quoted values.
	afterName := i
	end, complete := indexHeaderEnd(s, i)
	if !complete {
		return tagHeader{}, false, true
	}
	header.end = end + 1
	header.attrs = parseTagAttributes(s[afterName:end])
	return header, true, false
}

// isTagNameByte accepts the characters that appear in tag names.
func isTagNameByte(c byte) bool {
	switch {
	case c >= 'a' && c <= 'z':
		return true
	case c >= 'A' && c <= 'Z':
		return true
	case c >= '0' && c <= '9':
		return true
	case c == '_' || c == '-' || c == '.' || c == ':':
		return true
	}
	return false
}

func skipTagSpaces(s string, i int) int {
	for i < len(s) {
		switch s[i] {
		case ' ', '\t', '\n', '\r':
			i++
			continue
		}
		break
	}
	return i
}

// indexHeaderEnd finds the angle bracket that closes a tag header, skipping
// quoted attribute values. complete is false when the header is still open.
func indexHeaderEnd(s string, i int) (int, bool) {
	inQuote := byte(0)
	for ; i < len(s); i++ {
		c := s[i]
		if inQuote != 0 {
			if c == inQuote {
				inQuote = 0
			}
			continue
		}
		switch c {
		case '"', '\'':
			inQuote = c
		case angleClose[0]:
			return i, true
		}
	}
	return 0, false
}

# lingma-protocol-go

Shared wire-protocol core for the Lingma / DeepSeek gateway family.

This module is the single implementation of the Lingma HTTP+SSE wire format and
of the DeepSeek DSML tool markup that leaks through it. Three consumers share
it, so a protocol fix lands once and reaches all of them:

```
lingma-protocol-go (this module, package lingmawire)
├── CLIProxyAPI  internal/translator/lingma          (native adapter)
├── CLIProxyAPI  provider-plugins/internal/lingma    (plugin adapter)
└── lingma-tap   internal/bridge                     (egress boundary)
```

## What it owns

| File | Responsibility |
| --- | --- |
| `envelope.go` | SSE `data:` prefix handling, double-JSON body unwrapping, `[DONE]` |
| `error.go` | Lingma error envelopes, `details` unwrapping, status mapping |
| `messages.go` | Agent ID inference, `content: null` normalization for tool calls |
| `usage.go` | Usage/token normalization across envelope revisions |
| `events.go` | Normalized stream event and tool-call types |
| `dsml.go` | DSML tag grammar, namespace tolerance, sentinel detection |
| `argument.go` | Parameter reassembly into tool arguments |
| `sanitizer.go` | Streaming DSML sanitizer: hold, recover, strip, diagnose |

It deliberately does **not** own HTTP handlers, logging, retry policy, storage,
auth, or downstream response shaping. Those stay in the adapters.

## Why the sanitizer is streaming

The model sometimes writes its tool calls into the **text** channel instead of
the structured `tool_calls` channel, using DeepSeek's private DSML format. A
DSML tag is a tag name fenced by pipe runs:

```
< || DSML || parameter name="command" > ls -la < / || DSML || parameter >
```

Two details make this hard to catch with a regex:

* The pipes are **fullwidth U+FF5C**, not ASCII `|`. Spelled byte-for-byte, a
  closing tag is `<`, `/`, `EF BD 9C`, `EF BD 9C`, `DSML`, `EF BD 9C`,
  `EF BD 9C`, space, `parameter`, `>`. Any parser that searches for the ASCII
  spelling finds nothing and passes the markup through.
* The pipe count, the bar width, and the whitespace around the `DSML` keyword
  are transport noise rather than protocol semantics: hosts emit one bar per
  side or two, ASCII or fullwidth, and mix the two freely.

Because a stream can split at any byte, including inside the three-byte
fullwidth bar and between an opening tag and its closing tag, sanitizing cannot
be a single pass over complete text. A chunk that looks like ordinary text may
only become recognisable as markup two chunks later, and by then the bytes have
already been forwarded.

`Sanitizer` therefore holds back anything that could still turn out to be
markup, and only releases text once the surrounding bytes prove it is text:

```go
s := lingmawire.NewSanitizer(lingmawire.SanitizeOptions{
    DSMLMode:    lingmawire.DSMLRecover,
    Role:        lingmawire.RoleAssistant,
    ThoughtTags: true,
    KnownTools:  declaredTools, // optional, gates recovery
})
s.NoteNativeToolCalls(structuredCalls) // optional, dedupes
for _, delta := range deltas {
    events = append(events, s.Feed(delta)...)
}
events = append(events, s.Flush()...)
for _, d := range s.Diagnostics() { log.Printf("%s", d) }
```

For non-streaming content use `SanitizeText`. For a post-condition check use
`ResidualSanitizerCheck` / `ContainsDSMLSentinel`.

## Policy

* **Complete and recoverable** markup becomes a real tool call when
  `DSMLMode` is `DSMLRecover`, so the agent loop keeps running instead of
  stalling with an empty assistant turn.
* **Fragments** never become calls. A tool name with no arguments and no
  closing tag is withheld, because text that merely explains the protocol must
  not be able to execute a tool.
* **Everything unrecognised** is withheld and reported. Leaked markup must never
  reach assistant text: the next request replays it, the model imitates its own
  malformed output, and the degeneration compounds.
* **Role matters.** Tool markup belongs to assistant output. A tool result in
  user history is protocol, not pollution, and survives untouched.
* **The tool channel is never rewritten.** `RoleTool` content passes through
  byte for byte, so a tool that legitimately prints protocol text keeps doing so.

## Testing

`testdata/stream/` holds real fragments captured from a live gateway log,
including the degraded shape that stalled sessions: no envelope, no call tag,
the tool name riding in a parameter called `name`, and only the closing tag
still carrying the DSML prefix.

`TestLeakFixturesEverySplitPoint` replays every fixture split at every byte
offset and byte-by-byte, asserting that no markup reaches the text channel and
that recovery is identical at every split.

## License

MIT License. See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for upstream attribution.

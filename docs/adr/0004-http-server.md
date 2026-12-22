# ADR 0004: A small HTTP server of our own

Status: accepted, 2026-12-22

## Context

Serving needs an interface that existing clients can use, streaming, and a way to notice that a client
has left. OpenAI's completion endpoints are the common interface for this. The server must not slow the
engine down or let one client harm the others.

## Decision

- **Write the HTTP layer.** The server needs one request per connection, `Content-Length` bodies and
  server-sent events. That is a few hundred lines and keeps the project free of dependencies. A server
  exposed to the internet should have a hardened proxy in front, which also adds TLS and authentication.
- **Refuse what is not implemented.** Chunked bodies, repeated lengths and unusual whitespace are errors,
  because parties that read the same bytes differently enable request smuggling. An unsupported parameter
  such as `logprobs` gets status 400, because ignoring it would silently change the answer.
- **One thread runs the engine and each connection has its own.** Blocking code is short and easy to
  check. The limit of 256 connections bounds the threads. An event loop would scale further, but the
  engine is saturated at far fewer requests.
- **The engine never waits for a client.** Its callbacks append to a queue that belongs to the request.
  A slow client delays only itself, and the queue is bounded by the request's token limit.
- **A closed connection cancels the request.** The connection's thread looks for this after every token
  and at least every 100 ms.
- **Limits everywhere:** head and body size, time to send a request, time to accept data, connections and
  queued requests. Past the last two, clients get status 503 with `Retry-After`.
- **Only `application/json` is accepted, and there are no CORS headers.** Browsers then keep web pages
  from using a server on the visitor's own machine.

## Consequences

- Parsing and response building are pure functions, so most tests need no sockets.
- Each request costs a TCP connection and a thread start, which is small compared with a forward pass.
- A client that closes only its sending side counts as gone, because the two cases look the same.
- If the engine throws, the server stays up but refuses work and `/health` returns 503, so that a
  supervisor can restart it.

# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability in `trajgauge`—for example, HTML/JS injection in generated single-file reports, unsafe YAML/JSON parsing behavior, or path traversal in CLI output handling—please report it responsibly instead of opening a public issue:

- **Email**: `dev@luoye.de`
- **Subject**: `[SECURITY] trajgauge: <brief summary>`
- Include reproduction steps, a minimal trace/contract sample, and affected Python version.

You can expect an acknowledgment within 48 hours and a coordinated fix timeline once confirmed.

## Security Design Notes

- `trajgauge` operates 100% locally and never makes outbound network requests or sends trace payloads to third-party services.
- YAML loading always uses safe loading (`yaml.safe_load`) or the built-in pure-stdlib subset parser (never `yaml.load` or arbitrary object deserialization).
- HTML report generation escapes all trace fields and script-embedded JSON payloads to prevent cross-site scripting when viewing untrusted agent traces in a browser.

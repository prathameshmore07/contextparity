# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in ContextParity (for example, unsafe
deserialization, arbitrary code execution during dataset/config/model loading,
path traversal, or credential exposure), please report it privately instead of
opening a public issue.

Preferred reporting path:
- Use GitHub Private Vulnerability Reporting on this repository:
  https://github.com/prathameshmore07/contextparity/security/advisories/new

If private reporting is not enabled on the repository, open a minimal issue
requesting a private contact channel without including exploit details, secrets,
or sensitive data.

## Supported Versions

Only the latest release on the `main` branch (`0.1.0`) currently receives fixes.

## Scope & Safety Practices

- `HuggingFaceTokenizerAdapter` and `HuggingFaceCausalLMRunner` default to
  `trust_remote_code=False`. Do not enable `trust_remote_code=True` on untrusted
  repositories.
- ContextParity loads datasets as JSON/JSONL and configurations via
  `yaml.safe_load`.
- Never commit API keys, Hugging Face tokens, credentials, local cache files, or
  private environment files to the repository.

# Security policy

OpenSkydive lets a model operate a real desktop, so security reports are welcome.

## Reporting a vulnerability

Report privately through [GitHub's vulnerability reporting](https://github.com/deongdion/OpenSkydive/security/advisories/new). Do not open a public issue.

Include what an attacker can do, the steps to reproduce, and the version or commit. You can expect a first answer within a week.

## In scope

- Ways for screen content, web pages or the model to get actions past the safety check or the approval prompt
- Ways for the model to operate the OpenSkydive window or approve its own actions
- Access to the server without the token, or to another client's session
- Leaks of the token, the screen or the audit record

## Out of scope

- The safety check misjudging an action. It is a model's judgement and is documented as such; reports with a reproducible pattern are still useful as ordinary issues.
- Anything that needs the token, or control of the server, to begin with: the client is designed to carry out what its server sends.

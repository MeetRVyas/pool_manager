# Security policy

## Supported versions

Security fixes are released for the latest minor version published on PyPI.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Report them privately through GitHub's
[private vulnerability reporting](https://github.com/MeetRVyas/pool_manager/security/advisories/new)
(Security tab → *Report a vulnerability*). Include what you found, how to reproduce it, and the
affected version. You can expect an acknowledgement within a few days.

## Handling API keys

This library reads provider API keys from environment variables, whose *names* you list in your
config file. It never writes keys to disk. Endpoint identifiers in logs, statistics and reports
contain the variable name, not the key. Keep your `.env` files and any `configs/local.yaml` out of
version control (both are git-ignored in this repository).

If you find a code path that logs or exposes a key value, treat it as a vulnerability and report it as above.

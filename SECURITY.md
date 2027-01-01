# Security

- Never put keys, passwords or account details in this repository. Keep them in environment variables or in a local `.env` file, which git ignores.
- Run `python tools/check_secrets.py` before every upload. It also runs on GitHub for every push and pull request.
- If a key is ever uploaded, cancel it with the service first. Deleting the file does not help, because git keeps old versions.

**Found a problem?** Please open an issue that says which file it is in, without copying the sensitive value itself.

# Local credentials

The application can use these locally supplied Google Drive files:

- `google_drive_oauth_client.json`: an OAuth client configuration;
- `google_drive_token.json`: the token produced by local authentication.

Select their paths in the application's Settings when using another location.
Model-endpoint credentials are configured locally as required by the chosen
provider. A local Ollama endpoint does not require a cloud API key.

Credential files and generated authentication state are excluded from Git.
This directory contains documentation only in the published source tree.

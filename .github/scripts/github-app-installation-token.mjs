#!/usr/bin/env node

import { readFile, writeFile } from "node:fs/promises";

const cachePath = process.env.GITHUB_APP_TOKEN_CACHE;

if (cachePath) {
  try {
    const cached = JSON.parse(await readFile(cachePath, "utf8"));
    if (Date.parse(cached.expiresAt) > Date.now() + 5 * 60 * 1000) {
      process.stderr.write(`::add-mask::${cached.token}\n`);
      process.stdout.write(cached.token);
      process.exit(0);
    }
  } catch {
    // A missing, stale, or invalid cache is replaced below.
  }
}

const clientId = process.env.GITHUB_APP_CLIENT_ID;
const installationId = process.env.GITHUB_APP_INSTALLATION_ID;
const repository = process.env.GITHUB_APP_REPOSITORY;

if (!clientId || !installationId) {
  throw new Error("GitHub App client ID and installation ID are required");
}

// The job's OIDC token is exchanged for an installation token, so no private key is
// involved. A fresh OIDC token is requested on every call because each one is single use.
const audience = `${process.env.GITHUB_SERVER_URL || "https://github.com"}/login/oauth`;
const oidcResponse = await fetch(`${process.env.ACTIONS_ID_TOKEN_REQUEST_URL}&audience=${encodeURIComponent(audience)}`, {
  headers: { Authorization: `Bearer ${process.env.ACTIONS_ID_TOKEN_REQUEST_TOKEN}` },
});
if (!oidcResponse.ok) {
  throw new Error(`OIDC token request failed with HTTP ${oidcResponse.status}`);
}
const oidcToken = (await oidcResponse.json()).value;
if (!oidcToken) {
  throw new Error("OIDC token response was empty");
}

const response = await fetch(
  `https://api.github.com/app/installations/${installationId}/access_tokens?client_id=${encodeURIComponent(clientId)}`,
  {
    method: "POST",
    headers: {
      Accept: "application/vnd.github+json",
      Authorization: `Bearer ${oidcToken}`,
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "kernel-tinker-rl-weekly-maintenance",
    },
    body: repository ? JSON.stringify({ repositories: [repository] }) : undefined,
  },
);

if (!response.ok) {
  throw new Error(`GitHub App token request failed with HTTP ${response.status}`);
}

const result = await response.json();
if (!result.token || !result.expires_at) {
  throw new Error("GitHub App token response was incomplete");
}

process.stderr.write(`::add-mask::${result.token}\n`);
if (cachePath) {
  await writeFile(
    cachePath,
    JSON.stringify({ token: result.token, expiresAt: result.expires_at }),
    { mode: 0o600 },
  );
}
process.stdout.write(result.token);

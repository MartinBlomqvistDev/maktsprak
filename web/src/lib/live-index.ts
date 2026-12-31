import { createHash } from "node:crypto";

/**
 * The index the search service runs, read from the package it is pinned to.
 *
 * search_service/Dockerfile pins the index package by repository, revision and
 * the SHA-256 of its manifest, and the image is built from that pin. The page
 * reads the same pin when it is built and fetches the manifest at that
 * revision, so the figures it shows for the index follow the pin and are never
 * typed by hand. A change of pin is a commit to main, which builds the site
 * again.
 */

export interface IndexPin {
  repo: string;
  revision: string;
  manifestSha256: string;
}

export interface LiveIndex {
  name: string;
  speeches: number;
  passages: number;
  first_date: string;
  last_date: string;
}

const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;

function argument(dockerfile: string, name: string): string {
  const prefix = `ARG ${name}=`;
  const values = dockerfile
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.startsWith(prefix))
    .map((line) => line.slice(prefix.length).trim());
  if (values.length !== 1 || values[0] === "") {
    throw new Error(`The Dockerfile must set ${name} exactly once; found ${values.length}.`);
  }
  return values[0];
}

/**
 * Reads the index package's pin from the search service's Dockerfile.
 *
 * Args:
 *   dockerfile: The Dockerfile's text.
 *
 * Returns:
 *   The repository, revision and manifest hash the image is built from.
 *
 * Throws:
 *   Error: If an argument is missing, repeated or malformed.
 */
export function parsePin(dockerfile: string): IndexPin {
  const pin = {
    repo: argument(dockerfile, "INDEX_REPO"),
    revision: argument(dockerfile, "INDEX_REVISION"),
    manifestSha256: argument(dockerfile, "INDEX_MANIFEST_SHA256"),
  };
  if (!/^[0-9a-f]{40}$/.test(pin.revision)) {
    throw new Error(`INDEX_REVISION is not a commit hash: ${pin.revision}`);
  }
  if (!/^[0-9a-f]{64}$/.test(pin.manifestSha256)) {
    throw new Error(`INDEX_MANIFEST_SHA256 is not a SHA-256: ${pin.manifestSha256}`);
  }
  return pin;
}

/** The address of the manifest at the pinned revision. */
export function manifestUrl(pin: IndexPin): string {
  return `https://huggingface.co/datasets/${pin.repo}/resolve/${pin.revision}/package.json`;
}

/**
 * Checks the manifest against its pinned hash and reads the index's figures.
 *
 * Args:
 *   raw: The manifest's bytes.
 *   pin: The pin it must match.
 *
 * Returns:
 *   The package's name, counts and date range.
 *
 * Throws:
 *   Error: If the hash differs or a figure is missing or malformed.
 */
export function readManifest(raw: Uint8Array, pin: IndexPin): LiveIndex {
  const digest = createHash("sha256").update(raw).digest("hex");
  if (digest !== pin.manifestSha256) {
    throw new Error(`The manifest's hash is ${digest}, not the ${pin.manifestSha256} pinned.`);
  }
  const data = JSON.parse(new TextDecoder().decode(raw)) as Record<string, unknown>;
  const { name, speeches, passages, first_date, last_date } = data;
  if (typeof name !== "string" || name === "") throw new Error("The manifest has no name.");
  for (const [key, value] of Object.entries({ speeches, passages })) {
    if (typeof value !== "number" || !Number.isInteger(value) || value <= 0) {
      throw new Error(`The manifest's ${key} is not a positive integer.`);
    }
  }
  for (const [key, value] of Object.entries({ first_date, last_date })) {
    if (typeof value !== "string" || !ISO_DATE.test(value)) {
      throw new Error(`The manifest's ${key} is not a date.`);
    }
  }
  if ((first_date as string) > (last_date as string)) {
    throw new Error("The manifest's first date comes after its last.");
  }
  return {
    name,
    speeches: speeches as number,
    passages: passages as number,
    first_date: first_date as string,
    last_date: last_date as string,
  };
}

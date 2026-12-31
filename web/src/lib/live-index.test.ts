import { strict as assert } from "node:assert";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { manifestUrl, parsePin, readManifest } from "./live-index.ts";

const REVISION = "a".repeat(40);

function dockerfile(sha: string, extra = ""): string {
  return [
    "FROM python:3.11-slim",
    "ARG INDEX_REPO=owner/index",
    `ARG INDEX_REVISION=${REVISION}`,
    `ARG INDEX_MANIFEST_SHA256=${sha}`,
    "ARG INDEX_REPO",
    extra,
  ].join("\r\n");
}

function manifest(fields: Record<string, unknown>): { raw: Uint8Array; sha: string } {
  const raw = new TextEncoder().encode(JSON.stringify(fields));
  return { raw, sha: createHash("sha256").update(raw).digest("hex") };
}

const GOOD = {
  name: "full",
  speeches: 301819,
  passages: 564875,
  first_date: "2003-09-16",
  last_date: "2026-12-11",
  files: [],
};

describe("the index pin", () => {
  it("is read from the arguments with defaults, ignoring the bare redeclarations", () => {
    const pin = parsePin(dockerfile("b".repeat(64)));
    assert.deepEqual(pin, { repo: "owner/index", revision: REVISION, manifestSha256: "b".repeat(64) });
    assert.equal(
      manifestUrl(pin),
      `https://huggingface.co/datasets/owner/index/resolve/${REVISION}/package.json`,
    );
  });

  it("refuses a repeated, missing or malformed argument", () => {
    assert.throws(() => parsePin(dockerfile("b".repeat(64), "ARG INDEX_REPO=other/index")));
    assert.throws(() => parsePin("ARG INDEX_REPO=owner/index"));
    assert.throws(() => parsePin(dockerfile("not-a-hash")));
  });

  it("parses the service's own Dockerfile", () => {
    const text = readFileSync(new URL("../../../search_service/Dockerfile", import.meta.url), "utf-8");
    const pin = parsePin(text);
    assert.match(pin.repo, /^[\w-]+\/[\w-]+$/);
  });
});

describe("the index manifest", () => {
  it("gives the counts and dates when the hash matches", () => {
    const { raw, sha } = manifest(GOOD);
    const index = readManifest(raw, parsePin(dockerfile(sha)));
    assert.deepEqual(index, {
      name: "full",
      speeches: 301819,
      passages: 564875,
      first_date: "2003-09-16",
      last_date: "2026-12-11",
    });
  });

  it("refuses a manifest whose hash is not the pinned one", () => {
    const { raw } = manifest(GOOD);
    assert.throws(() => readManifest(raw, parsePin(dockerfile("c".repeat(64)))), /hash/);
  });

  it("refuses missing or malformed figures", () => {
    for (const broken of [
      { ...GOOD, speeches: 0 },
      { ...GOOD, passages: "564875" },
      { ...GOOD, last_date: "11 december 2026" },
      { ...GOOD, first_date: "2027-01-01" },
      { ...GOOD, name: "" },
    ]) {
      const { raw, sha } = manifest(broken);
      assert.throws(() => readManifest(raw, parsePin(dockerfile(sha))), JSON.stringify(broken));
    }
  });
});

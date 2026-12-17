import { readFileSync } from "node:fs";
import path from "node:path";
import { type LiveIndex, manifestUrl, parsePin, readManifest } from "@/lib/live-index";

/**
 * The index the search service runs, fetched once per build from the package
 * search_service/Dockerfile pins. The pinned revision never changes, so the
 * response is cached; a new pin is a new commit and a new build. A pin that
 * cannot be read or checked fails the build.
 */

const DOCKERFILE = path.join(process.cwd(), "..", "search_service", "Dockerfile");

let loaded: Promise<LiveIndex> | undefined;

export function liveIndex(): Promise<LiveIndex> {
  loaded ??= (async () => {
    const pin = parsePin(readFileSync(DOCKERFILE, "utf-8"));
    const url = manifestUrl(pin);
    const response = await fetch(url, { cache: "force-cache" });
    if (!response.ok) throw new Error(`The index manifest answered ${response.status}: ${url}`);
    return readManifest(new Uint8Array(await response.arrayBuffer()), pin);
  })();
  return loaded;
}

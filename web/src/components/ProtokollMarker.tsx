import { partyByCode } from "@/lib/parties";

interface ProtokollMarkerProps {
  /** Section number. Kept for the call sites; not rendered. */
  n: number;
  /** Section heading, or a speaker name. */
  name: string;
  /** Party code, if this marker represents an actual speaker. */
  party?: string;
}

/** A centred section heading between two rules, as in a newspaper. */
export function ProtokollMarker({ name, party }: ProtokollMarkerProps) {
  const p = party ? partyByCode(party) : undefined;
  return (
    <div className="flex items-center gap-4">
      <span className="h-px flex-1 bg-line" aria-hidden="true" />
      <h2 className="font-display text-center text-xl leading-tight text-ink sm:text-2xl">
        {name}
      </h2>
      {p && (
        <span
          className="inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-medium"
          style={{
            backgroundColor: `color-mix(in srgb, var(${p.colorVar}) 16%, transparent)`,
            color: `var(${p.colorVar})`,
          }}
        >
          <span
            className="h-1.5 w-1.5 rounded-full"
            style={{ backgroundColor: `var(${p.colorVar})` }}
          />
          {p.code}
        </span>
      )}
      <span className="h-px flex-1 bg-line" aria-hidden="true" />
    </div>
  );
}

import Link from "next/link";
import { MobileNav } from "./MobileNav";
import { ThemeToggle } from "./ThemeToggle";

const NAV = [
  { href: "/partierna", label: "Partierna" },
  { href: "/utveckling", label: "Utveckling" },
  { href: "/fraga", label: "Fråga protokollet" },
  { href: "/llm", label: "LLM-studien" },
  { href: "/metod", label: "Metod" },
  { href: "/riktmarke", label: "Riktmärke" },
];

/** Centred masthead with the section menu on a ruled line beneath it. */
export function SiteHeader() {
  return (
    <header className="relative z-10 border-b-4 border-accent-fill bg-paper">
      <div className="relative mx-auto max-w-6xl px-6 pb-4 pt-6 md:pb-0">
        <Link href="/" className="flex flex-col items-center gap-1 text-center">
          <span className="text-4xl font-black tracking-tight sm:text-5xl">
            Maktspråk
          </span>
          <span className="label text-ink-3">/ Protokollet</span>
        </Link>

        <div className="mt-4 flex items-center justify-center gap-2.5 md:absolute md:right-6 md:top-6 md:mt-0">
          <ThemeToggle />
          <MobileNav items={NAV} />
        </div>

        <nav className="mt-5 hidden items-center justify-center gap-7 border-t border-line py-3 md:flex">
          {NAV.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              className="label text-ink-2 transition-colors hover:text-accent"
            >
              {item.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}

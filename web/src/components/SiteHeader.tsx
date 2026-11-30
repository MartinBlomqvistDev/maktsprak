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

export function SiteHeader() {
  return (
    <header className="relative z-10 border-b-4 border-accent bg-paper">
      <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
        <Link href="/" className="group flex items-baseline gap-2.5">
          <span className="font-display text-xl text-accent">
            Maktspråk
          </span>
          <span className="label hidden text-ink-3 sm:inline">
            / Protokollet
          </span>
        </Link>

        <nav className="hidden items-center gap-7 md:flex">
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

        <div className="flex items-center gap-2.5">
          <ThemeToggle />
          <MobileNav items={NAV} />
        </div>
      </div>
    </header>
  );
}
